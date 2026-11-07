import sys

import torch
import torch.nn as nn

from models.common.config import ModelConfig
from libs.spt.nn.norm import GraphNorm

from libs.spt.models.components.spt import SPT
from libs.spt.nn.stage import PointStage
from libs.spt.data.subdata import Data as SrcData
from libs.spt.transforms.partition import GreedyContourPriorPartition
from libs.spt.transforms.neighbors import KNN
from libs.spt.transforms.point import PointFeatures, GroundElevation
from libs.spt.transforms.graph import (
    AdjacencyGraph, SegmentFeatures, RadiusHorizontalGraph,
    NodeSize, OnTheFlyHorizontalEdgeFeatures, NAGAddSelfLoops,
)
from libs.spt.transforms.data import NAGRemoveKeys, NAGCast


class P2SPEncoder(nn.Module):
    """P2SP encoder: partition points, then refine superpoints with SPT"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        k_nn: int = 8,
        p2sp_reg=None,
        p2sp_min_size=None,
        p2sp_edge_weight_mode: str = "unit",
        p2sp_edge_reduce: str = "add",
        p2sp_k_isolated: int = 0,
        spt_preset: str = "default",
        ezsp_partition_ckpt: str = None,
        ezsp_semantic_ckpt: str = None,
    ):
        super().__init__()
        self.k_nn = k_nn

        # Keep direct construction consistent with the three-transition
        # L0->L1->L2->L3 hierarchy used by the command-line entry point.
        # ``None`` avoids mutable list defaults while preserving explicit
        # caller-provided configurations.
        if p2sp_reg is None:
            p2sp_reg = [2e-2, 2e-2, 2e-2]
        if p2sp_min_size is None:
            p2sp_min_size = [5, 30, 90]

        self._spt_preset = spt_preset
        if spt_preset == "ezsp_scannet":
            spt_kwargs = dict(
                point_hf=['rgb'],
                segment_hf=[],
                point_cnn_blocks=True,
                point_cnn=[3, 32, 32, 32],
                point_cnn_kernel_size=3,
                point_mlp_on_cnn_feats=True,
                post_cnn_point_hf=[
                    'linearity', 'planarity', 'scattering',
                    'verticality', 'elevation', 'rgb',
                ],
                point_mlp=[43, 48, 64, 128],  # 32 CNN + 3 pos + 8 geo/rgb
                down_dim=[128, 128, 128],
                down_pool_dim=[128, 128, 128],
                down_in_mlp=[[132, 128, 128], [132, 128, 128], [132, 128, 128]],
                down_num_heads=32,
                down_num_blocks=3,
                no_ffn=False,
                down_ffn_ratio=1,
                up_dim=[],
                h_edge_mlp=[18, 64, 64],
                v_edge_mlp=None,
                use_node_hf=True,
                use_diameter=True,
                use_diameter_parent=False,
                qk_dim=4,
                in_rpe_dim=64,
                v_rpe=True,
                mlp_norm=GraphNorm,
            )
            spt_default_out_dim = 128
            self._ezsp_input_rgb_only = True
        else:
            spt_kwargs = dict(h_edge_mlp=[1, 32, 32], v_edge_mlp=None)
            spt_default_out_dim = 64
            self._ezsp_input_rgb_only = False

        self.spt_out_dim = spt_default_out_dim

        self.partition = GreedyContourPriorPartition(
            reg=p2sp_reg,
            min_size=p2sp_min_size,
            edge_weight_mode=p2sp_edge_weight_mode,
            edge_reduce=p2sp_edge_reduce,
            k=p2sp_k_isolated,
        )

        # Use the pretrained down path; its output is the coarse L3 level.
        self.spt = SPT(**spt_kwargs)

        # Partition CNN: RGB→32d, no MLP. Do not load this ckpt into SPT first_stage.
        self.partition_cnn = None
        if self._ezsp_input_rgb_only and ezsp_partition_ckpt:
            self.partition_cnn = PointStage(
                in_mlp=None,
                use_pos=False,
                use_diameter_parent=False,
                cnn_blocks=True,
                cnn=[3, 32, 32, 32],
                cnn_kernel_size=3,
                cnn_norm=GraphNorm,
                cnn_activation=nn.LeakyReLU(),
                point_mlp_on_cnn_feats=True,
            )
            try:
                sd = torch.load(
                    ezsp_partition_ckpt, map_location="cpu", weights_only=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    "python scripts/export_spt_pth.py <epoch.ckpt> <out.pth>"
                ) from exc
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            cnn_sd = self.partition_cnn.state_dict()
            loaded = set()
            shape_mismatch = []
            ignored_groups = set()
            for k, v in sd.items():
                sub = k[4:] if k.startswith("net.") else k
                if sub.startswith("first_stage."):
                    sub = sub[len("first_stage."):]
                if sub in cnn_sd:
                    if cnn_sd[sub].shape == v.shape:
                        cnn_sd[sub] = v
                        loaded.add(sub)
                    else:
                        shape_mismatch.append(
                            f"{sub}: checkpoint={tuple(v.shape)}, "
                            f"model={tuple(cnn_sd[sub].shape)}"
                        )
                else:
                    ignored_groups.add(sub.split('.', 1)[0])
            self.partition_cnn.load_state_dict(cnn_sd, strict=False)
            miss = [k for k in cnn_sd if k not in loaded]
            is_primary = (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            )
            if is_primary:
                print(
                    f"[P2SP] partition CNN loaded {len(loaded)}/{len(cnn_sd)} "
                    f"active tensors from {ezsp_partition_ckpt}"
                )
                print(
                    "[P2SP] partition CNN groups: "
                    + ", ".join(
                        f"{group}={sum(name.split('.', 1)[0] == group for name in loaded)}"
                        for group in sorted({name.split('.', 1)[0] for name in loaded})
                    )
                )
                print(f"[P2SP] partition CNN unloaded active tensors: {len(miss)}")
                for name in miss:
                    print(f"  [UNLOADED] {name} {tuple(cnn_sd[name].shape)}")
                for item in shape_mismatch:
                    print(f"  [SHAPE_MISMATCH] {item}")
                if ignored_groups:
                    print(
                        "[P2SP] partition checkpoint groups not used by this module: "
                        + ", ".join(sorted(ignored_groups))
                    )
            if miss:
                raise RuntimeError(
                    "Partition checkpoint does not match the CNN:\n"
                    + "\n".join(f"{k} {tuple(cnn_sd[k].shape)}" for k in miss)
                )
            self.partition_cnn.eval()
            for p in self.partition_cnn.parameters():
                p.requires_grad_(False)

        if ezsp_semantic_ckpt:
            try:
                sd = torch.load(
                    ezsp_semantic_ckpt, map_location="cpu", weights_only=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    "python scripts/export_spt_pth.py <epoch.ckpt> <out.pth>"
                ) from exc
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            model_sd = self.spt.state_dict()
            loaded = set()
            shape_mismatch = []
            ignored_groups = set()
            for k, v in sd.items():
                if not k.startswith("net."):
                    ignored_groups.add(k.split('.', 1)[0])
                    continue
                sub = k[4:]
                is_spt_key = sub.startswith((
                    "first_stage.", "down_stages.",
                    "node_mlps.", "h_edge_mlps.",
                ))
                if is_spt_key and sub in model_sd:
                    if model_sd[sub].shape == v.shape:
                        model_sd[sub] = v
                        loaded.add(sub)
                    else:
                        shape_mismatch.append(
                            f"{sub}: checkpoint={tuple(v.shape)}, "
                            f"model={tuple(model_sd[sub].shape)}"
                        )
                else:
                    ignored_groups.add(sub.split('.', 1)[0])
            self.spt.load_state_dict(model_sd, strict=False)
            miss = [k for k in model_sd if k not in loaded]
            is_primary = (
                not torch.distributed.is_available()
                or not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            )
            if is_primary:
                print(
                    f"[P2SP] SPT loaded {len(loaded)}/{len(model_sd)} active "
                    f"tensors from {ezsp_semantic_ckpt}"
                )
                print(
                    "[P2SP] SPT groups: "
                    + ", ".join(
                        f"{group}={sum(name.split('.', 1)[0] == group for name in loaded)}"
                        for group in sorted({name.split('.', 1)[0] for name in loaded})
                    )
                )
                print(
                    "[P2SP] SPT loaded stages: down="
                    f"{sorted({int(name.split('.')[1]) for name in loaded if name.startswith('down_stages.')})}, "
                    "node_mlp="
                    f"{sorted({int(name.split('.')[1]) for name in loaded if name.startswith('node_mlps.')})}, "
                    "edge_mlp="
                    f"{sorted({int(name.split('.')[1]) for name in loaded if name.startswith('h_edge_mlps.')})}"
                )
                print(f"[P2SP] SPT unloaded active tensors: {len(miss)}")
                for name in miss:
                    print(f"  [UNLOADED] {name} {tuple(model_sd[name].shape)}")
                for item in shape_mismatch:
                    print(f"  [SHAPE_MISMATCH] {item}")
                if ignored_groups:
                    print(
                        "[P2SP] semantic checkpoint groups not used by active SPT: "
                        + ", ".join(sorted(ignored_groups))
                    )
            if miss:
                raise RuntimeError(
                    "Semantic/panoptic checkpoint does not match the active SPT:\n"
                    + "\n".join(
                        f"{k} {tuple(model_sd[k].shape)}" for k in miss
                    )
                )

    def _encode_single(self, point_cloud: torch.Tensor, instance_labels=None):
        xyz = point_cloud[:, :3].contiguous() # point cloud: [N, 9], N is num of points
        
        device=xyz.device
        if point_cloud.shape[1] >= 6:
            rgb = point_cloud[:, 3:6].to(device, non_blocking=True)
        else:
            rgb = torch.zeros(xyz.shape[0], 3, device=device)

        if getattr(self, "_ezsp_input_rgb_only", False):
            feat = rgb
        else:
            feat = (
                point_cloud[:, 3:].contiguous()
                if point_cloud.shape[1] > 3
                else xyz
            )
        data = SrcData(
            pos=xyz,
            x=feat,
            batch=torch.zeros(xyz.shape[0], dtype=torch.long, device=xyz.device),
        )

        # SPT needs 'rgb'
        data.rgb = rgb
        if instance_labels is not None:
            data.instance_labels = instance_labels.to(device).long()

        if getattr(self, "_ezsp_input_rgb_only", False):
            n = int(xyz.shape[0])
            if n > 1:
                data = KNN(k=45, r_max=2.0, verbose=False)(data)
                data = PointFeatures(
                    keys=[
                        'linearity', 'planarity', 'scattering',
                        'verticality', 'rgb',
                    ],
                    k_min=1, k_step=-1, k_min_search=25, overwrite=False,
                )(data)
                data = GroundElevation(
                    model='ransac', z_threshold=1.5, xy_grid=1.0, scale=4.0,
                )(data)
                data = KNN(k=self.k_nn, r_max=2.0, verbose=False)(data)
                data = AdjacencyGraph(k=self.k_nn, w=-1)(data)
            else:
                z = rgb.new_zeros(n, 1)
                data.linearity = z
                data.planarity = z
                data.scattering = z
                data.verticality = z
                data.elevation = z
                data.edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
                data.edge_attr = rgb.new_zeros(0)
        else:
            data = KNN(k=self.k_nn, r_max=2.0, verbose=False)(data)
            data = AdjacencyGraph(k=self.k_nn, w=-1)(data)

        if int(xyz.shape[0]) > 1 and (
            data.edge_index.shape[1] == 0
            or not bool((data.edge_index[0] != data.edge_index[1]).any())
        ):
            raise RuntimeError(
                "P2SP neighbor search produced no non-self edges; check the "
                "project-local FRNN installation before running training."
            )

        # Sparse CNN coords (same grid as EZ-SP GridSampling3D: round)
        if getattr(data, "coords", None) is None:
            coords = torch.round(data.pos / 0.02)
            data.coords = (coords - coords.min(dim=0).values).int()

        if self.partition_cnn is not None and int(xyz.shape[0]) > 1:
            self.partition_cnn.eval()
            with torch.no_grad():
                data.x, _ = SPT.forward_first_stage(
                    data, self.partition_cnn, True, "graph",
                )

        nag = self.partition(data)
        if nag.num_levels != 4:
            raise RuntimeError(
                "P2SP requires exactly four hierarchy levels L0-L3, but "
                f"the partition produced {nag.num_levels}. Check p2sp_reg, "
                "p2sp_min_size, and the input scene."
            )
        if int(xyz.shape[0]) > 1 and all(
            int(count) == int(xyz.shape[0]) for count in nag.num_points[1:]
        ):
            raise RuntimeError(
                "P2SP partition did not merge any voxels at L1-L3; aborting "
                "before the unpartitioned scene is passed to the LLM."
            )
        if self._spt_preset == "ezsp_scannet":
            # Match the corresponding ScanNet pre-transform after the
            # partition: remove partition-only x and build L1-L3 graphs.
            nag = NAGRemoveKeys(level='all', keys='x')(nag)
            nag = SegmentFeatures(
                n_min=32, n_max=128,
                # SPT's extra_segment_hf: required by the 18-D horizontal
                # edge features even though direct segment_hf is empty.
                keys=['normal', 'log_length', 'log_surface', 'log_volume', 'log_size'],
                mean_keys=[], std_keys=[], strict=False,
            )(nag)
            nag = RadiusHorizontalGraph(
                k_min=1, k_max=30, gap=[0.2, 0.5, 1],
                se_ratio=0.3, se_min=20, cycles=3, margin=0.2,
                chunk_size=[1e6, 1e5, 1e5],
                halfspace_filter=True, bbox_filter=True,
                target_pc_flip=True, source_pc_sort=False,
                keys=['mean_off', 'std_off', 'mean_dist'],
            )(nag)
            # SPT validation on-device transforms, in their original order.
            nag = NAGCast()(nag)
            nag = NodeSize(low=0)(nag)
            nag = OnTheFlyHorizontalEdgeFeatures(
                keys=[
                    'mean_off', 'std_off', 'mean_dist',
                    'angle_source', 'angle_target', 'centroid_dir',
                    'centroid_dist', 'normal_angle', 'log_length',
                    'log_surface', 'log_volume', 'log_size',
                ],
                use_mean_normal=False,
            )(nag)
            nag = NAGAddSelfLoops()(nag)

        if getattr(nag[0], "coords", None) is None:
            coords = torch.round(nag[0].pos / 0.02)
            nag[0].coords = (coords - coords.min(dim=0).values).int()

        if self._spt_preset == "ezsp_scannet":
            nag[0].rgb = rgb

        level_counts = nag.num_points
        self._last_level_counts = [int(count) for count in level_counts]
        sys.stderr.write(
            f"[P2SP][{xyz.device}] L0(voxels)={level_counts[0]} "
            + " ".join(f"L{i}(SP)={count}" for i, count in enumerate(level_counts[1:], 1))
            + "\n"
        )
        sys.stderr.flush()

        # Keep the existing L3 output and VP interface unchanged.
        sp_feat = self.spt(nag)
        point_feats = self.spt._last_point_feats  # first stage (Sparse CNN + point MLP), [N, C]

        out_lev = nag.end_i_level
        sp_xyz = nag[out_lev].pos # [N_sp, 3]
        point_to_sp = nag.get_super_index(high=out_lev, low=0).long()

        return sp_xyz, sp_feat, point_feats, point_to_sp

    def forward(self, point_clouds: torch.Tensor, instance_labels=None):
        batch = point_clouds.shape[0]
        xyz_list, feat_list, pt_feat_list = [], [], []

        max_n = 0
        max_pts = 0
        p2sp_list = []
        for b in range(batch):
            pc = point_clouds[b]
            inst_b = instance_labels[b] if instance_labels is not None else None
            if inst_b is not None:
                keep = inst_b >= 0
                if keep.any() and not bool(keep.all()):
                    pc = pc[keep]
                    inst_b = inst_b[keep]
            sp_xyz, sp_feat, point_feats, point_to_sp = self._encode_single(
                pc, inst_b,
            )
            xyz_list.append(sp_xyz)
            feat_list.append(sp_feat)
            pt_feat_list.append(point_feats)
            p2sp_list.append(point_to_sp)
            max_n = max(max_n, sp_xyz.shape[0])
            max_pts = max(max_pts, point_feats.shape[0])

        c = feat_list[0].shape[1]
        pt_c = pt_feat_list[0].shape[1]
        device = point_clouds.device
        enc_xyz = torch.zeros(batch, max_n, 3, device=device)
        enc_feat = torch.zeros(batch, max_n, c, device=device)
        enc_mask = torch.zeros(batch, max_n, device=device)
        for b in range(batch):
            n = xyz_list[b].shape[0]
            enc_xyz[b, :n] = xyz_list[b]
            enc_feat[b, :n] = feat_list[b]
            enc_mask[b, :n] = 1

        if batch == 1:
            point_feats = pt_feat_list[0].unsqueeze(0)
            point_to_sp = p2sp_list[0].unsqueeze(0)
        else:
            point_feats = torch.zeros(batch, max_pts, pt_c, device=device, dtype=enc_feat.dtype)
            point_to_sp = torch.full((batch, max_pts), -1, device=device, dtype=torch.long)
            for b, (pf, p2sp) in enumerate(zip(pt_feat_list, p2sp_list)):
                point_feats[b, :pf.shape[0]] = pf
                point_to_sp[b, :p2sp.shape[0]] = p2sp

        return (
            enc_xyz,
            enc_feat.permute(1, 0, 2),
            point_feats,
            point_to_sp,
            enc_mask,
        )


class ModelVote2capDetr(nn.Module):

    def __init__(
            self,
            encoder3d,
            dataset_config,
    ):
        super().__init__()

        self.encoder3d = encoder3d
        self.num_semcls = dataset_config.num_semcls

    def run_encoder(self, point_clouds, instance_labels=None):
        return self.encoder3d(point_clouds, instance_labels)

    def forward(self, inputs, n_splits=-1, is_eval: bool = False, order='xyz'):

        point_clouds = inputs["point_clouds"]

        instance_labels = inputs.get("instance_labels") # [1, 40000]

        (
            enc_xyz,
            enc_features,
            point_feats,
            point_to_sp,
            enc_mask,
        ) = self.run_encoder(point_clouds, instance_labels)

        enc_features = enc_features.permute(1, 2, 0)  # [N,B,C] → [B, C, N_sp]（captioner 再 permute 成 [B,N,C]）

        use_external_proposals = is_eval and "proposal_box_corners" in inputs
        if use_external_proposals:
            box_corners = inputs["proposal_box_corners"]
        else:
            box_corners = inputs["gt_box_corners"]  # [B, nqueries, 8, 3]
        box_centers = box_corners.mean(dim=2).contiguous()  # [B, nqueries, 3]
        query_xyz = box_centers  # keep interface for ov-det variant if needed

        # 由 GT 槽位构造 sem_cls_logits（末类为背景）
        batch_size, nqueries, _, _ = box_corners.shape
        num_classes = self.num_semcls + 1
        device = point_clouds.device
        out_dtype = point_clouds.dtype

        pos_m = 50.0
        neg_m = -50.0

        # 初始化：全部设为背景（最后一维=高分）
        sem_cls_logits = torch.full((batch_size, nqueries, num_classes), neg_m, device=device)
        sem_cls_logits[..., -1] = pos_m

        # 获取有效GT框
        if use_external_proposals:
            gt_present = inputs.get("proposal_present")
            gt_sem_cls = inputs.get("proposal_sem_cls")
        else:
            gt_present = inputs.get("gt_box_present")
            gt_sem_cls = inputs.get("gt_box_sem_cls_label")

        if gt_present is not None and gt_sem_cls is not None:
            # 有效mask + 类别
            present = (gt_present.to(device) > 0.5).squeeze(-1)  # [B, Q]
            cls = gt_sem_cls.long().to(device).squeeze(-1).clamp(0, self.num_semcls - 1)
            
            # 只给有效物体设置正确类别
            bi, bj = present.nonzero(as_tuple=True)
            if bi.numel() > 0:
                sem_cls_logits[bi, bj, :] = neg_m
                sem_cls_logits[bi, bj, cls[bi, bj]] = pos_m

        # 计算概率
        sem_cls_prob = torch.softmax(sem_cls_logits, dim=-1) # [B, nqueries, num_classes]
        objectness_prob = 1.0 - sem_cls_prob[..., -1] # [B, nqueries]

        sem_cls_logits = sem_cls_logits.to(out_dtype)
        sem_cls_prob = sem_cls_prob.to(out_dtype)
        objectness_prob = objectness_prob.to(out_dtype)

        loss = torch.zeros((), device=point_clouds.device, dtype=torch.float32)

        output = {
            "loss": loss,
            "box_corners": box_corners,
            "enc_features": enc_features,
            "enc_xyz": enc_xyz,
            "enc_mask": enc_mask,
            "query_xyz": query_xyz,
            "point_feats": point_feats,
            "point_to_sp": point_to_sp,
            "sem_cls_logits": sem_cls_logits,
            "sem_cls_prob": sem_cls_prob,
            "objectness_prob": objectness_prob
        }
        if use_external_proposals and "proposal_masks" in inputs:
            output["proposal_masks"] = inputs["proposal_masks"]
        return output


def detector(args, dataset_config):
    cfg = ModelConfig(args, dataset_config)
    spt_preset = getattr(args, "spt_preset", "default")
    partition_ckpt = getattr(args, "ezsp_partition_ckpt", None)
    semantic_ckpt = getattr(args, "ezsp_semantic_ckpt", None)
    if spt_preset == "default" and (partition_ckpt or semantic_ckpt):
        spt_preset = "ezsp_scannet"
    if spt_preset == "ezsp_scannet" and not args.use_color:
        raise ValueError("The pretrained SPT encoder requires --use_color.")
    if spt_preset == "ezsp_scannet" and not (partition_ckpt and semantic_ckpt):
        raise ValueError(
            "The EZ-SP preset requires both --ezsp_partition_ckpt and "
            "--ezsp_semantic_ckpt."
        )
    encoder3d = P2SPEncoder(
        in_dim=cfg.in_channel if cfg.in_channel > 0 else 3,
        out_dim=cfg.enc_dim,
        k_nn=cfg.p2sp_knn,
        p2sp_reg=cfg.p2sp_reg,
        p2sp_min_size=cfg.p2sp_min_size,
        p2sp_edge_weight_mode=cfg.p2sp_edge_weight_mode,
        p2sp_edge_reduce=cfg.p2sp_edge_reduce,
        p2sp_k_isolated=cfg.p2sp_k_isolated,
        spt_preset=spt_preset,
        ezsp_partition_ckpt=partition_ckpt,
        ezsp_semantic_ckpt=semantic_ckpt,
    )
    model = ModelVote2capDetr(
        encoder3d,
        cfg.dataset_config,
    )
    return model
