# Copyright (c) Facebook, Inc. and its affiliates.

""" 
Modified from https://github.com/facebookresearch/votenet
Dataset for object bounding box regression.
An axis aligned bounding box is parameterized by (cx,cy,cz) and (dx,dy,dz)
where (cx,cy,cz) is the center point of the box, dx is the x-axis length of the box.
"""
import multiprocessing as mp
import os
import pickle

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

import libs.pc_utils as pc_util
from libs.pc_utils import scale_points, shift_scale_points
from libs.random_cuboid import RandomCuboid

IGNORE_LABEL = -100
BASE = "."  ## Replace with path to dataset
# root_dir = '/storage2/TEV/datasets/ScanNet/ll3da'
DATASET_METADATA_DIR = os.path.join(BASE, "datasets", "scannet", "meta_data")


class ScanNetBaseDataset(Dataset):
    def __init__(
            self,
            args,
            dataset_config,
            split_set="train",
            num_points=100000,
            use_color=False,
            use_normal=False,
            use_multiview=False,
            use_height=False,
            augment=False,
            use_random_cuboid=True,
            random_cuboid_min_points=30000,
    ):

        self.dataset_config = dataset_config
        # assert split_set in ["train", "val"]

        root_dir = args.root_dir
        meta_data_dir = DATASET_METADATA_DIR

        self.data_path = root_dir
        all_scan_names = list(
            set(
                [
                    os.path.basename(x)[0:12]
                    for x in os.listdir(self.data_path)
                    if x.startswith("scene")
                ]
            )
        )
        if 'test' in split_set:
            split_set = 'test'

        if split_set == "all":
            self.scan_names = all_scan_names
        elif split_set in ["train", "val", "test"]:
            split_filenames = os.path.join(meta_data_dir, f"scannetv2_{split_set}.txt")

            with open(split_filenames, "r") as f:
                self.scan_names = f.read().splitlines()
            # remove unavailiable scans
            num_scans = len(self.scan_names)
            self.scan_names = [
                sname for sname in self.scan_names if sname in all_scan_names
            ]
            print(f"kept {len(self.scan_names)} scans out of {num_scans}")
        else:
            raise ValueError(f"Unknown split name {split_set}")

        self.num_points = num_points
        self.use_color = use_color
        self.use_normal = use_normal
        self.use_multiview = use_multiview
        self.use_height = use_height
        self.augment = augment
        self.use_random_cuboid = use_random_cuboid
        self.compute_votes = getattr(args, "detector", None) != "p2sp"
        self.random_cuboid_augmentor = RandomCuboid(min_points=random_cuboid_min_points)
        self.center_normalizing_range = [
            np.zeros((1, 3), dtype=np.float32),
            np.ones((1, 3), dtype=np.float32),
        ]

        self.multiview_data = {}
        self.mask3d_root = getattr(args, "mask3d_root", None)
        self.mask3d_axis_align = None
        self.mask3d_attributes = None
        if self.mask3d_root and split_set != "train":
            eval_dir = os.path.join(
                self.mask3d_root, "eval_info", "densecap_scanrefer"
            )
            required = [
                os.path.join(self.mask3d_root, "val"),
                os.path.join(self.mask3d_root, "scannet_axis_align_matrix_trainval.pkl"),
                os.path.join(eval_dir, "mask3d_inst_seg"),
                os.path.join(eval_dir, "scannet_mask3d_val_attributes.pt"),
            ]
            missing = [path for path in required if not os.path.exists(path)]
            if missing:
                raise FileNotFoundError(
                    "Mask3D validation data are incomplete:\n" + "\n".join(missing)
                )
            with open(required[1], "rb") as f:
                self.mask3d_axis_align = pickle.load(f)
            self.mask3d_attributes = torch.load(
                required[3], map_location="cpu", weights_only=False
            )

    def __len__(self):
        return len(self.scan_names)

    def _get_mask3d_proposals(self, scan_name, point_cloud_xyz, proposal_ids=None):
        """Map Mask3D point masks to HiSP voxels.

        Explicit ``proposal_ids`` follow ScanRefer's released pred-id/box
        protocol; ``None`` loads all proposals for Nr3D and derives each box
        from its own mask.
        """
        if self.mask3d_root is None:
            raise RuntimeError("--mask3d_root is required for Mask3D proposals.")

        eval_dir = os.path.join(
            self.mask3d_root, "eval_info", "densecap_scanrefer"
        )
        source_path = os.path.join(self.mask3d_root, "val", f"{scan_name}.pth")
        mask_path = os.path.join(eval_dir, "mask3d_inst_seg", f"{scan_name}.pt")
        if not os.path.isfile(source_path) or not os.path.isfile(mask_path):
            raise FileNotFoundError(
                f"Missing Mask3D scene data for {scan_name}: "
                f"{source_path} or {mask_path}"
            )
        if scan_name not in self.mask3d_axis_align:
            raise KeyError(f"No axis-alignment matrix for {scan_name}.")
        if scan_name not in self.mask3d_attributes:
            raise KeyError(f"No Mask3D box attributes for {scan_name}.")

        source = torch.load(source_path, map_location="cpu", weights_only=False)
        proposals = torch.load(mask_path, map_location="cpu", weights_only=False)
        attributes = self.mask3d_attributes[scan_name]
        locs = torch.as_tensor(attributes["locs"]).cpu().numpy().astype(np.float32)
        labels = attributes.get("objects", ["others"] * len(proposals))
        if len(proposals) != locs.shape[0]:
            raise ValueError(
                f"{scan_name}: {len(proposals)} masks but {locs.shape[0]} boxes."
            )

        coord = np.asarray(source["coord"], dtype=np.float64)
        align = np.asarray(self.mask3d_axis_align[scan_name], dtype=np.float64)
        aligned = np.concatenate(
            [coord, np.ones((coord.shape[0], 1), dtype=np.float64)], axis=1
        ).dot(align.T)[:, :3]
        source_voxels = np.rint(aligned / 0.02).astype(np.int64)
        target_voxels = np.rint(
            np.asarray(point_cloud_xyz, dtype=np.float64) / 0.02
        ).astype(np.int64)

        # Vectorized exact join between source points and HiSP voxel centers.
        # A HiSP point is a pooled coordinate, so re-quantizing those floating
        # point centers can occasionally give the same 2 cm key to more than
        # one row.  This is valid and must be handled as a one-to-many voxel
        # join rather than rejected as a malformed scene.
        key_dtype = np.dtype([("x", "<i8"), ("y", "<i8"), ("z", "<i8")])
        source_keys = np.ascontiguousarray(source_voxels).view(key_dtype).reshape(-1)
        target_keys = np.ascontiguousarray(target_voxels).view(key_dtype).reshape(-1)
        order = np.argsort(target_keys)
        sorted_target = target_keys[order]
        positions = np.searchsorted(sorted_target, source_keys)
        valid = positions < sorted_target.shape[0]
        valid_indices = np.flatnonzero(valid)
        valid[valid_indices] = (
            sorted_target[positions[valid_indices]] == source_keys[valid_indices]
        )
        source_coverage = float(valid.mean()) if valid.size else 0.0
        unique_source_keys = np.unique(source_keys)
        target_positions = np.searchsorted(unique_source_keys, target_keys)
        target_valid = target_positions < unique_source_keys.shape[0]
        target_valid_indices = np.flatnonzero(target_valid)
        target_valid[target_valid_indices] = (
            unique_source_keys[target_positions[target_valid_indices]]
            == target_keys[target_valid_indices]
        )
        target_coverage = (
            float(target_valid.mean()) if target_valid.size else 0.0
        )
        if source_coverage < 0.95 or target_coverage < 0.95:
            raise RuntimeError(
                f"{scan_name}: Mask3D/HiSP 2 cm voxel coverage is "
                f"source={source_coverage:.2%}, target={target_coverage:.2%}; "
                "check axis alignment and preprocessing."
            )

        max_num_obj = self.dataset_config.max_num_obj
        if len(proposals) > max_num_obj:
            raise ValueError(
                f"{scan_name}: {len(proposals)} proposals exceed max_num_obj={max_num_obj}."
            )

        active_ids = (
            range(len(proposals)) if proposal_ids is None else sorted(set(proposal_ids))
        )
        proposal_masks = np.zeros(
            (max_num_obj, target_voxels.shape[0]), dtype=np.bool_
        )
        proposal_present = np.zeros(max_num_obj, dtype=np.float32)
        proposal_sem_cls = np.full(
            max_num_obj, self.dataset_config.type2class["others"], dtype=np.int64
        )
        centers = np.zeros((max_num_obj, 3), dtype=np.float32)
        sizes = np.zeros((max_num_obj, 3), dtype=np.float32)
        use_mask_boxes = proposal_ids is None
        if not use_mask_boxes:
            # ScanRefer's published 3D-LLaVA protocol evaluates the released
            # attribute box at each official pred_id.  Preserve it exactly.
            centers[:locs.shape[0]] = locs[:, :3]
            sizes[:locs.shape[0]] = locs[:, 3:6]
        for pred_id in active_ids:
            if pred_id < 0 or pred_id >= len(proposals):
                raise IndexError(f"{scan_name}: invalid Mask3D pred_id {pred_id}.")
            source_indices = np.asarray(
                proposals[pred_id]["segments"], dtype=np.int64
            )
            if source_indices.size and (
                source_indices.min() < 0 or source_indices.max() >= coord.shape[0]
            ):
                raise IndexError(f"{scan_name}: proposal {pred_id} has invalid point indices.")
            if not source_indices.size:
                continue
            if use_mask_boxes:
                # Nr3D has no released pred_id-to-GT protocol.  Derive the box
                # from this exact mask so the described instance and the box
                # used for IoU matching can never come from different slots.
                proposal_xyz = aligned[source_indices]
                xyz_min, xyz_max = proposal_xyz.min(0), proposal_xyz.max(0)
                centers[pred_id] = 0.5 * (xyz_min + xyz_max)
                sizes[pred_id] = xyz_max - xyz_min
            # Downsample the point-level Mask3D mask by voxel-key membership.
            # This marks every HiSP row belonging to a selected source voxel,
            # including the rare case of duplicate target quantization keys.
            selected_keys = np.unique(source_keys[source_indices])
            selected_positions = np.searchsorted(selected_keys, target_keys)
            selected = selected_positions < selected_keys.shape[0]
            selected_indices = np.flatnonzero(selected)
            selected[selected_indices] = (
                selected_keys[selected_positions[selected_indices]]
                == target_keys[selected_indices]
            )
            if not bool(selected.any()):
                continue
            proposal_masks[pred_id, selected] = True
            proposal_present[pred_id] = 1.0
            label = str(proposals[pred_id].get("label", labels[pred_id])).lower()
            proposal_sem_cls[pred_id] = self.dataset_config.type2class.get(
                label, self.dataset_config.type2class["others"]
            )

        angles = np.zeros((1, max_num_obj), dtype=np.float32)
        corners = self.dataset_config.box_parametrization_to_corners_np(
            centers[None], sizes[None], angles
        )[0].astype(np.float32)
        return {
            "proposal_box_corners": corners,
            "proposal_present": proposal_present,
            "proposal_sem_cls": proposal_sem_cls,
            "proposal_masks": proposal_masks,
        }

    def _get_scan_data(self, scan_name):
        mesh_vertices = np.load(os.path.join(self.data_path, scan_name) + "_aligned_vert.npy")
        instance_labels = np.load(
            os.path.join(self.data_path, scan_name) + "_ins_label.npy"
        )
        semantic_labels = np.load(
            os.path.join(self.data_path, scan_name) + "_sem_label.npy"
        )
        instance_bboxes = np.load(os.path.join(self.data_path, scan_name) + "_aligned_bbox.npy")

        if not self.use_color:
            point_cloud = mesh_vertices[:, 0:3]  # do not use color for now
            pcl_color = mesh_vertices[:, 3:6]
        else:
            point_cloud = mesh_vertices[:, 0:6]
            point_cloud[:, 3:] = np.clip(point_cloud[:, 3:] / 255.0, 0.0, 1.0)
            pcl_color = point_cloud[:, 3:]

        if self.use_normal:
            normals = mesh_vertices[:, 6:9]
            point_cloud = np.concatenate([point_cloud, normals], 1)

        if self.use_multiview:
            # load multiview database
            pid = mp.current_process().pid
            if pid not in self.multiview_data:
                self.multiview_data[pid] = h5py.File(
                    os.path.join(self.data_path, 'enet_feats_maxpool.hdf5'),
                    'r', libver='latest'
                )
            multiview = self.multiview_data[pid][scan_name]
            point_cloud = np.concatenate([point_cloud, multiview], 1)

        if self.use_height:
            floor_height = np.percentile(point_cloud[:, 2], 0.99)
            height = point_cloud[:, 2] - floor_height
            point_cloud = np.concatenate([point_cloud, np.expand_dims(height, 1)], 1)

        # ------------------------------- LABELS ------------------------------
        MAX_NUM_OBJ = self.dataset_config.max_num_obj
        target_bboxes = np.zeros((MAX_NUM_OBJ, 6), dtype=np.float32)
        target_bboxes_mask = np.zeros((MAX_NUM_OBJ), dtype=np.float32)
        angle_classes = np.zeros((MAX_NUM_OBJ,), dtype=np.int64)
        angle_residuals = np.zeros((MAX_NUM_OBJ,), dtype=np.float32)
        # raw_sizes = np.zeros((MAX_NUM_OBJ, 3), dtype=np.float32)
        raw_angles = np.zeros((MAX_NUM_OBJ,), dtype=np.float32)
        object_ids = np.zeros((MAX_NUM_OBJ,), dtype=np.int64)

        if self.augment and self.use_random_cuboid:
            (
                point_cloud,
                instance_bboxes,
                per_point_labels,
            ) = self.random_cuboid_augmentor(
                point_cloud, instance_bboxes, [instance_labels, semantic_labels]
            )
            
            instance_labels = per_point_labels[0]
            semantic_labels = per_point_labels[1]

        # Newly exported scene files are already voxelized at 2 cm.
        target_bboxes_mask[0: instance_bboxes.shape[0]] = 1
        target_bboxes[0: instance_bboxes.shape[0], :] = instance_bboxes[:, 0:6]

        # ------------------------------- DATA AUGMENTATION ------------------------------
        if self.augment:

            if np.random.random() > 0.5:
                # Flipping along the YZ plane
                point_cloud[:, 0] = -1 * point_cloud[:, 0]
                target_bboxes[:, 0] = -1 * target_bboxes[:, 0]

            if np.random.random() > 0.5:
                # Flipping along the XZ plane
                point_cloud[:, 1] = -1 * point_cloud[:, 1]
                target_bboxes[:, 1] = -1 * target_bboxes[:, 1]

            # Rotation along up-axis/Z-axis
            rot_angle = (np.random.random() * np.pi / 18) - np.pi / 36  # -5 ~ +5 degree
            rot_mat = pc_util.rotz(rot_angle)
            point_cloud[:, 0:3] = np.dot(point_cloud[:, 0:3], np.transpose(rot_mat))
            target_bboxes = self.dataset_config.rotate_aligned_boxes(
                target_bboxes, rot_mat
            )

        raw_sizes = target_bboxes[:, 3:6]
        point_cloud_dims_min = point_cloud[..., :3].min(axis=0)
        point_cloud_dims_max = point_cloud[..., :3].max(axis=0)

        box_centers = target_bboxes.astype(np.float32)[:, 0:3]
        box_centers_normalized = shift_scale_points(
            box_centers[None, ...],
            src_range=[
                point_cloud_dims_min[None, ...],
                point_cloud_dims_max[None, ...],
            ],
            dst_range=self.center_normalizing_range,
        )
        box_centers_normalized = box_centers_normalized.squeeze(0)
        box_centers_normalized = box_centers_normalized * target_bboxes_mask[..., None]
        mult_factor = point_cloud_dims_max - point_cloud_dims_min
        box_sizes_normalized = scale_points(
            raw_sizes.astype(np.float32)[None, ...],
            mult_factor=1.0 / mult_factor[None, ...],
        )
        box_sizes_normalized = box_sizes_normalized.squeeze(0)

        box_corners = self.dataset_config.box_parametrization_to_corners_np(
            box_centers[None, ...],
            raw_sizes.astype(np.float32)[None, ...],
            raw_angles.astype(np.float32)[None, ...],
        )
        box_corners = box_corners.squeeze(0)
        object_ids[:instance_bboxes.shape[0]] = instance_bboxes[:, -1]

        ret_dict = {}
        ret_dict["point_clouds"] = point_cloud.astype(np.float32)
        ret_dict["gt_box_corners"] = box_corners.astype(np.float32)
        ret_dict["gt_box_centers"] = box_centers.astype(np.float32)
        ret_dict["gt_box_centers_normalized"] = box_centers_normalized.astype(
            np.float32
        )
        ret_dict["gt_angle_class_label"] = angle_classes.astype(np.int64)
        ret_dict["gt_angle_residual_label"] = angle_residuals.astype(np.float32)
        target_bboxes_semcls = np.zeros((MAX_NUM_OBJ))
        target_bboxes_semcls[0: instance_bboxes.shape[0]] = [
            self.dataset_config.nyu40id2class.get(x, -1)
            for x in instance_bboxes[:, -2][0: instance_bboxes.shape[0]]
        ]
        ret_dict["gt_box_sem_cls_label"] = target_bboxes_semcls.astype(np.int64)
        ret_dict["gt_box_present"] = target_bboxes_mask.astype(np.float32)
        ret_dict["pcl_color"] = pcl_color
        ret_dict["gt_box_sizes"] = raw_sizes.astype(np.float32)
        ret_dict["gt_box_sizes_normalized"] = box_sizes_normalized.astype(np.float32)
        ret_dict["gt_box_angles"] = raw_angles.astype(np.float32)
        ret_dict["point_cloud_dims_min"] = point_cloud_dims_min.astype(np.float32)
        ret_dict["point_cloud_dims_max"] = point_cloud_dims_max.astype(np.float32)
        ret_dict["gt_object_ids"] = object_ids.astype(np.int64)

        if self.compute_votes:
            # Vote-based detectors still need their original supervision.
            n = point_cloud.shape[0]
            point_votes = np.zeros([n, 3])
            point_votes_mask = np.zeros(n)
            for i_instance in np.unique(instance_labels):
                ind = np.where(instance_labels == i_instance)[0]
                if semantic_labels[ind[0]] in self.dataset_config.nyu40ids:
                    x = point_cloud[ind, :3]
                    center = 0.5 * (x.min(0) + x.max(0))
                    point_votes[ind, :] = center - x
                    point_votes_mask[ind] = 1.0
            ret_dict['vote_label'] = np.tile(point_votes, (1, 3)).astype(np.float32)
            ret_dict['vote_label_mask'] = point_votes_mask.astype(np.int64)
        ret_dict['instance_labels'] = instance_labels.astype(np.int64)
        ret_dict['semantic_labels'] = semantic_labels.astype(np.int64)

        return ret_dict

    def __getitem__(self, idx):
        scan_name = self.scan_names[idx]
        ret_dict = self._get_scan_data(scan_name)
        ret_dict["scan_idx"] = np.array(idx).astype(np.int64)
        return ret_dict


if __name__ == '__main__':
    from libs.lib_vis import visualize_clusters

    data_path = '/data/disk1/data/scannet/scannet_llm'
    scan_name = 'scene0606_01'
    mesh_vertices = np.load(os.path.join(data_path, scan_name) + "_aligned_vert.npy")
    instance_labels = np.load(
        os.path.join(data_path, scan_name) + "_ins_label.npy"
    )
    semantic_labels = np.load(
        os.path.join(data_path, scan_name) + "_sem_label.npy"
    )
    instance_bboxes = np.load(os.path.join(data_path, scan_name) + "_aligned_bbox.npy")

    visualize_clusters(mesh_vertices[:, :3], instance_labels.reshape(-1), 'instance')
    # vis_points(mesh_vertices[:,:3], scan_name)
