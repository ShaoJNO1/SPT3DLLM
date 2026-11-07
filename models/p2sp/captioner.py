from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as nnf
from torch import nn, Tensor
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AttentionInterface,
    AttentionMaskInterface,
)
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

from datasets.task_prompts import configure_llm_tokenizer
from libs.box_util import flip_axis_to_depth_tensor, in_hull


SUPPORTED_QWEN_MODEL_TYPES = {"qwen2", "qwen3"}


def p2sp_sdpa_attention_forward(
    module, query, key, value, attention_mask, dropout=0.0,
    scaling=None, is_causal=None, **kwargs,
):
    """Run normal SDPA; expose explicit prediction rows (legacy fallback: final row)."""
    capture_attention = kwargs.get("output_attentions", False)
    sdpa_kwargs = dict(kwargs)
    query_indices = sdpa_kwargs.pop("p2sp_query_indices", None)
    sdpa_kwargs["output_attentions"] = False
    attn_output, _ = sdpa_attention_forward(
        module, query, key, value, attention_mask,
        dropout=dropout, scaling=scaling, is_causal=is_causal, **sdpa_kwargs,
    )
    if not capture_attention:
        return attn_output, None

    if key.shape[1] != query.shape[1]:
        key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
    scale = scaling if scaling is not None else module.scaling
    if query_indices is None:
        # Casting only softmax to FP32 is too late if the QK product has
        # already overflowed in FP16. Keep this legacy fallback numerically safe.
        scores = torch.matmul(
            query[:, :, -1:, :].float(), key.float().transpose(-2, -1),
        ) * scale
    else:
        scores = torch.matmul(
            query.index_select(-2, query_indices).float(), key.float().transpose(-2, -1),
        ) * scale
    if attention_mask is not None:
        row_mask = attention_mask[..., :key.shape[-2]]
        if query_indices is None:
            row_mask = row_mask[..., -1:, :]
        elif row_mask.shape[-2] != 1:
            row_mask = row_mask.index_select(-2, query_indices)
        if row_mask.dtype == torch.bool:
            scores = scores.masked_fill(~row_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + row_mask
    if query_indices is not None:
        # SDPA can omit the explicit causal mask. Earlier answer-prediction
        # rows must still not see the answer token itself or later text.
        key_positions = torch.arange(key.shape[-2], device=query.device)
        query_positions = query_indices + key.shape[-2] - query.shape[-2]
        scores = scores.masked_fill(
            key_positions[None, :] > query_positions[:, None],
            torch.finfo(scores.dtype).min,
        )
    attention = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return attn_output, attention


AttentionInterface.register("p2sp_sdpa", p2sp_sdpa_attention_forward)
AttentionMaskInterface.register("p2sp_sdpa", sdpa_mask)


class PromptEncoder(nn.Module):

    def __init__(self, encoder_hidden_size):
        super(PromptEncoder, self).__init__()
        self.encoder_hidden_size = encoder_hidden_size

    def forward(
        self,
        box_query: Optional[Tensor] = None,
        box_qmask: Optional[Tensor] = None,
        click_query: Optional[Tensor] = None,
        click_qmask: Optional[Tensor] = None,
        batch_size: int = 1,
        device: torch.device = None,
    ) -> Tensor:
        num_prompts = None
        if box_query is not None:
            num_prompts = box_query.shape[1]
            device = box_query.device
        elif click_query is not None:
            num_prompts = click_query.shape[1]
            device = click_query.device
        if num_prompts is None:
            return torch.zeros(batch_size, 0, device=device)

        prompt_mask = torch.zeros(batch_size, num_prompts, device=device)

        if box_query is not None:
            box_query = box_query.contiguous()
            box_valid = box_query.abs().flatten(2).sum(dim=-1) > 0
            if box_qmask is None:
                box_mask = torch.ones_like(box_valid, dtype=prompt_mask.dtype)
                box_active = box_valid
            else:
                box_mask = box_qmask.to(device).view(batch_size, -1)
                if box_mask.shape[1] != num_prompts:
                    box_mask = box_mask[:, :num_prompts]
                box_active = box_mask > 0
            prompt_mask = torch.where(box_active, box_mask, prompt_mask)

        if click_query is not None:
            click_query = click_query.contiguous()
            click_valid = click_query.abs().sum(dim=-1) > 0
            if click_qmask is None:
                click_mask = torch.ones_like(click_valid, dtype=prompt_mask.dtype)
                click_active = click_valid & (prompt_mask == 0)
            else:
                click_mask = click_qmask.to(device).view(batch_size, -1)
                if click_mask.shape[1] != num_prompts:
                    click_mask = click_mask[:, :num_prompts]
                click_active = (click_mask > 0) & (prompt_mask == 0)
            prompt_mask = torch.where(click_active, click_mask, prompt_mask)

        return prompt_mask


class Captioner(nn.Module):

    def train(self, mode: bool = True):
        super().train(mode)
        if hasattr(self.transformer, 'peft_config'):
            return self
        if self.freeze_llm is True:
            # Keep the frozen backbone in the parent's mode.  Hugging Face
            # activates gradient checkpointing only while the module is in
            # training mode; parameter freezing is controlled below.
            for param in self.transformer.parameters():
                param.requires_grad = False
        return self

    def __init__(self, args):
        super(Captioner, self).__init__()

        self.encoder_hidden_size = 128
        self.sp_feat_dim = 128  # SPT only
        requested_dtype = getattr(args, 'llm_dtype', 'auto')
        native_bf16 = (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 8
            and torch.cuda.is_bf16_supported()
        )
        if requested_dtype == 'bfloat16' and not native_bf16:
            raise ValueError('--llm_dtype bfloat16 requires native BF16 CUDA support; use float16 on V100.')
        self.dtype = (
            torch.bfloat16 if requested_dtype == 'bfloat16'
            or (requested_dtype == 'auto' and native_bf16) else torch.float16
        )
        self.max_gen_len = int(getattr(args, 'max_gen_len', 32))
        if self.max_gen_len < 1:
            raise ValueError('--max_gen_len must be positive.')
        self.freeze_llm = args.freeze_llm
        self.use_gradient_checkpointing = not getattr(
            args, 'no_gradient_checkpointing', False
        )

        self.tokenizer = configure_llm_tokenizer(
            AutoTokenizer.from_pretrained(args.vocab)
        )
        self.lora_layers = []
        loading_info = {}
        try:
            load_result = AutoModelForCausalLM.from_pretrained(
                args.vocab,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                output_loading_info=True,
            )
        except TypeError:
            # Transformers 4.x names this argument torch_dtype, whereas 5.x
            # accepts dtype. V100 stays FP16; native-BF16 GPUs can retain
            # the pretrained Qwen3 exponent range.
            load_result = AutoModelForCausalLM.from_pretrained(
                args.vocab,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                output_loading_info=True,
            )
        if isinstance(load_result, tuple):
            self.transformer, loading_info = load_result
        else:
            self.transformer = load_result
        self.n_embd = self.transformer.config.hidden_size
        n_layer = int(self.transformer.config.num_hidden_layers)
        model_type = getattr(self.transformer.config, 'model_type', None)
        if model_type not in SUPPORTED_QWEN_MODEL_TYPES:
            raise ValueError(
                "P2SP supports Qwen2/Qwen2.5 and Qwen3 causal language models; "
                f"loaded model_type={model_type!r}."
            )
        if n_layer != 36:
            raise ValueError(
                "The current attention-alignment configuration expects a 36-layer "
                f"Qwen backbone, but {args.vocab} has {n_layer} layers."
            )
        self.llm_model_type = model_type
        if self.freeze_llm and self.use_gradient_checkpointing and hasattr(
                self.transformer, 'gradient_checkpointing_enable'):
            self.transformer.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False},
            )
            self.transformer.config.use_cache = False
        attn_start_layer = int(getattr(args, 'attn_start_layer', 0))
        if not 0 <= attn_start_layer < n_layer:
            raise ValueError(
                f"--attn_start_layer must be in [0, {n_layer - 1}], "
                f"got {attn_start_layer}."
            )
        self.attn_layers = list(range(attn_start_layer, n_layer))

        is_primary = (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
        )
        if is_primary:
            print(
                f"[P2SP] tokenizer={self.tokenizer.name_or_path}; "
                f"add_bos_token={getattr(self.tokenizer, 'add_bos_token', None)}; "
                f"bos={self.tokenizer.bos_token_id}; "
                f"unk={self.tokenizer.unk_token_id}; "
                f"pad={self.tokenizer.pad_token_id}; "
                f"eos={self.tokenizer.eos_token_id}"
            )
            missing = loading_info.get('missing_keys', [])
            unexpected = loading_info.get('unexpected_keys', [])
            mismatched = loading_info.get('mismatched_keys', [])
            print(
                f"[P2SP] LLM loaded from {args.vocab}: "
                f"layers={self.transformer.config.num_hidden_layers}, "
                f"{len(self.transformer.state_dict())} active state tensors; "
                f"missing={len(missing)}, unexpected={len(unexpected)}, "
                f"mismatched={len(mismatched)}"
            )
            print(f"[P2SP] LLM dtype={self.dtype}; QA max_new_tokens={self.max_gen_len}")
            if self.freeze_llm:
                print(
                    "[P2SP] LLM frozen; gradient checkpointing="
                    f"{getattr(self.transformer, 'is_gradient_checkpointing', False)}; "
                    f"use_cache={self.transformer.config.use_cache}"
                )
            for name in missing:
                print(f"  [LLM_MISSING] {name}")
            for name in unexpected:
                print(f"  [LLM_UNEXPECTED] {name}")
            for item in mismatched:
                print(f"  [LLM_SHAPE_MISMATCH] {item}")

        if getattr(args, 'lora_enable', False):
            from peft import LoraConfig, get_peft_model
            if self.use_gradient_checkpointing and hasattr(
                    self.transformer, 'gradient_checkpointing_enable'):
                self.transformer.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={'use_reentrant': False},
                )
            # Apply LoRA to one explicit consecutive range of Qwen layers (qkv).
            lora_start_layer = int(getattr(args, 'lora_start_layer', 0))
            lora_num_layers = int(getattr(args, 'lora_num_layers', 4))
            if not 0 <= lora_start_layer < n_layer:
                raise ValueError(
                    f"--lora_start_layer must be in [0, {n_layer - 1}], "
                    f"got {lora_start_layer}."
                )
            if lora_num_layers <= 0:
                raise ValueError("--lora_num_layers must be positive when LoRA is enabled.")
            lora_end_layer = lora_start_layer + lora_num_layers
            if lora_end_layer > n_layer:
                raise ValueError(
                    "The requested LoRA range exceeds the Qwen backbone: "
                    f"start={lora_start_layer}, count={lora_num_layers}, "
                    f"layers={n_layer}."
                )
            self.lora_layers = list(range(lora_start_layer, lora_end_layer))
            self.transformer = get_peft_model(
                self.transformer,
                LoraConfig(
                    r=32,
                    lora_alpha=32,
                    target_modules=["q_proj", "k_proj", "v_proj"],
                    layers_to_transform=self.lora_layers,
                    lora_dropout=0,
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
            if hasattr(self.transformer, 'config'):
                self.transformer.config.use_cache = False
                self.transformer.config._attn_implementation = "sdpa"
            if (self.use_gradient_checkpointing
                    and hasattr(self.transformer, 'enable_input_require_grads')):
                self.transformer.enable_input_require_grads()
            # PEFT freezes the base model and exposes only adapter parameters.
            # --freeze_llm therefore means "freeze the Qwen backbone", not
            # "freeze the LoRA adapters as well".  The previous blanket loop
            # accidentally disabled all LoRA learning.
            if self.freeze_llm:
                for name, param in self.transformer.named_parameters():
                    param.requires_grad = "lora_" in name
            trainable_lora = [
                name for name, param in self.transformer.named_parameters()
                if param.requires_grad and "lora_" in name
            ]
            if not trainable_lora:
                raise RuntimeError(
                    "LoRA was enabled, but no LoRA parameters are trainable. "
                    "Check the target modules and layer range."
                )
            if self.freeze_llm:
                trainable_non_lora = [
                    name for name, param in self.transformer.named_parameters()
                    if param.requires_grad and "lora_" not in name
                ]
                if trainable_non_lora:
                    raise RuntimeError(
                        "--freeze_llm left non-LoRA Qwen parameters trainable: "
                        + ", ".join(trainable_non_lora[:5])
                    )
            if is_primary:
                print(
                    f"[P2SP] {model_type} LoRA enabled: layers={self.lora_layers}, "
                    "targets=['q_proj', 'k_proj', 'v_proj'], "
                    "rank=32, alpha=32, dropout=0; "
                    f"trainable adapter tensors={len(trainable_lora)}; "
                    f"attention supervision layers={self.attn_layers}; "
                    f"backbone frozen={self.freeze_llm}; "
                    "gradient checkpointing="
                    f"{getattr(self.transformer, 'is_gradient_checkpointing', False)}"
                )

        self.prompt_encoder = PromptEncoder(self.encoder_hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(self.sp_feat_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, self.n_embd),
        )
        self.proj_norm = nn.LayerNorm(self.sp_feat_dim)
        self.vp_proj = nn.Sequential(
            nn.Linear(self.sp_feat_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, self.n_embd),
        )
        self.vp_proj_norm = nn.LayerNorm(self.sp_feat_dim)
        im_end_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        unk_id = self.tokenizer.unk_token_id
        stop_id = self.tokenizer.eos_token_id if (
            im_end_id is None or (unk_id is not None and im_end_id == unk_id)
        ) else im_end_id
        self.caption_config = {
            'early_stopping': True,
            'eos_token_id': stop_id,
            'num_beams': 4 if args.use_beam_search is True else None,
        }
        self.train()

    def loss_caption(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        loss_per_word = nnf.cross_entropy(
            logits.float().permute(0, 2, 1).contiguous(),
            target,
            reduction='none',
        )
        return torch.sum(loss_per_word * mask) / torch.sum(mask + 1e-6)

    def _project_enc_tokens(self, encoder_hidden_states: Tensor) -> Tensor:
        encoder_hidden_states = self.proj_norm(encoder_hidden_states)
        return self.proj(encoder_hidden_states)

    def _project_vp_tokens(self, visual_prompt: Tensor) -> Tensor:
        visual_prompt = self.vp_proj_norm(visual_prompt)
        return self.vp_proj(visual_prompt)

    def _get_instruction_response(
        self,
        detector_output: dict,
        inputs: dict,
        box_query: Tensor = None,
        box_qmask: Tensor = None,
        click_query: Tensor = None,
        click_qmask: Tensor = None,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,
        enc_mask: Optional[Tensor] = None,
    ) -> Tuple[List[Tensor], List[Tensor], Tensor, Tensor]:
        """Prefix: [occupancy-weighted target L3 VP | all L3 SPs | ChatML text]."""
        net_device = inputs["point_clouds"].device
        batch_size = inputs["point_clouds"].shape[0]
        embedding_layer = self.transformer.get_input_embeddings()

        raw_enc = detector_output['enc_features'].permute(0, 2, 1)  # [B,N,128]
        point_to_sp = detector_output.get('point_to_sp')
        if enc_mask is None:
            enc_mask = detector_output.get('enc_mask')
        if enc_mask is not None:
            num_sp = enc_mask.sum(dim=1).long()
        elif point_to_sp is not None:
            valid = point_to_sp >= 0
            num_sp = torch.where(
                valid.any(dim=1),
                point_to_sp.clamp(min=0).max(dim=1).values + 1,
                torch.zeros(batch_size, device=net_device),
            ).long()
        else:
            num_sp = torch.full(
                (batch_size,), raw_enc.shape[1], device=net_device, dtype=torch.long,
            )
        num_sp = num_sp.clamp(max=raw_enc.shape[1])

        pc = inputs["point_clouds"]
        enc_tokens = inputs.get('_eval_enc_tokens')
        if enc_tokens is None:
            enc_tokens = self._project_enc_tokens(raw_enc)

        if input_ids is None:
            input_ids = inputs['instruction']
        if attention_mask is None:
            attention_mask = inputs['instruction_mask']

        prompt_mask = self.prompt_encoder(
            box_query=box_query,
            box_qmask=box_qmask,
            click_query=click_query,
            click_qmask=click_qmask,
            batch_size=batch_size,
            device=net_device,
        )

        text_tokens = inputs.get('_eval_text_tokens')
        if text_tokens is None:
            text_tokens = embedding_layer(input_ids)
        text_start_idx = num_sp.clone()
        prompt_len = torch.zeros(batch_size, device=net_device, dtype=torch.long)

        has_prompt = prompt_mask.shape[1] > 0 and (prompt_mask > 0).any()
        if has_prompt and point_to_sp is not None:
            active = prompt_mask > 0
            prompt_tok = torch.zeros(
                batch_size, prompt_mask.shape[1], self.n_embd,
                device=net_device, dtype=enc_tokens.dtype,
            )
            for b in range(batch_size):
                n = int(num_sp[b].item())
                n_pts = int(pc.shape[1])
                inst = inputs.get("instance_labels")
                if inst is not None:
                    n_pts = min(n_pts, int((inst[b] >= 0).sum().item()))
                if point_to_sp is not None:
                    n_pts = min(n_pts, int(point_to_sp.shape[1]))
                    n_pts = int((point_to_sp[b, :n_pts] >= 0).sum().item())
                if n_pts <= 0 or n <= 0 or not bool(active[b].any()):
                    continue
                xyz = pc[b, :n_pts, :3]
                valid = ((point_to_sp[b, :n_pts] >= 0) &
                         (point_to_sp[b, :n_pts] < n))
                p2sp = point_to_sp[b, :n_pts].clamp(min=0)
                inst_pt = inst[b, :n_pts] if inst is not None else None
                out_q = 0
                for q in active[b].nonzero(as_tuple=True)[0].tolist():
                    box_ok = (
                        box_query is not None
                        and box_query[b, q].abs().flatten().sum() > 0
                        and (box_qmask is None or box_qmask[b, q] > 0)
                    )
                    click_ok = (
                        (not box_ok)
                        and click_query is not None
                        and click_query[b, q].abs().sum() > 0
                    )

                    oid = -1
                    tids = inputs.get("target_obj_ids")
                    if tids is not None:
                        oid = int(tids[b, q].item())
                    elif inputs.get("target_obj_id") is not None:
                        oid = int(inputs["target_obj_id"][b].reshape(-1)[0].item())
                    tgt = oid + 1 if oid >= 0 else -1

                    # Selected proposal mask M. It is GT for the oracle
                    # experiment; Mask3D can provide the same point interface.
                    proposal_mask = inputs.get("proposal_mask")
                    if proposal_mask is not None:
                        prop_m = proposal_mask[b, :n_pts].to(device=xyz.device).bool()
                    elif inst_pt is not None and tgt >= 0:
                        prop_m = inst_pt.eq(tgt)
                    elif box_ok:
                        corners = flip_axis_to_depth_tensor(
                            box_query[b, q].unsqueeze(0).unsqueeze(0)
                        )[0, 0]
                        box_min, box_max = corners.min(0).values, corners.max(0).values
                        try:
                            prop_m = torch.as_tensor(
                                in_hull(
                                    xyz.detach().cpu().numpy(),
                                    corners.detach().cpu().numpy(),
                                ),
                                device=xyz.device, dtype=torch.bool,
                            )
                        except Exception:
                            prop_m = ((xyz >= box_min) & (xyz <= box_max)).all(dim=-1)
                    elif click_ok:
                        click_idx = (xyz - click_query[b, q]).pow(2).sum(-1).argmin()
                        prop_m = p2sp.eq(p2sp[click_idx]) & valid
                    else:
                        prop_m = torch.ones(n_pts, device=xyz.device, dtype=torch.bool)

                    region_box = box_query[b, q] if box_ok else None
                    if region_box is None and oid >= 0:
                        gt_ids = inputs.get('gt_object_ids')
                        gt_present = inputs.get('gt_box_present')
                        gt_corners = inputs.get('gt_box_corners')
                        if gt_ids is not None and gt_present is not None and gt_corners is not None:
                            slots = ((gt_ids[b].reshape(-1) == oid)
                                     & (gt_present[b].reshape(-1) > 0))
                            if bool(slots.any()):
                                region_box = gt_corners[b].reshape(-1, 8, 3)[slots][0]
                    in_box = torch.ones(n_pts, device=xyz.device, dtype=torch.bool)
                    # An explicit point mask is authoritative.  Use the box
                    # only when no exact point/instance selection is available.
                    if proposal_mask is None and tids is None and region_box is not None:
                        corners = flip_axis_to_depth_tensor(region_box[None, None])[0, 0]
                        box_min, box_max = corners.min(0).values, corners.max(0).values
                        in_box = ((xyz >= box_min) & (xyz <= box_max)).all(dim=-1)
                    selected = prop_m & in_box & valid
                    if bool(selected.any()):
                        weights = torch.bincount(
                            p2sp[selected], minlength=n,
                        ).to(dtype=raw_enc.dtype)
                        vp_feature = (
                            raw_enc[b, :n] * weights.unsqueeze(-1)
                        ).sum(dim=0) / weights.sum().clamp_min(1)
                        prompt_tok[b, out_q] = self._project_vp_tokens(vp_feature)
                        out_q += 1
                prompt_len[b] = out_q
        else:
            prompt_tok = None

        prefix_tokens_list = []
        prefix_mask_list = []
        for b in range(batch_size):
            n = int(num_sp[b].item())
            parts_t = []
            parts_m = []
            n_extra = 0
            P = int(prompt_len[b].item())
            if prompt_tok is not None and P > 0:
                parts_t.append(prompt_tok[b:b + 1, :P])
                parts_m.append(torch.ones(1, P, device=net_device, dtype=torch.float32))
                n_extra = P
            scene_tokens = enc_tokens[b:b + 1, :n]
            parts_t.append(scene_tokens)
            parts_m.append(torch.ones(1, n, device=net_device, dtype=torch.float32))
            text_start_idx[b] = n + n_extra
            parts_t.append(text_tokens[b:b + 1])
            parts_m.append(attention_mask[b:b + 1])
            prefix_tokens_list.append(torch.cat(parts_t, dim=1))
            prefix_mask_list.append(torch.cat(parts_m, dim=1))

        return prefix_tokens_list, prefix_mask_list, text_start_idx, num_sp

    def forward(self, detector_output: dict, inputs: dict, is_eval: bool = False, task_name: str = 'qa') -> dict:

        if is_eval is False:
            return self.forward_training(detector_output, inputs)

        self.transformer.config._attn_implementation = "sdpa"

        response_config = {
            'ov-det': 64,
            'dense-cap': 48,
            'qa': self.max_gen_len,
            'chat': 512,
        }
        max_gen_length = response_config[task_name]

        if task_name in {'ov-det', 'dense-cap'}:
            return self.predict_densecap(detector_output, inputs, task_name, max_gen_length=max_gen_length)
        elif task_name == 'qa':
            return self.predict_answer(detector_output, inputs, max_gen_length=max_gen_length)
        else:
            return self.predict_chat(detector_output, inputs, max_gen_length=max_gen_length)

    def forward_training(self, detector_output: Dict, inputs: Dict) -> Dict:
        input_ids = inputs['input_ids']
        input_mask = inputs['attention_mask']
        gradient_mask = inputs['gradient_mask']
        valid_text_len = int(input_mask.sum(dim=1).max().item())
        input_ids = input_ids[:, :valid_text_len]
        input_mask = input_mask[:, :valid_text_len]
        gradient_mask = gradient_mask[:, :valid_text_len]
        if bool((gradient_mask.sum(dim=1) <= 0).any()):
            raise ValueError(
                'A training sample has no supervised response tokens. '
                'Check prompt lengths and increase --max_des_len; refusing a zero-loss sample.'
            )

        box_query = inputs.get('box_query', None)
        box_qmask = inputs.get('box_mask', None)
        click_query = inputs.get('click_query', None)
        click_qmask = inputs.get('click_mask', None)

        prefix_tokens_list, prefix_mask_list, text_start_idx, num_sp = \
            self._get_instruction_response(
                detector_output=detector_output,
                inputs=inputs,
                box_query=box_query,
                box_qmask=box_qmask,
                click_query=click_query,
                click_qmask=click_qmask,
                input_ids=input_ids,
                attention_mask=input_mask,
            )

        caption_loss = input_ids.new_zeros((), dtype=torch.float32)
        attention_loss = input_ids.new_zeros((), dtype=torch.float32)
        curr_iter = int(inputs.get('_curr_iter', 0))
        iters_per_epoch = max(int(inputs.get('_iters_per_epoch', 1)), 1)
        attention_weight = min(
            max((curr_iter - iters_per_epoch) / iters_per_epoch, 0.0), 1.0
        ) * 0.1
        attention_samples = 0
        proposal_mask = inputs.get('proposal_mask')
        qa_answer_mask = inputs.get('qa_answer_mask')
        caption_token_mask = inputs.get('caption_token_mask')
        # Detached per-forward diagnostics: valid samples, uniform KL,
        # target support share, scene mass, and one KL sum per selected layer.
        attention_diag = caption_loss.new_zeros(4 + len(self.attn_layers))

        # Keep one attention implementation for the whole training forward.
        # Gradient checkpointing recomputes this graph during backward, so
        # changing the global implementation between mixed-task samples would
        # make the recomputed graph differ from the original one.
        self.transformer.config._attn_implementation = "p2sp_sdpa"
        for b in range(input_ids.shape[0]):
            text_len = int(input_mask[b].sum().item())
            prefix_len = int(text_start_idx[b].item()) + text_len
            sample_attention = (
                attention_weight > 0
                and proposal_mask is not None
                and bool(proposal_mask[b].any())
            )
            attention_kwargs = {}
            is_qa = int(inputs['target_obj_id'][b]) < 0 if 'target_obj_id' in inputs else False
            if sample_attention and is_qa:
                if qa_answer_mask is None:
                    raise RuntimeError('QA attention requires qa_answer_mask; copy the updated dataset and collator.')
                answer_positions = (
                    qa_answer_mask[b, :text_len].bool()
                    & gradient_mask[b, :text_len].bool()
                ).nonzero(as_tuple=True)[0]
                if answer_positions.numel() == 0:
                    raise RuntimeError('QA target exists but no answer token survives; check --max_des_len and qa_answer_mask.')
                if sample_attention:
                    # Position t-1 predicts answer token t in a causal LLM.
                    attention_kwargs['p2sp_query_indices'] = (
                        text_start_idx[b] + answer_positions - 1
                    )
            elif sample_attention:
                if caption_token_mask is None:
                    raise RuntimeError('DC attention requires caption_token_mask; copy the updated dense-caption datasets and collator.')
                caption_positions = (
                    caption_token_mask[b, :text_len].bool()
                    & gradient_mask[b, :text_len].bool()
                ).nonzero(as_tuple=True)[0]
                if caption_positions.numel() == 0:
                    raise RuntimeError('DC attention has no caption token; check truncation and dataset masks.')
                # Keep ONE supervised row per layer for DC. Select the query
                # predicting the last caption token, not trailing coordinates,
                # EOS, or the newline after EOS (which predicts no CE target).
                attention_kwargs['p2sp_query_indices'] = (
                    text_start_idx[b] + caption_positions[-1:] - 1
                )
            outputs = self.transformer(
                inputs_embeds=prefix_tokens_list[b][:, :prefix_len].to(self.dtype),
                attention_mask=prefix_mask_list[b][:, :prefix_len].to(torch.long),
                output_attentions=sample_attention,
                use_cache=False,
                logits_to_keep=text_len + 1,
                **attention_kwargs,
            )
            if outputs.logits.shape[1] != text_len + 1:
                raise RuntimeError("The LLM did not apply logits_to_keep; refusing misaligned caption logits.")
            cap_logits = outputs.logits[:, :text_len]  # tail starts at ts - 1
            loss_b = self.loss_caption(
                logits=cap_logits,
                target=input_ids[b:b + 1, :text_len],
                mask=gradient_mask[b:b + 1, :text_len].to(self.dtype),
            )
            caption_loss = caption_loss + loss_b

            if sample_attention and outputs.attentions is None:
                raise RuntimeError("The LLM did not return the requested attention rows.")
            if sample_attention:
                n = int(num_sp[b].item())
                scene_end = int(text_start_idx[b].item())
                scene_start = scene_end - n
                point_to_sp = detector_output.get('point_to_sp')
                if n > 0 and point_to_sp is not None and proposal_mask is not None:
                    n_pts = min(point_to_sp.shape[1], proposal_mask.shape[1])
                    p2sp = point_to_sp[b, :n_pts]
                    target_points = (
                        (p2sp >= 0) & (p2sp < n)
                        & proposal_mask[b, :n_pts].to(p2sp.device).bool()
                    )
                    if bool(target_points.any()):
                        target = torch.bincount(
                            p2sp[target_points],
                            weights=proposal_mask[b, :n_pts][target_points].float(),
                            minlength=n,
                        ).float()
                        target = target / target.sum().clamp_min(1e-6)
                        layer_loss = attention_loss.new_zeros(())
                        valid_layers = 0
                        sample_share = attention_loss.new_zeros(())
                        sample_mass = attention_loss.new_zeros(())
                        for layer_slot, layer_id in enumerate(self.attn_layers):
                            if layer_id >= len(outputs.attentions):
                                raise RuntimeError(f'Missing attention layer {layer_id}; check the Transformers attention interface.')
                            layer_attention = outputs.attentions[layer_id]
                            if layer_attention is None:
                                raise RuntimeError(f'Attention layer {layer_id} returned None; supervision is incomplete.')
                            predicted = layer_attention[
                                0, :, :, scene_start:scene_end
                            ].float().mean(dim=(0, 1))
                            # This is a distribution conditional on scene tokens.
                            # Flooring absolute attention at 1e-6 BEFORE
                            # normalizing turns weak scene attention into a
                            # uniform vector with zero gradients. Preserve its
                            # relative weights, then guard log(0) only.
                            tiny = torch.finfo(predicted.dtype).tiny
                            scene_mass = predicted.sum()
                            predicted = predicted / scene_mass.clamp_min(tiny)
                            kl = nnf.kl_div(
                                predicted.clamp_min(tiny).log(), target, reduction='sum',
                            )
                            layer_loss = layer_loss + kl
                            attention_diag[4 + layer_slot] += kl.detach()
                            sample_share += predicted.detach()[target > 0].sum()
                            sample_mass += scene_mass.detach()
                            valid_layers += 1
                        if valid_layers > 0:
                            attention_loss = attention_loss + layer_loss / valid_layers
                            attention_samples += 1
                            positive = target > 0
                            uniform_kl = (
                                target[positive] * (target[positive].log() + target.new_tensor(n).log())
                            ).sum()
                            attention_diag[0] += 1
                            attention_diag[1] += uniform_kl.detach()
                            attention_diag[2] += sample_share / valid_layers
                            attention_diag[3] += sample_mass / valid_layers
                        else:
                            raise RuntimeError('Attention supervision requested, but no selected layer returned attention.')
                    else:
                        raise RuntimeError('Target points do not map to any valid L3 token; check point_to_sp and instance alignment.')
                else:
                    raise RuntimeError('Attention supervision requires nonempty L3 tokens and point_to_sp.')

        caption_loss = caption_loss / input_ids.shape[0]
        if attention_samples > 0:
            attention_loss = attention_loss / attention_samples
        detector_output['cap_loss'] = caption_loss.detach()
        detector_output['attn_loss'] = attention_loss.detach()
        detector_output['attn_weight'] = attention_weight
        detector_output['attn_diagnostics'] = attention_diag
        detector_output['loss'] += caption_loss + attention_weight * attention_loss

        return detector_output

    @torch.inference_mode()
    def predict_densecap(self, detector_output: Dict, inputs: Dict, task_name: str, max_gen_length: int = 64) -> Dict:
        net_device = next(self.parameters()).device
        batch_size, nproposals, _, _ = detector_output['box_corners'].shape

        output_ids = torch.ones(batch_size, nproposals, max_gen_length).long().to(net_device)
        output_ids = output_ids * self.tokenizer.eos_token_id

        instruction_id = inputs['instruction']
        instruction_attn = inputs['instruction_mask'].float()

        sem_cls_logits = detector_output["sem_cls_logits"]
        objectness_mask = sem_cls_logits.argmax(-1) != (sem_cls_logits.shape[-1] - 1)

        inputs = {**inputs,
                  '_eval_enc_tokens': self._project_enc_tokens(
                      detector_output['enc_features'].permute(0, 2, 1)),
                  '_eval_text_tokens': self.transformer.get_input_embeddings()(instruction_id)}
        for proposal_id in objectness_mask.any(dim=0).nonzero(as_tuple=True)[0].tolist():
            box_query = detector_output['box_corners'][:, [proposal_id]]
            box_qmask = torch.ones(batch_size, 1, device=net_device)
            click_query = None
            if task_name == 'ov-det':
                click_query = detector_output['query_xyz'][:, [proposal_id]]

            eval_inputs = {**inputs}
            proposal_masks = detector_output.get('proposal_masks')
            if proposal_masks is None:
                proposal_masks = inputs.get('proposal_masks')
            if proposal_masks is not None:
                eval_inputs['proposal_mask'] = proposal_masks[:, proposal_id]
            gids = inputs.get('gt_object_ids')
            if proposal_masks is None and gids is not None:
                target_id = gids[:, proposal_id]
                eval_inputs['target_obj_id'] = target_id
                if inputs.get('instance_labels') is not None:
                    eval_inputs['proposal_mask'] = (
                        inputs['instance_labels'] == (target_id[:, None] + 1)
                    )

            instruct_prefix_list, instruct_attn_list, _, _ = self._get_instruction_response(
                detector_output=detector_output,
                inputs=eval_inputs,
                box_query=box_query,
                box_qmask=box_qmask,
                click_query=click_query,
                input_ids=instruction_id,
                attention_mask=instruction_attn,
            )
            for batch_id in range(batch_size):
                if not objectness_mask[batch_id, proposal_id]:
                    continue
                attn = instruct_attn_list[batch_id]
                n = int(attn.sum().item())
                gen_kw = dict(
                    inputs_embeds=instruct_prefix_list[batch_id][:, :n].to(self.dtype),
                    attention_mask=attn[:, :n].to(torch.long),
                    max_new_tokens=max_gen_length,
                    do_sample=False,
                    pad_token_id=(
                        self.tokenizer.pad_token_id
                        if self.tokenizer.pad_token_id is not None
                        else self.tokenizer.eos_token_id
                    ),
                    eos_token_id=self.caption_config['eos_token_id'],
                    use_cache=True,
                )
                if self.caption_config['num_beams']:
                    gen_kw['num_beams'] = self.caption_config['num_beams']
                    gen_kw['early_stopping'] = True
                cfg = getattr(self.transformer, 'config', None)
                cache_was = getattr(cfg, 'use_cache', None) if cfg is not None else None
                if cfg is not None:
                    cfg.use_cache = True
                try:
                    gen = self.transformer.generate(**gen_kw)[0]
                finally:
                    if cfg is not None and cache_was is not None:
                        cfg.use_cache = cache_was
                L = min(max_gen_length, int(gen.shape[0]))
                output_ids[batch_id, proposal_id, :L] = gen[:L]

        detector_output['output_ids'] = output_ids
        return detector_output

    def predict_answer(self, detector_output: Dict, inputs: Dict, max_gen_length: int = 8) -> Dict:
        net_device = next(self.parameters()).device
        output_ids = []

        instruction = inputs['instruction']
        instruction_mask = inputs['instruction_mask'].float()

        prefix_tokens_list, prefix_attn_list, _, _ = self._get_instruction_response(
            detector_output=detector_output,
            inputs=inputs,
            box_query=inputs.get('box_query'),
            box_qmask=inputs.get('box_mask'),
            click_query=inputs.get('click_query'),
            click_qmask=inputs.get('click_mask'),
            input_ids=instruction,
            attention_mask=instruction_mask,
        )
        for batch_id in range(instruction.shape[0]):
            attn = prefix_attn_list[batch_id]
            n = int(attn.sum().item())
            gen_kw = dict(
                inputs_embeds=prefix_tokens_list[batch_id][:, :n].to(self.dtype),
                attention_mask=attn[:, :n].to(torch.long),
                max_new_tokens=max_gen_length,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.caption_config['eos_token_id'],
                use_cache=True,
            )
            if self.caption_config['num_beams']:
                gen_kw['num_beams'] = self.caption_config['num_beams']
                gen_kw['early_stopping'] = True
            cfg = getattr(self.transformer, 'config', None)
            cache_was = getattr(cfg, 'use_cache', None) if cfg is not None else None
            if cfg is not None:
                cfg.use_cache = True
            try:
                output = self.transformer.generate(**gen_kw)[0]
            finally:
                if cfg is not None and cache_was is not None:
                    cfg.use_cache = cache_was
            placeholder = torch.full(
                (max_gen_length,), self.tokenizer.eos_token_id,
                device=net_device, dtype=torch.long,
            )
            output = output[:max_gen_length]
            placeholder[:output.shape[0]] = output
            output_ids.append(placeholder.unsqueeze(0))

        output_ids = torch.cat(output_ids, dim=0)
        detector_output['output_ids'] = output_ids

        return detector_output

    def predict_chat(self, detector_output: Dict, inputs: Dict, max_gen_length: int = 512) -> Dict:
        net_device = next(self.parameters()).device
        output_ids = []

        instruction = inputs['instruction']
        instruction_mask = inputs['instruction_mask'].float()

        prefix_tokens_list, prefix_attn_list, _, _ = self._get_instruction_response(
            detector_output=detector_output,
            inputs=inputs,
            input_ids=instruction,
            attention_mask=instruction_mask,
        )
        for batch_id in range(instruction.shape[0]):
            attn = prefix_attn_list[batch_id]
            n = int(attn.sum().item())
            gen_kw = dict(
                inputs_embeds=prefix_tokens_list[batch_id][:, :n].to(self.dtype),
                attention_mask=attn[:, :n].to(torch.long),
                max_new_tokens=max_gen_length,
                do_sample=False,
                no_repeat_ngram_size=4,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.caption_config['eos_token_id'],
                num_return_sequences=1,
                use_cache=True,
            )
            output = self.transformer.generate(**gen_kw)
            output = output.squeeze(0)
            placeholder = torch.ones(max_gen_length).to(net_device) * self.tokenizer.eos_token_id
            output = output[:min(max_gen_length, output.shape[0])]
            placeholder[:output.shape[0]] = output
            output_ids.append(placeholder.unsqueeze(0).long())

        output_ids = torch.cat(output_ids, dim=0)
        detector_output['output_ids'] = output_ids

        return detector_output
