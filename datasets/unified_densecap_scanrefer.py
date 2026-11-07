import json
import os
import random
from copy import deepcopy

import numpy as np
from transformers import AutoTokenizer

from datasets.scannet_base_dataset import BASE, ScanNetBaseDataset
from datasets.task_prompts import (
    TASK_PROPMT,
    BOX_FORMAT,
    build_instruction_text,
    build_instruction_response_text,
    configure_llm_tokenizer,
)
from eval_utils.evaluate_densecap import evaluate


class Dataset(ScanNetBaseDataset):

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
    ):
        super().__init__(
            args,
            dataset_config,
            split_set=split_set,
            num_points=num_points,
            use_color=use_color,
            use_normal=use_normal,
            use_multiview=use_multiview,
            use_height=use_height,
            # Signed XYZ carries left/right/front/back relations; random flips
            # and rotations would change those words without changing captions.
            augment=False,
            use_random_cuboid=False,
            random_cuboid_min_points=None,
        )
        self.task_name = 'scanrefer'
        self.grid_size_3d = args.grid_size_3d
        self.max_prompts = args.max_prompts
        self.split = split_set
        self.dataset_config = dataset_config
        self.max_des_len = args.max_des_len
        self.eval_func = evaluate

        ## initialize tokenizer and set tokenizer's `padding token` to `eos token`
        self.tokenizer = configure_llm_tokenizer(
            AutoTokenizer.from_pretrained(args.vocab)
        )

        ## load annotations
        assert split_set in ["train", "val"]

        self.scanrefer = json.load(
            open(os.path.join(BASE, 'data', 'ScanRefer', f'ScanRefer_filtered_{split_set}.json'), 'r')
        )

        with open(os.path.join(BASE, 'data', 'ScanRefer', f'ScanRefer_filtered_{split_set}.txt'), 'r') as f:
            self.scan_names = f.read().splitlines()

        self.annotations = self.scanrefer
        if self.split != 'train':
            self.annotations = [{'scene_id': scene_id} for scene_id in self.scan_names]
        self._tag_dataset(self.annotations, 'densecap')

        self.mask3d_matches = None
        if self.split != 'train' and self.mask3d_root:
            mapping_path = os.path.join(
                self.mask3d_root, "eval_info", "densecap_scanrefer",
                "scan2cap_mask3d_val.json",
            )
            if not os.path.isfile(mapping_path):
                raise FileNotFoundError(mapping_path)
            self.mask3d_matches = {}
            for item in json.load(open(mapping_path, "r")):
                scene_matches = self.mask3d_matches.setdefault(item["scene_id"], {})
                pred_id = int(item["pred_id"])
                if pred_id in scene_matches:
                    raise ValueError(
                        f"Duplicate Mask3D pred_id {pred_id} in {item['scene_id']}."
                    )
                scene_matches[pred_id] = int(item["obj_id"])

        ## super configuration
        self.tokenizer_config = dict(
            max_length=self.max_des_len,
            padding='max_length',
            truncation='longest_first',
            return_tensors='np'
        )

        print(
            f"kept {len(self.annotations)} annotations in {len(self.scan_names)} scans"
        )

    def _tag_dataset(self, corpus, task_name):
        for anno in corpus:
            anno['task_name'] = task_name
        return

    def _encode_box_coords(self, annotation_mask, ret_dict):
        box_normalized = np.hstack((
            ret_dict['gt_box_centers_normalized'],
            ret_dict['gt_box_sizes_normalized'],
        ))
        box_normalized = box_normalized[annotation_mask == 1]
        box_normalized = (box_normalized * self.grid_size_3d).astype(np.int64)
        return ' '.join(BOX_FORMAT.format(*box) for box in box_normalized)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):

        scan_name = self.annotations[idx]['scene_id']
        task_name = self.annotations[idx]['task_name']
        ret_dict = self._get_scan_data(scan_name)
        if self.mask3d_matches is not None:
            matches = self.mask3d_matches.get(scan_name, {})
            ret_dict.update(self._get_mask3d_proposals(
                scan_name, ret_dict["point_clouds"][:, :3], matches.keys()
            ))
            proposal_match_object_ids = np.full(
                self.dataset_config.max_num_obj, -1, dtype=np.int64
            )
            for pred_id, object_id in matches.items():
                proposal_match_object_ids[pred_id] = object_id
            ret_dict["proposal_match_object_ids"] = proposal_match_object_ids

        if self.split == 'train':
            prompt = deepcopy(random.choice(TASK_PROPMT[task_name]))
        else:
            prompt = deepcopy(TASK_PROPMT[task_name][0])

        instruction_text = build_instruction_text(self.tokenizer, prompt['instruction'])
        prompt_inputs = self.tokenizer([instruction_text], **self.tokenizer_config)

        if self.split == 'train':

            target_obj_id = int(self.annotations[idx]['object_id'])
            caption = ' '.join(self.annotations[idx]['token'])

            ## reference object
            match_mask = (ret_dict["gt_object_ids"] == target_obj_id).astype(np.float32)
            match_mask = match_mask * ret_dict["gt_box_present"]
            if not bool(match_mask.any()):
                raise ValueError(
                    f"No ScanNet GT box matches ScanRefer object "
                    f"{target_obj_id} in {scan_name}."
                )

            boxes = self._encode_box_coords(match_mask, ret_dict)
            response = prompt['answer'].format(
                caption=caption, locations=boxes
            )

            llm_text = build_instruction_response_text(self.tokenizer, prompt['instruction'], response)
            llm_inputs = self.tokenizer(
                [llm_text], return_offsets_mapping=True, **self.tokenizer_config,
            )

            prompt_len = int(prompt_inputs['attention_mask'][0].sum())
            if not np.array_equal(
                    prompt_inputs['input_ids'][0, :prompt_len],
                    llm_inputs['input_ids'][0, :prompt_len]):
                raise RuntimeError(
                    "The instruction tokens are not an exact prefix of the "
                    "supervised sequence; the response loss mask would be misaligned."
                )
            box_query = np.zeros((self.max_prompts, 8, 3))
            box_mask = np.zeros((self.max_prompts,))
            click_query = np.zeros((self.max_prompts, 3))
            click_mask = np.zeros((self.max_prompts,))

            if random.random() > 0.5:
                # use box to identify an object
                ref_gt_box_corner = \
                    ret_dict["gt_box_corners"][match_mask == 1].reshape(8, 3).astype(np.float32)
                box_query[0] = ref_gt_box_corner
                box_mask[0] = 1
            else:
                # use click to identify an object
                point_clouds = ret_dict["point_clouds"][:, :3]  # x, y, z
                object_points = point_clouds[
                    ret_dict["instance_labels"] == (target_obj_id + 1)
                ]
                if object_points.shape[0] > 0:
                    click_query[0] = random.choice(object_points)
                else:
                    click_query[0] = ret_dict["gt_box_centers"][match_mask == 1].reshape(3, ).astype(np.float32)
                click_mask[0] = 1

            ret_dict['box_query'] = box_query.astype(np.float32)
            ret_dict['box_mask'] = box_mask.astype(np.float32)
            ret_dict['click_query'] = click_query.astype(np.float32)
            ret_dict['click_mask'] = click_mask.astype(np.float32)
            ret_dict['target_obj_id'] = np.array(target_obj_id).astype(np.int64)
            # Source-agnostic selected region: GT now, Mask3D proposal later.
            ret_dict['proposal_mask'] = (
                ret_dict['instance_labels'] == (target_obj_id + 1)
            ).astype(np.float32)

            ret_dict['input_ids'] = llm_inputs['input_ids'][0].astype(np.int64)
            ret_dict['attention_mask'] = llm_inputs['attention_mask'][0].astype(np.float32)
            ret_dict['gradient_mask'] = \
                (llm_inputs['attention_mask'][0] - prompt_inputs['attention_mask'][0]).astype(np.float32)
            # Identify caption content, not the coordinates or ChatML suffix.
            # The final captured query must PREDICT a caption token, rather
            # than read the newline after <|im_end|> under teacher forcing.
            response_start = llm_text.find(response.strip(), len(instruction_text))
            if response_start < 0:
                raise RuntimeError('Cannot locate the dense-caption response in its chat template.')
            caption_prefix = prompt['answer'].split('{caption}', 1)[0].format(locations=boxes)
            caption_start = response_start + len(caption_prefix)
            caption_end = caption_start + len(caption)
            offsets = llm_inputs['offset_mapping'][0]
            ret_dict['caption_token_mask'] = (
                (offsets[:, 1] > caption_start) & (offsets[:, 0] < caption_end)
                & (ret_dict['gradient_mask'] > 0)
                & ~np.isin(ret_dict['input_ids'], self.tokenizer.all_special_ids)
            )
            if not bool(ret_dict['caption_token_mask'].any()):
                raise ValueError(f'{scan_name}: no caption tokens survive; check the caption and --max_des_len.')

        ret_dict['scan_idx'] = np.array(idx).astype(np.int64)
        ret_dict['instruction'] = prompt_inputs['input_ids'][0].astype(np.int64)
        ret_dict['instruction_mask'] = prompt_inputs['attention_mask'][0].astype(np.float32)

        return ret_dict
