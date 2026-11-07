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
from eval_utils.evaluate_qa import evaluate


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
            # Spatial QA contains directional language; keep ScanNet coordinates fixed.
            augment=False,
            use_random_cuboid=False,
            random_cuboid_min_points=None,
        )

        self.task_name = 'scanqa'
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

        annotation_file = os.path.join(BASE, 'data', 'ScanQA', f'ScanQA_v1.0_{split_set}.json')
        self.annotations = json.load(open(annotation_file, 'r'))
        self._tag_dataset(self.annotations, 'qa')

        ## super configuration
        self.tokenizer_config = dict(
            max_length=self.max_des_len,
            padding='max_length',
            truncation='longest_first',
            return_tensors='np'
        )
        print(f"kept {len(self.annotations)} annotations in {len(self.scan_names)} scans...")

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

        # load question and answer
        question = self.annotations[idx]['question'].lower()
        if self.split == 'train':
            answer = random.choice(self.annotations[idx]['answers'])
        else:
            answer = self.annotations[idx]['answers'][0]
        answer = answer.strip()

        # Related-object IDs supervise localization text and attention only
        # during training. They never create a VP or select scene input tokens.
        boxes = ''
        point_weights = np.zeros_like(ret_dict['instance_labels'], dtype=np.float32)
        if self.split == 'train':
            target_obj_ids = np.unique(np.asarray(self.annotations[idx]['object_ids']))
            match_mask = (
                ret_dict["gt_object_ids"][:, None] == target_obj_ids[None, :]
            )
            match_mask = (match_mask.sum(-1) > 0).astype(np.float32)
            match_mask = match_mask * ret_dict["gt_box_present"]
            if not bool(match_mask.any()):
                raise ValueError(
                    f"No ScanNet GT box matches the ScanQA object IDs "
                    f"{target_obj_ids.tolist()} in {scan_name}."
                )
            boxes = self._encode_box_coords(match_mask, ret_dict)
            # Give each visible related object equal total mass, irrespective
            # of its size; aggregation through point_to_sp later produces p.
            for object_id in target_obj_ids:
                object_points = ret_dict['instance_labels'] == object_id + 1
                count = int(object_points.sum())
                if count > 0:
                    point_weights[object_points] = 1.0 / count
            if point_weights.sum() > 0:
                point_weights /= point_weights.sum()

        # build prompts
        if self.split == 'train':
            prompt = deepcopy(random.choice(TASK_PROPMT[task_name]))
        else:
            prompt = deepcopy(TASK_PROPMT[task_name][0])
        prompt['instruction'] = prompt['instruction'].format(question=question)

        instruction_text = build_instruction_text(self.tokenizer, prompt['instruction'])
        prompt_inputs = self.tokenizer([instruction_text], **self.tokenizer_config)
        ## ==== ground truth response
        response = prompt['answer'].format(answer=answer, locations=boxes)

        llm_text = build_instruction_response_text(self.tokenizer, prompt['instruction'], response)
        llm_inputs = self.tokenizer(
            [llm_text], return_offsets_mapping=(self.split == 'train'),
            **self.tokenizer_config,
        )

        prompt_len = int(prompt_inputs['attention_mask'][0].sum())
        if not np.array_equal(
                prompt_inputs['input_ids'][0, :prompt_len],
                llm_inputs['input_ids'][0, :prompt_len]):
            raise RuntimeError(
                "The ScanQA instruction tokens are not an exact prefix of "
                "the supervised sequence; the response loss mask would be "
                "misaligned."
            )

        box_query = np.zeros((self.max_prompts, 8, 3))
        box_mask = np.zeros((self.max_prompts,))
        click_query = np.zeros((self.max_prompts, 3))
        click_mask = np.zeros((self.max_prompts,))

        ret_dict['box_query'] = box_query.astype(np.float32)
        ret_dict['box_mask'] = box_mask.astype(np.float32)
        ret_dict['click_query'] = click_query.astype(np.float32)
        ret_dict['click_mask'] = click_mask.astype(np.float32)
        # Reuse the existing point-mask field as training-only target weights.
        # All visual prompt masks remain zero; validation weights remain zero.
        ret_dict['target_obj_id'] = np.array(-1).astype(np.int64)
        ret_dict['proposal_mask'] = point_weights

        ## below are used for training only
        ret_dict['input_ids'] = llm_inputs['input_ids'][0].astype(np.int64)
        ret_dict['attention_mask'] = llm_inputs['attention_mask'][0].astype(np.float32)
        ret_dict['gradient_mask'] = (llm_inputs['attention_mask'][0] -
                                     prompt_inputs['attention_mask'][0]).astype(np.float32)
        ret_dict['qa_answer_mask'] = np.zeros(self.max_des_len, dtype=np.bool_)
        if self.split == 'train' and answer:
            # Locate the answer inside the assistant response, not an identical
            # word in the question, coordinates, or template. Offsets survive
            # subword tokenization and truncation without retokenizing pieces.
            response_start = llm_text.find(response.strip(), len(instruction_text))
            if response_start < 0:
                raise RuntimeError("Cannot locate the ScanQA response in its chat template.")
            answer_prefix = prompt['answer'].split('{answer}', 1)[0].format(locations=boxes)
            answer_start = response_start + len(answer_prefix)
            answer_end = answer_start + len(answer)
            offsets = llm_inputs['offset_mapping'][0]
            ret_dict['qa_answer_mask'] = (
                (offsets[:, 1] > answer_start) & (offsets[:, 0] < answer_end)
                & (ret_dict['gradient_mask'] > 0)
                & ~np.isin(ret_dict['input_ids'], self.tokenizer.all_special_ids)
            )
            answer_offsets = offsets[ret_dict['qa_answer_mask']]
            if (len(answer_offsets) == 0 or answer_offsets[:, 1].max() < answer_end):
                raise ValueError(
                    f'{scan_name}: ScanQA answer was truncated by --max_des_len={self.max_des_len}. '
                    'Coordinate-first responses can be much longer than the question; '
                    'use the updated 1024-token ScanQA/generalist launchers.'
                )

        ## below are used for both training and evaluation
        ret_dict['scan_idx'] = np.array(idx).astype(np.int64)
        ret_dict['instruction'] = prompt_inputs['input_ids'][0].astype(np.int64)
        ret_dict['instruction_mask'] = prompt_inputs['attention_mask'][0].astype(np.float32)

        return ret_dict
