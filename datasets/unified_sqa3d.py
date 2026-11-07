import json
import os
import random
from copy import deepcopy

import numpy as np
from transformers import AutoTokenizer

from datasets.scannet_base_dataset import BASE, ScanNetBaseDataset
from datasets.task_prompts import (
    TASK_PROPMT,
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
            # Situation descriptions contain viewpoint-relative directions.
            augment=False,
            use_random_cuboid=False,
            random_cuboid_min_points=None,
        )

        self.task_name = 'sqa3d'
        self.grid_size_3d = args.grid_size_3d
        self.max_prompts = args.max_prompts
        self.split = split_set
        self.dataset_config = dataset_config
        self.max_des_len = args.max_des_len
        self.eval_func = evaluate

        self.tokenizer = configure_llm_tokenizer(
            AutoTokenizer.from_pretrained(args.vocab)
        )

        assert split_set in ["train", "val"]
        annotation_dir = os.path.join(BASE, 'data', 'Sqa3D', 'balanced')
        if not os.path.isdir(annotation_dir):
            annotation_dir = os.path.join(BASE, 'data', 'Sqa3D')
        question_file = os.path.join(
            annotation_dir,
            f'v1_balanced_questions_{split_set}_scannetv2.json'
        )
        annotation_file = os.path.join(
            annotation_dir,
            f'v1_balanced_sqa_annotations_{split_set}_scannetv2.json'
        )
        questions = json.load(open(question_file, 'r'))['questions']
        annotations = json.load(open(annotation_file, 'r'))['annotations']
        question_by_id = {str(item['question_id']): item for item in questions}
        available_scans = set(self.scan_names)
        self.annotations = []
        for annotation in annotations:
            question = question_by_id[str(annotation['question_id'])]
            if annotation['scene_id'] not in available_scans:
                continue
            question_text = question['question'].strip()
            question_type = {
                'what': 0, 'is': 1, 'how': 2, 'can': 3, 'which': 4,
            }.get(question_text.split(maxsplit=1)[0].lower(), 5)
            self.annotations.append({
                'scene_id': annotation['scene_id'],
                'question_id': str(annotation['question_id']),
                'question': (
                    f"Situation: {question['situation']} "
                    f"Question: {question_text}"
                ),
                'question_type': question_type,
                'answers': [item['answer'] for item in annotation['answers']],
                'task_name': 'sqa3d',
            })

        self.tokenizer_config = dict(
            max_length=self.max_des_len,
            padding='max_length',
            truncation='longest_first',
            return_tensors='np'
        )
        print(f"kept {len(self.annotations)} annotations in {len(self.scan_names)} scans")

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        annotation = self.annotations[idx]
        ret_dict = self._get_scan_data(annotation['scene_id'])

        question = annotation['question'].lower()
        if self.split == 'train':
            answer = random.choice(annotation['answers'])
            prompt = deepcopy(random.choice(TASK_PROPMT['sqa3d']))
        else:
            answer = annotation['answers'][0]
            prompt = deepcopy(TASK_PROPMT['sqa3d'][0])
        prompt['instruction'] = prompt['instruction'].format(question=question)

        instruction_text = build_instruction_text(self.tokenizer, prompt['instruction'])
        prompt_inputs = self.tokenizer([instruction_text], **self.tokenizer_config)
        response = prompt['answer'].format(answer=answer)
        llm_text = build_instruction_response_text(
            self.tokenizer, prompt['instruction'], response
        )
        llm_inputs = self.tokenizer([llm_text], **self.tokenizer_config)

        prompt_len = int(prompt_inputs['attention_mask'][0].sum())
        if not np.array_equal(
                prompt_inputs['input_ids'][0, :prompt_len],
                llm_inputs['input_ids'][0, :prompt_len]):
            raise RuntimeError(
                "The SQA3D instruction tokens are not an exact prefix of "
                "the supervised sequence; the response loss mask would be "
                "misaligned."
            )

        ret_dict['box_query'] = np.zeros(
            (self.max_prompts, 8, 3), dtype=np.float32
        )
        ret_dict['box_mask'] = np.zeros((self.max_prompts,), dtype=np.float32)
        ret_dict['click_query'] = np.zeros(
            (self.max_prompts, 3), dtype=np.float32
        )
        ret_dict['click_mask'] = np.zeros((self.max_prompts,), dtype=np.float32)
        ret_dict['target_obj_id'] = np.array(-1).astype(np.int64)
        ret_dict['proposal_mask'] = np.zeros_like(
            ret_dict['instance_labels'], dtype=np.float32
        )

        ret_dict['input_ids'] = llm_inputs['input_ids'][0].astype(np.int64)
        ret_dict['attention_mask'] = llm_inputs['attention_mask'][0].astype(np.float32)
        ret_dict['gradient_mask'] = (
            llm_inputs['attention_mask'][0] - prompt_inputs['attention_mask'][0]
        ).astype(np.float32)
        ret_dict['scan_idx'] = np.array(idx).astype(np.int64)
        ret_dict['instruction'] = prompt_inputs['input_ids'][0].astype(np.int64)
        ret_dict['instruction_mask'] = prompt_inputs['attention_mask'][0].astype(np.float32)

        return ret_dict
