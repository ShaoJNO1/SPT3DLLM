import json
import os
import random

import numpy as np
from transformers import AutoTokenizer

from datasets.scannet_base_dataset import BASE, ScanNetBaseDataset
from datasets.task_prompts import (
    build_instruction_text,
    build_instruction_response_text,
    configure_llm_tokenizer,
)
from eval_utils.evaluate_dialogue import evaluate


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
            augment=False,
            use_random_cuboid=False,
            random_cuboid_min_points=None,
        )

        self.task_name = '3dllm-embodied-planning'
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

        annotation_file = os.path.join(BASE, 'data', '3D_LLM', f'3d_llm_embodied_planning_filtered_{split_set}.json')
        self.annotations = json.load(open(annotation_file, 'r'))
        self.scan_names = sorted(set(anno['scene_id'] for anno in self.annotations))
        if self.split != 'train':
            merged = {}
            for anno in self.annotations:
                key = (anno['scene_id'], anno['question'])
                if key not in merged:
                    merged[key] = {
                        'scene_id': anno['scene_id'],
                        'question': anno['question'],
                        'answers': [],
                    }
                for answer in anno['answers']:
                    if answer not in merged[key]['answers']:
                        merged[key]['answers'].append(answer)
            self.annotations = list(merged.values())
        self._tag_dataset(self.annotations, 'chat')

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

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        scan_name = self.annotations[idx]['scene_id']

        # load question and answer
        question = self.annotations[idx]['question'].lower()
        if self.split == 'train':
            answer = random.choice(self.annotations[idx]['answers'])
        else:
            answer = self.annotations[idx]['answers'][0]

        ret_dict = self._get_scan_data(scan_name)
        prompt = {
            'instruction': question,
            'answer': answer
        }

        instruction_text = build_instruction_text(self.tokenizer, prompt['instruction'])
        prompt_inputs = self.tokenizer([instruction_text], **self.tokenizer_config)
        ## ==== ground truth response
        response = answer

        llm_text = build_instruction_response_text(self.tokenizer, prompt['instruction'], response)
        llm_inputs = self.tokenizer([llm_text], **self.tokenizer_config)

        box_query = np.zeros((self.max_prompts, 8, 3))
        box_mask = np.zeros((self.max_prompts,))
        click_query = np.zeros((self.max_prompts, 3))
        click_mask = np.zeros((self.max_prompts,))

        ret_dict['box_query'] = box_query.astype(np.float32)
        ret_dict['box_mask'] = box_mask.astype(np.float32)
        ret_dict['click_query'] = click_query.astype(np.float32)
        ret_dict['click_mask'] = click_mask.astype(np.float32)
        ret_dict['target_obj_id'] = np.array(-1).astype(np.int64)
        ret_dict['proposal_mask'] = np.zeros_like(
            ret_dict['instance_labels'], dtype=np.float32
        )

        ## the below are for LLaMA training
        ret_dict['input_ids'] = llm_inputs['input_ids'][0].astype(np.int64)
        ret_dict['attention_mask'] = llm_inputs['attention_mask'][0].astype(np.float32)
        ret_dict['gradient_mask'] = \
            (llm_inputs['attention_mask'][0] - prompt_inputs['attention_mask'][0]).astype(np.float32)

        ## the fields below are used for evaluation
        ret_dict['scan_idx'] = np.array(idx).astype(np.int64)
        ret_dict['instruction'] = prompt_inputs['input_ids'][0].astype(np.int64)
        ret_dict['instruction_mask'] = prompt_inputs['attention_mask'][0].astype(np.float32)

        return ret_dict
