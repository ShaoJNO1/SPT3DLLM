"""Oracle analysis: build one VP for each GT related ScanQA object."""

import numpy as np

from datasets.unified_scanqa import Dataset as ScanQADataset


class Dataset(ScanQADataset):

    def __getitem__(self, idx):
        ret_dict = super().__getitem__(idx)
        object_ids = np.asarray(self.annotations[idx]["object_ids"], dtype=np.int64)
        if object_ids.size > self.max_prompts:
            raise ValueError(
                f"ScanQA sample has {object_ids.size} related objects, exceeding "
                f"max_prompts={self.max_prompts}."
            )

        target_obj_ids = np.full(self.max_prompts, -1, dtype=np.int64)
        for prompt_id, object_id in enumerate(object_ids):
            if not bool((ret_dict["instance_labels"] == object_id + 1).any()):
                raise ValueError(
                    f"No related ScanQA points for "
                    f"{self.annotations[idx]['scene_id']} object ID {object_id}."
                )
            slots = (
                (ret_dict["gt_object_ids"] == object_id)
                & (ret_dict["gt_box_present"] > 0)
            )
            if not bool(slots.any()):
                raise ValueError(
                    f"No related ScanQA box for "
                    f"{self.annotations[idx]['scene_id']} object ID {object_id}."
                )
            slot = int(np.flatnonzero(slots)[0])
            ret_dict["box_query"][prompt_id] = ret_dict["gt_box_corners"][slot]
            ret_dict["box_mask"][prompt_id] = 1.0
            target_obj_ids[prompt_id] = object_id

        ret_dict["target_obj_ids"] = target_obj_ids
        # Do not enable the attention-alignment loss in this VP-only oracle.
        ret_dict.pop("proposal_mask", None)
        return ret_dict
