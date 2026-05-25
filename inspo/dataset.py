"""
INSPO dataset classes.

Extends Search-R1's RLHFDataset with:
  - Dynamic instruction injection into prompts
  - InspoValDataset for instruction evaluation (questions without instructions)
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import List, Union
from omegaconf import ListConfig
from transformers import PreTrainedTokenizer

from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F


class RLHFDataset(Dataset):
    """Training dataset with dynamic instruction injection.

    Unlike Search-R1's original RLHFDataset which uses the pre-formatted prompt column,
    this version injects the instruction at runtime, allowing instructions to change
    during training as INSPO evolves them.
    """

    def __init__(
        self,
        parquet_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        prompt_key="prompt",
        instruction="",
        max_prompt_length=1024,
        filter_prompts=True,
        cache_dir="~/.cache/verl/rlhf",
        chat_template_func=None,
        return_raw_chat=False,
        truncation="error",
    ):
        if not isinstance(parquet_files, (List, ListConfig)):
            parquet_files = [parquet_files]

        self.parquet_files = parquet_files
        self.cache_dir = os.path.expanduser(cache_dir)
        self.tokenizer = tokenizer
        self.prompt_key = prompt_key
        self.max_prompt_length = max_prompt_length
        self.filter_prompts = filter_prompts
        self.return_raw_chat = return_raw_chat
        self.chat_template_func = chat_template_func
        self.truncation = truncation
        self.instruction = instruction

        self._download()
        self._read_files_and_tokenize()

    def _download(self):
        from verl.utils.fs import copy_local_path_from_hdfs

        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_local_path_from_hdfs(
                src=parquet_file, cache_dir=self.cache_dir
            )

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)
        print(f"original dataset len: {len(self.dataframe)}")
        print(f"filter dataset len: {len(self.dataframe)}")

    def __len__(self):
        return len(self.dataframe)

    def format_question(self, question):
        custom_prompt = f"""{self.instruction}\nQuestion: {question}\n"""
        return np.array([{"content": custom_prompt, "role": "user"}], dtype=object)

    def __getitem__(self, item):
        row_dict = self.dataframe.iloc[item].to_dict()
        chat = self.format_question(row_dict.pop("question"))

        if self.tokenizer.chat_template:
            prompt_with_chat_template = self.tokenizer.apply_chat_template(
                chat, add_generation_prompt=True, tokenize=False
            )
        else:
            prompt_with_chat_template = chat[0]["content"]

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_with_chat_template,
            tokenizer=self.tokenizer,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )
        position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        if self.return_raw_chat:
            row_dict["raw_prompt"] = chat.tolist()

        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index
        return row_dict


class InspoValDataset(Dataset):
    """Dataset for INSPO instruction evaluation on D_B.

    Similar to RLHFDataset but does NOT prepend instructions. Instead, prompts
    are bare questions so the instruction can be injected dynamically at
    validation time by the trainer.
    """

    def __init__(
        self,
        parquet_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        prompt_key="prompt",
        instruction="",
        max_prompt_length=1024,
        filter_prompts=True,
        cache_dir="~/.cache/verl/rlhf",
        chat_template_func=None,
        return_raw_chat=False,
        truncation="error",
    ):
        if not isinstance(parquet_files, (List, ListConfig)):
            parquet_files = [parquet_files]

        self.parquet_files = parquet_files
        self.cache_dir = os.path.expanduser(cache_dir)
        self.tokenizer = tokenizer
        self.prompt_key = prompt_key
        self.max_prompt_length = max_prompt_length
        self.filter_prompts = filter_prompts
        self.return_raw_chat = return_raw_chat
        self.chat_template_func = chat_template_func
        self.truncation = truncation
        self.instruction = instruction

        self._download()
        self._read_files_and_tokenize()

    def _download(self):
        from verl.utils.fs import copy_local_path_from_hdfs

        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_local_path_from_hdfs(
                src=parquet_file, cache_dir=self.cache_dir
            )

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)
        print(f"original dataset len: {len(self.dataframe)}")
        print(f"filter dataset len: {len(self.dataframe)}")

    def __len__(self):
        return len(self.dataframe)

    def format_question(self, question):
        """Format without instruction — instruction injected later by trainer."""
        custom_prompt = f"\nQuestion: {question}\n"
        return np.array([{"content": custom_prompt, "role": "user"}], dtype=object)

    def __getitem__(self, item):
        row_dict = self.dataframe.iloc[item].to_dict()
        chat = self.format_question(row_dict.pop("question"))
        row_dict["prompt"] = chat

        if self.return_raw_chat:
            row_dict["raw_prompt"] = chat.tolist()

        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index
        return row_dict


def collate_fn(batch):
    """Collate function that handles both tensor and non-tensor fields."""
    tensors = {}
    non_tensors = {}

    keys = batch[0].keys()
    for key in keys:
        if isinstance(batch[0][key], torch.Tensor):
            tensors[key] = torch.stack([item[key] for item in batch])
        else:
            non_tensors[key] = np.array([item[key] for item in batch], dtype=object)

    return {**tensors, **non_tensors}
