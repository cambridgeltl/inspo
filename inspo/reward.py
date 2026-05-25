"""
INSPO reward manager.

Extends Search-R1's reward computation to optionally collect
(response, ground_truth, score) triples for PROTEGI error analysis.
"""

import torch
import numpy as np
from verl import DataProto
from verl.utils.reward_score import qa_em


def _select_rm_score_fn(data_source):
    if data_source in [
        "nq", "triviaqa", "popqa", "hotpotqa",
        "2wikimultihopqa", "musique", "bamboogle",
    ]:
        return qa_em.compute_score_em
    else:
        raise NotImplementedError


class RewardManager:
    """Reward manager with optional response collection for INSPO.

    Args:
        tokenizer: HuggingFace tokenizer.
        config: Hydra config object.
        num_examine: Number of decoded responses to print per data source.
        format_score: Score for incorrect/malformatted answers.
        collect_response: If True, return (reward_tensor, response_golden_score) tuple.
    """

    def __init__(self, tokenizer, config, num_examine, format_score=0.0, collect_response=False):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.format_score = format_score
        self.collect_response = collect_response
        self.config = config

    def __call__(self, data: DataProto):
        if "rm_scores" in data.batch.keys():
            return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        already_print_data_sources = {}
        response_golden_score = []

        for i in range(len(data)):
            data_item = data[i]

            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch["data_source"]
            compute_score_fn = _select_rm_score_fn(data_source)

            score = compute_score_fn(
                solution_str=sequences_str,
                ground_truth=ground_truth,
                format_score=self.format_score,
                debug_mode=self.config.debug_mode,
            )

            reward_tensor[i, valid_response_length - 1] = score

            response_golden_score.append({
                "reponse": sequences_str,
                "golden": ground_truth["target"],
                "score": score,
            })

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        if self.collect_response:
            return reward_tensor, response_golden_score
        else:
            return reward_tensor
