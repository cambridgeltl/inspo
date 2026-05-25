"""
INSPO Trainer — extends Search-R1's RayPPOTrainer with instruction-policy co-evolution.

Implements the algorithm from "Agentic Policy Optimization via
Instruction-Policy Co-Evolution" (arXiv:2512.01945).

Imports base RL infrastructure (workers, data protocol, advantage computation, etc.)
from Search-R1's verl package and adds:
  - Dynamic instruction population P with softmax selection
  - Periodic pruning of underperforming instructions
  - Instruction evolution via optimizer O (paraphrase / history / reflection)
  - INSPO evaluation loop for candidate scoring on D_B
"""

import os
import uuid
import json
import random
from pprint import pprint
from typing import Type, Dict
from contextlib import contextmanager

import torch
import numpy as np
import wandb
from codetiming import Timer
from omegaconf import OmegaConf, open_dict

# -- Search-R1 base imports ---------------------------------------------------
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F

# Import helper functions from Search-R1's ray_trainer
from verl.trainer.ppo.ray_trainer import (
    Role,
    ResourcePoolManager,
    apply_kl_penalty,
    compute_advantage,
    reduce_metrics,
    compute_data_metrics,
    compute_timing_metrics,
    _timer,
)

from search_r1.llm_agent.generation import LLMGenerationManager, GenerationConfig

# -- INSPO imports -------------------------------------------------------------
from inspo.apo import InstructionOptimizer, OPTIMIZER_ALIASES
from inspo.dataset import InspoValDataset, RLHFDataset, collate_fn
from inspo.prompts import INSTRUCTION_SET, VERIFIER_TAGS

WorkerType = Type[Worker]


class RayINSPOTrainer:
    """
    INSPO trainer -- extends Search-R1's RayPPOTrainer with instruction-policy co-evolution.

    Implements the training loop from "Agentic Policy Optimization via
    Instruction-Policy Co-Evolution" (arXiv:2512.01945).

    Runs on the driver process. Workers (actor, critic, rollout, ref) are managed via Ray.
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict,
        resource_pool_manager,
        ray_worker_group_cls=RayWorkerGroup,
        reward_fn=None,
        val_reward_fn=None,
        inspo_reward_fn=None,
        instruction="",
    ):
        self.instruction = instruction
        self.tokenizer = tokenizer
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.inspo_reward_fn = inspo_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls

        # KL control
        if self.use_reference_policy:
            if config.algorithm.kl_ctrl.type == "fixed":
                self.kl_ctrl = core_algos.FixedKLController(kl_coef=config.algorithm.kl_ctrl.kl_coef)
            elif config.algorithm.kl_ctrl.type == "adaptive":
                self.kl_ctrl = core_algos.AdaptiveKLController(
                    init_kl_coef=config.algorithm.kl_ctrl.kl_coef,
                    target_kl=config.algorithm.kl_ctrl.target_kl,
                    horizon=config.algorithm.kl_ctrl.horizon,
                )
            else:
                raise NotImplementedError
        else:
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.0)

        self._create_dataloader()
        self._init_logger()

        # INSPO: instruction optimizer O
        self.n_candidates = config.inspo.n_candidates
        self.optimizer = InstructionOptimizer()

    def _init_logger(self):
        from verl.utils.tracking import Tracking

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

    def _format_and_tokenize(self, prompt):
        if self.tokenizer.chat_template:
            prompt_with_chat_template = self.tokenizer.apply_chat_template(
                prompt, add_generation_prompt=True, tokenize=False
            )
        else:
            prompt_with_chat_template = prompt[0]["content"]
        _input_ids, _attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_with_chat_template,
            tokenizer=self.tokenizer,
            max_length=self.config.data.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation="error",
        )
        _position_ids = compute_position_id_with_mask(_attention_mask)
        return _input_ids[0], _attention_mask[0], _position_ids[0]

    def _create_dataloader(self):
        from torch.utils.data import DataLoader

        self.train_dataset = InspoValDataset(
            parquet_files=self.config.data.train_files,
            tokenizer=self.tokenizer,
            prompt_key=self.config.data.prompt_key,
            max_prompt_length=self.config.data.max_prompt_length,
            filter_prompts=True,
            return_raw_chat=self.config.data.get("return_raw_chat", False),
            truncation="error",
            instruction=self.instruction,
        )
        self.inspo_val_dataset = InspoValDataset(
            parquet_files=self.config.data.train_files,
            tokenizer=self.tokenizer,
            prompt_key=self.config.data.prompt_key,
            max_prompt_length=self.config.data.max_prompt_length,
            filter_prompts=True,
            return_raw_chat=self.config.data.get("return_raw_chat", False),
            truncation="error",
            instruction=self.instruction,
        )
        if self.config.data.train_data_num is not None:
            if self.config.data.train_data_num > len(self.train_dataset.dataframe):
                print(f"[WARNING] training dataset size is smaller than desired size. Using {len(self.train_dataset.dataframe)}")
            else:
                self.train_dataset.dataframe = self.train_dataset.dataframe.sample(
                    self.config.data.train_data_num, random_state=42
                )
        print(f"filtered training dataset size: {len(self.train_dataset.dataframe)}")

        self.inspo_val_dataset.dataframe = self.inspo_val_dataset.dataframe.sample(
            self.config.data.inspo_val_batch_size, random_state=42
        )
        self.train_dataloader = DataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.train_batch_size,
            shuffle=self.config.data.shuffle_train_dataloader,
            drop_last=True,
            collate_fn=collate_fn,
        )

        self.val_dataset = InspoValDataset(
            parquet_files=self.config.data.val_files,
            tokenizer=self.tokenizer,
            prompt_key=self.config.data.prompt_key,
            max_prompt_length=self.config.data.max_prompt_length,
            filter_prompts=True,
            return_raw_chat=self.config.data.get("return_raw_chat", False),
            truncation="error",
            instruction=self.instruction,
        )
        if self.config.data.val_data_num is not None:
            if self.config.data.val_data_num > len(self.val_dataset.dataframe):
                print(f"[WARNING] validation dataset size is smaller than desired size. Using {len(self.val_dataset.dataframe)}")
            else:
                self.val_dataset.dataframe = self.val_dataset.dataframe.sample(
                    self.config.data.val_data_num, random_state=42
                )
        print(f"filtered validation dataset size: {len(self.val_dataset.dataframe)}")

        self.val_dataloader = DataLoader(
            dataset=self.val_dataset,
            batch_size=self.config.data.val_batch_size,
            shuffle=False,
            drop_last=True,
            collate_fn=collate_fn,
        )
        self.inspo_val_dataloader = DataLoader(
            dataset=self.inspo_val_dataset,
            batch_size=self.config.data.inspo_val_batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )
        print(f"Size of train dataloader: {len(self.train_dataloader)}")
        print(f"Size of val dataloader: {len(self.val_dataloader)}")
        print(f"Size of INSPO val dataloader: {len(self.inspo_val_dataloader)}")
        assert len(self.train_dataloader) >= 1
        assert len(self.val_dataloader) >= 1

        # Inject total_training_steps to actor/critic optim_config
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    # -- Validation ------------------------------------------------------------

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []

        gen_config = GenerationConfig(
            max_turns=self.config.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_obs_length=self.config.data.max_obs_length,
            num_gpus=self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes,
            no_think_rl=self.config.algorithm.no_think_rl,
            search_url=self.config.retriever.url,
            topk=self.config.retriever.topk,
        )
        generation_manager = LLMGenerationManager(
            tokenizer=self.tokenizer,
            actor_rollout_wg=self.actor_rollout_wg,
            config=gen_config,
            is_validation=True,
        )

        for batch_dict in self.val_dataloader:
            timing_raw = {}
            prompts = batch_dict["prompt"]
            sample_size = len(prompts)

            # Inject instruction from the best active candidate in population P
            list_input_ids, list_attention_mask, list_position_ids = [], [], []
            list_prompt_id, list_prompt = [], []
            sampled_indices = torch.argmax(self.importance_weights).repeat(sample_size)
            sampled_prompts = [self.instruction_population[i] for i in sampled_indices]

            for i, prompt in enumerate(prompts):
                prompt[0]["content"] = sampled_prompts[i] + prompt[0]["content"]
                list_prompt.append(prompt)
                ids, mask, pos = self._format_and_tokenize(prompt)
                list_input_ids.append(ids)
                list_attention_mask.append(mask)
                list_position_ids.append(pos)
                list_prompt_id.append(sampled_indices[i].item())

            batch_dict["input_ids"] = torch.stack(list_input_ids)
            batch_dict["attention_mask"] = torch.stack(list_attention_mask)
            batch_dict["position_ids"] = torch.stack(list_position_ids)
            batch_dict["prompt_id"] = np.array(list_prompt_id, dtype=object)
            batch_dict["prompt"] = np.array(list_prompt, dtype=object)

            test_batch = DataProto.from_single_dict(batch_dict)
            test_gen_batch = test_batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": False,
                "validate": True,
            }

            with _timer("step", timing_raw):
                first_input_ids = test_gen_batch.batch["input_ids"][:, -gen_config.max_start_length:].clone()
                with _timer("gen", timing_raw):
                    generation_manager.timing_raw = timing_raw
                    final_gen_batch_output = generation_manager.run_llm_loop(
                        gen_batch=test_gen_batch, initial_input_ids=first_input_ids,
                    )
                test_batch = test_batch.union(final_gen_batch_output)
                for key in test_batch.batch.keys():
                    test_batch.batch[key] = test_batch.batch[key].long()

                reward_tensor = self.val_reward_fn(test_batch)
                reward_tensor_lst.append(reward_tensor)
                data_source_lst.append(
                    test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0])
                )

        reward_tensor = torch.cat([rw.sum(-1) for rw in reward_tensor_lst], dim=0).cpu()
        data_sources = np.concatenate(data_source_lst, axis=0)
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            ds = data_sources[i]
            data_source_reward.setdefault(ds, []).append(reward_tensor[i].item())

        metric_dict = {f"val/test_score/{ds}": np.mean(rw) for ds, rw in data_source_reward.items()}
        print(f"Validation metrics: {metric_dict}")
        return metric_dict

    def _evaluate_instruction(self, instruction):
        """Evaluate a single instruction candidate on D_B (the INSPO validation set)."""
        reward_tensor_lst = []
        data_source_lst = []

        gen_config = GenerationConfig(
            max_turns=self.config.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_obs_length=self.config.data.max_obs_length,
            num_gpus=self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes,
            no_think_rl=self.config.algorithm.no_think_rl,
            search_url=self.config.retriever.url,
            topk=self.config.retriever.topk,
        )
        generation_manager = LLMGenerationManager(
            tokenizer=self.tokenizer,
            actor_rollout_wg=self.actor_rollout_wg,
            config=gen_config,
            is_validation=True,
        )

        for batch_dict in self.inspo_val_dataloader:
            timing_raw = {}
            prompts = batch_dict["prompt"]

            list_input_ids, list_attention_mask, list_position_ids, list_prompt = [], [], [], []
            for i, prompt in enumerate(prompts):
                prompt[0]["content"] = instruction + prompt[0]["content"]
                list_prompt.append(prompt)
                ids, mask, pos = self._format_and_tokenize(prompt)
                list_input_ids.append(ids)
                list_attention_mask.append(mask)
                list_position_ids.append(pos)

            batch_dict["input_ids"] = torch.stack(list_input_ids)
            batch_dict["attention_mask"] = torch.stack(list_attention_mask)
            batch_dict["position_ids"] = torch.stack(list_position_ids)
            batch_dict["prompt"] = np.array(list_prompt, dtype=object)

            test_batch = DataProto.from_single_dict(batch_dict)
            test_gen_batch = test_batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": False,
                "validate": True,
            }

            with _timer("step", timing_raw):
                first_input_ids = test_gen_batch.batch["input_ids"][:, -gen_config.max_start_length:].clone()
                with _timer("gen", timing_raw):
                    generation_manager.timing_raw = timing_raw
                    final_gen_batch_output = generation_manager.run_llm_loop(
                        gen_batch=test_gen_batch, initial_input_ids=first_input_ids,
                    )
                test_batch = test_batch.union(final_gen_batch_output)
                for key in test_batch.batch.keys():
                    test_batch.batch[key] = test_batch.batch[key].long()

                reward_tensor, replay_buffer_entries = self.inspo_reward_fn(test_batch)
                self.replay_buffer = replay_buffer_entries
                reward_tensor_lst.append(reward_tensor)
                data_source_lst.append(
                    test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0])
                )

        reward_tensor = torch.cat([rw.sum(-1) for rw in reward_tensor_lst], dim=0).cpu()
        data_sources = np.concatenate(data_source_lst, axis=0)
        data_source_reward = {}
        mean_reward = []
        for i in range(reward_tensor.shape[0]):
            ds = data_sources[i]
            data_source_reward.setdefault(ds, []).append(reward_tensor[i].item())
            mean_reward.append(reward_tensor[i].item())

        metric_dict = {f"inspo/eval_score/{ds}": np.mean(rw) for ds, rw in data_source_reward.items()}
        metric_dict["inspo/eval_score/mean"] = np.mean(mean_reward)
        print(f"INSPO evaluation metrics: {metric_dict}")
        return metric_dict

    # -- Worker initialization -------------------------------------------------

    def init_workers(self):
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {
            pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()
        }

        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        if self.config.algorithm.adv_estimator == "gae":
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Critic], config=self.config.critic
            )
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls
            self.use_critic = True
        elif self.config.algorithm.adv_estimator == "grpo":
            self.use_critic = False
        else:
            raise NotImplementedError

        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        if self.use_rm:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RewardModel],
                config=self.config.reward_model,
            )
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # Create colocated worker groups
        all_wg = {}
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict)
            wg = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, default_megatron_kwargs=None,
            )
            spawn_wg = wg.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.hybrid_engine:
            self.actor_rollout_wg = all_wg["actor_rollout"]
        if self.use_critic:
            self.critic_wg = all_wg["critic"]
        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
        if self.use_rm:
            self.rm_wg = all_wg["rm"]

    # -- Instruction population metrics ----------------------------------------

    def compute_population_metrics(self, batch):
        """Compute per-instruction reward metrics for the instruction population P."""
        prompt_ids = batch.non_tensor_batch.get("prompt_id")
        if prompt_ids is None:
            return {}

        reward_per_prompt = {i: [] for i in range(len(self.instruction_population))}
        rewards = batch.batch["token_level_scores"].sum(-1).cpu()

        for i in range(len(prompt_ids)):
            pid = int(prompt_ids[i])
            reward_per_prompt[pid].append(rewards[i].item())

        prompt_reward_pool = torch.zeros(len(self.instruction_population))
        for pid, rws in reward_per_prompt.items():
            if rws:
                prompt_reward_pool[pid] = np.mean(rws)

        self.weight_history.append(prompt_reward_pool)

        # Sliding window average for importance weight computation
        window = self.weight_history[-self.context_window:]
        running_weights = torch.stack(window).mean(dim=0)

        # Update importance weights W and selection probabilities p(I_j|W;P) via softmax
        active_rewards = running_weights[self.active_mask]
        if len(active_rewards) > 0:
            temperature = self.tau
            scaled = active_rewards / max(temperature, 1e-8)
            softmax_probs = torch.softmax(scaled, dim=0)
            self.importance_weights = torch.zeros(len(self.instruction_population))
            active_indices = torch.where(self.active_mask)[0]
            self.importance_weights[active_indices] = softmax_probs

        # Pruning (paper: K_p)
        if (
            self.global_steps > 0
            and self.global_steps % self.prune_period == 0
            and self.global_steps <= self.evolve_steps
        ):
            num_active = self.active_mask.sum().item()
            num_to_prune = max(1, num_active // 2)
            if num_active > 1 and num_active - num_to_prune >= 1:
                active_indices = torch.where(self.active_mask)[0]
                sorted_indices = torch.argsort(active_rewards)
                indices_to_prune = active_indices[sorted_indices[:num_to_prune]]
                self.active_mask[indices_to_prune] = False
                print(f"Step {self.global_steps}: Pruned {len(indices_to_prune)} instructions. {self.active_mask.sum()} remain.")

        # Renormalize selection probabilities
        modified_probs = self.importance_weights.clone()
        modified_probs[~self.active_mask] = 0.0
        prob_sum = modified_probs.sum()
        if prob_sum > 0:
            self.importance_weights = modified_probs / prob_sum

        metrics = {}
        for i in range(len(self.instruction_population)):
            metrics[f"inspo/reward_per_instruction/{i}"] = prompt_reward_pool[i].item()
            metrics[f"inspo/importance_weight/{i}"] = running_weights[i].item()
            metrics[f"inspo/selection_prob/{i}"] = self.importance_weights[i].item()

        # Instruction evolution (paper: K_e)
        if (
            self.global_steps > 0
            and self.global_steps % self.evolve_period == 0
            and self.global_steps <= self.evolve_steps
        ):
            metrics.update(self._evolve_population(running_weights))

        # Log instruction population P state to wandb
        prompt_table = wandb.Table(columns=["Global Step", "Prompt ID", "Prompt Text", "Running Reward", "Selection Probability", "Is Active"])
        for i, text in enumerate(self.instruction_population):
            prompt_table.add_data(self.global_steps, i, text, running_weights[i].item(), self.importance_weights[i].item(), self.active_mask[i].item())
        metrics["inspo/population_state"] = prompt_table

        return metrics

    def _evolve_population(self, running_weights):
        """Generate new instruction candidates from N_parent parents (paper: instruction evolution)."""
        active_probs = self.importance_weights.clone()
        active_probs[~self.active_mask] = -1.0
        k = min(self.n_parent, self.active_mask.sum().item())
        if k == 0:
            return {}

        top_k_indices = torch.topk(active_probs, k).indices
        top_k_prompts = [self.instruction_population[i] for i in top_k_indices]
        print(f"Step {self.global_steps}: Evolving from {k} top instructions.")

        new_prompts = top_k_prompts.copy()
        all_candidates = []

        # Optionally compute baseline score for filtering
        baseline_mean_score = None
        if self.config.inspo.use_baseline:
            baseline_metrics = self._evaluate_instruction(instruction=top_k_prompts[0])
            baseline_mean_score = baseline_metrics["inspo/eval_score/mean"]

        # Resolve optimizer name via OPTIMIZER_ALIASES for backward compatibility
        optimizer_name = OPTIMIZER_ALIASES.get(self.config.inspo.optimizer, self.config.inspo.optimizer)

        max_retry = 10
        retry_count = 0
        while len(all_candidates) < self.n_candidates and retry_count < max_retry:
            retry_count += 1
            pre_candidates = []

            if optimizer_name == "paraphrase":
                for parent in top_k_prompts:
                    pre_candidates.extend(self.optimizer.paraphrase(parent))
            elif optimizer_name == "history":
                scores = [round(100 * s, 1) for s in running_weights.tolist()]
                pre_candidates.extend(self.optimizer.history(self.instruction_population, scores))
            elif optimizer_name == "reflection":
                failed = [rgs for rgs in self.replay_buffer if rgs["score"] == 0]
                failed_sample = random.sample(failed, min(4, len(failed)))
                for parent in top_k_prompts:
                    pre_candidates.extend(self.optimizer.reflection(parent, failed_sample))
            else:
                raise ValueError(f"Unknown INSPO optimizer: {self.config.inspo.optimizer}")

            # Verify candidates
            if self.config.inspo.use_verifier:
                verified = []
                for c in pre_candidates:
                    ok = all(tag in c for tag in VERIFIER_TAGS)
                    if ok and baseline_mean_score is not None:
                        score = self._evaluate_instruction(instruction=c)["inspo/eval_score/mean"]
                        ok = score >= baseline_mean_score
                    if ok:
                        verified.append(c)
                pre_candidates = verified

            all_candidates.extend(pre_candidates)

        random.shuffle(all_candidates)
        new_prompts.extend(all_candidates)

        target_size = 1 + self.n_candidates
        if len(new_prompts) > target_size:
            new_prompts = new_prompts[:target_size]
        elif len(new_prompts) < target_size:
            fillers = [p for p in self.instruction_population if p not in new_prompts]
            new_prompts.extend((fillers * target_size)[:target_size - len(new_prompts)])

        # Reset population P state
        self.instruction_population = new_prompts
        self.weight_history = []
        self.importance_weights = torch.ones(len(self.instruction_population)) / len(self.instruction_population)
        self.active_mask = torch.ones(len(self.instruction_population), dtype=torch.bool)

        # Optional post-evolution replay-buffer-based pruning
        if self.config.inspo.use_replay_buffer:
            inspo_rewards = torch.zeros(len(self.instruction_population))
            for idx, candidate in enumerate(self.instruction_population):
                score = self._evaluate_instruction(instruction=candidate)["inspo/eval_score/mean"]
                inspo_rewards[idx] = score
            num_to_prune = len(self.instruction_population) // 2
            if num_to_prune > 0:
                to_prune = torch.argsort(inspo_rewards)[:num_to_prune]
                self.active_mask[to_prune] = False
                modified = self.importance_weights.clone()
                modified[~self.active_mask] = 0.0
                s = modified.sum()
                if s > 0:
                    self.importance_weights = modified / s

        return {}

    # -- Checkpoint ------------------------------------------------------------

    def _save_checkpoint(self):
        actor_local_path = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}", "actor")
        self.actor_rollout_wg.save_checkpoint(actor_local_path)
        if self.use_critic:
            critic_local_path = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path)

    def _balance_batch(self, batch, metrics):
        """Balance sequence lengths across DP ranks."""
        attention_mask = batch.batch["attention_mask"]
        dp_size = self.actor_rollout_wg.world_size
        global_seqlen_unbalance = log_seqlen_unbalance(attention_mask, dp_size)
        metrics["global_seqlen_unbalance"] = global_seqlen_unbalance

        partitions = get_seqlen_balanced_partitions(attention_mask, dp_size, equal_size=True)
        batch.reorder(partitions)

    # -- Main training loop ----------------------------------------------------

    def fit(self):
        logger = self.logger
        self.global_steps = 0

        # Optional validation before training
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            # Need instruction_population initialized for validation
            self.instruction_population = [INSTRUCTION_SET[0]]
            self.importance_weights = torch.ones(1)
            self.active_mask = torch.ones(1, dtype=torch.bool)
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # Initialize instruction population P
        if self.config.inspo.enable:
            # Resolve optimizer name via OPTIMIZER_ALIASES for backward compatibility
            optimizer_name = OPTIMIZER_ALIASES.get(self.config.inspo.optimizer, self.config.inspo.optimizer)

            if self.config.inspo.initialize_population:
                init_prompt = INSTRUCTION_SET[self.config.inspo.seed_instruction]
                new_prompts = [init_prompt]
                print(f"Using INSPO optimizer: {self.config.inspo.optimizer} for initial evolution.")
                if optimizer_name == "paraphrase":
                    candidates = self.optimizer.paraphrase(init_prompt)
                elif optimizer_name == "reflection":
                    _ = self._evaluate_instruction(instruction=init_prompt)
                    failed = [rgs for rgs in self.replay_buffer if rgs["score"] == 0]
                    failed_sample = random.sample(failed, min(4, len(failed)))
                    candidates = self.optimizer.reflection(init_prompt, failed_sample)
                else:
                    raise ValueError(f"Unknown INSPO optimizer: {self.config.inspo.optimizer}")
                random.shuffle(candidates)
                new_prompts.extend(candidates)
                target = 1 + self.n_candidates
                if len(new_prompts) > target:
                    new_prompts = new_prompts[:target]
                elif len(new_prompts) < target:
                    fillers = [p for p in INSTRUCTION_SET if p not in new_prompts]
                    new_prompts.extend((fillers * target)[:target - len(new_prompts)])
                self.instruction_population = new_prompts
            else:
                self.instruction_population = INSTRUCTION_SET
            self.prune_period = self.config.inspo.prune_period
            self.evolve_period = self.config.inspo.evolve_period
        else:
            self.instruction_population = [INSTRUCTION_SET[0]]
            self.prune_period = self.total_training_steps + 1
            self.evolve_period = self.total_training_steps + 1

        self.weight_history = []
        self.context_window = self.config.inspo.context_window
        self.tau = self.config.inspo.tau
        self.evolve_steps = self.config.inspo.evolve_steps
        self.n_parent = self.config.inspo.n_parent
        self.importance_weights = torch.ones(len(self.instruction_population)) / len(self.instruction_population)
        self.active_mask = torch.ones(len(self.instruction_population), dtype=torch.bool)

        self.global_steps += 1

        gen_config = GenerationConfig(
            max_turns=self.config.max_turns,
            max_start_length=self.config.data.max_start_length,
            max_prompt_length=self.config.data.max_prompt_length,
            max_response_length=self.config.data.max_response_length,
            max_obs_length=self.config.data.max_obs_length,
            num_gpus=self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes,
            no_think_rl=self.config.algorithm.no_think_rl,
            search_url=self.config.retriever.url,
            topk=self.config.retriever.topk,
        )
        generation_manager = LLMGenerationManager(
            tokenizer=self.tokenizer,
            actor_rollout_wg=self.actor_rollout_wg,
            config=gen_config,
        )

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                print(f"epoch {epoch}, step {self.global_steps}")
                metrics = {}
                timing_raw = {}

                # -- Dynamic instruction sampling from population P --------
                prompts = batch_dict["prompt"]
                sample_size = len(prompts)
                list_input_ids, list_attention_mask, list_position_ids = [], [], []
                list_prompt_id, list_prompt = [], []
                sampled_indices = torch.multinomial(self.importance_weights, sample_size, replacement=True)
                sampled_prompts = [self.instruction_population[i] for i in sampled_indices]

                for i, prompt in enumerate(prompts):
                    prompt[0]["content"] = sampled_prompts[i] + prompt[0]["content"]
                    list_prompt.append(prompt)
                    ids, mask, pos = self._format_and_tokenize(prompt)
                    list_input_ids.append(ids)
                    list_attention_mask.append(mask)
                    list_position_ids.append(pos)
                    list_prompt_id.append(sampled_indices[i].item())

                batch_dict["input_ids"] = torch.stack(list_input_ids)
                batch_dict["attention_mask"] = torch.stack(list_attention_mask)
                batch_dict["position_ids"] = torch.stack(list_position_ids)
                batch_dict["prompt_id"] = np.array(list_prompt_id, dtype=object)
                batch_dict["prompt"] = np.array(list_prompt, dtype=object)

                batch = DataProto.from_single_dict(batch_dict)
                batch = batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n_agent, interleave=True,
                )
                gen_batch = batch.pop(batch_keys=["input_ids", "attention_mask", "position_ids"])

                with _timer("step", timing_raw):
                    if not self.config.do_search:
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        batch.non_tensor_batch["uid"] = np.array(
                            [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object,
                        )
                        batch = batch.repeat(
                            repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True,
                        )
                        batch = batch.union(gen_batch_output)
                    else:
                        first_input_ids = gen_batch.batch["input_ids"][:, -gen_config.max_start_length:].clone().long()
                        with _timer("gen", timing_raw):
                            generation_manager.timing_raw = timing_raw
                            final_gen_batch_output = generation_manager.run_llm_loop(
                                gen_batch=gen_batch, initial_input_ids=first_input_ids,
                            )
                        for key in final_gen_batch_output.batch.keys():
                            final_gen_batch_output.batch[key] = final_gen_batch_output.batch[key].long()

                        with torch.no_grad():
                            output = self.actor_rollout_wg.compute_log_prob(final_gen_batch_output)
                            final_gen_batch_output = final_gen_batch_output.union(output)

                        batch.non_tensor_batch["uid"] = batch.non_tensor_batch["index"].copy()
                        batch = batch.repeat(
                            repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True,
                        )
                        batch = batch.union(final_gen_batch_output)

                    self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    for key in batch.batch.keys():
                        if key != "old_log_probs":
                            batch.batch[key] = batch.batch[key].long()

                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        reward_tensor, replay_buffer_entries = self.reward_fn(batch)
                        batch.batch["token_level_scores"] = reward_tensor
                        self.replay_buffer = replay_buffer_entries

                        if not self.config.actor_rollout_ref.actor.use_kl_loss:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl, kl_penalty=self.config.algorithm.kl_penalty,
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                        )

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        metrics.update(reduce_metrics(critic_output.meta_info["metrics"]))

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            if self.config.do_search and self.config.actor_rollout_ref.actor.state_masking:
                                batch, metrics = self._create_loss_mask(batch, metrics)
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and self.global_steps % self.config.trainer.test_freq == 0
                    ):
                        with _timer("testing", timing_raw):
                            val_metrics = self._validate()
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and self.global_steps % self.config.trainer.save_freq == 0:
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                metrics.update(self.compute_population_metrics(batch))
                logger.log(data=metrics, step=self.global_steps)

                self.global_steps += 1
                if self.global_steps >= self.total_training_steps:
                    return

    def _create_loss_mask(self, batch, metrics):
        response_length = batch.batch["responses"].shape[-1]
        response_mask = batch.batch["attention_mask"][:, -response_length:]
        loss_mask = batch.batch["info_mask"][:, -response_length:]
        batch.batch["loss_mask"] = loss_mask
        metrics.update({
            "state_tokens/total": loss_mask.sum().item(),
            "state_tokens/coverage": (loss_mask.sum() / response_mask.sum()).item(),
        })
        return batch, metrics
