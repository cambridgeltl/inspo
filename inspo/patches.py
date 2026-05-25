"""
Monkey-patches for minor Search-R1 modifications required by INSPO.

These are small, targeted changes to Search-R1 internals:
  - core_algos: KL clamping for numerical stability
  - fsdp_workers: cosine warmup schedule support
  - qa_em: debug_mode parameter for controlling print verbosity
  - registry: Gemma2 model support
"""

import torch


def apply_patches():
    _patch_core_algos()
    _patch_fsdp_workers()
    _patch_qa_em()
    _patch_registry()


def _patch_core_algos():
    """Add KL clamping for numerical stability in PPO loss and KL penalty."""
    from verl.trainer.ppo import core_algos
    import verl.utils.torch_functional as verl_F

    _original_compute_policy_loss = core_algos.compute_policy_loss

    def patched_compute_policy_loss(old_log_prob, log_prob, advantages, eos_mask, cliprange):
        negative_approx_kl = log_prob - old_log_prob
        negative_approx_kl = torch.clamp(negative_approx_kl, min=-20.0, max=20.0)
        ratio = torch.exp(negative_approx_kl)
        ppo_kl = verl_F.masked_mean(-negative_approx_kl, eos_mask)

        pg_losses = -advantages * ratio
        pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
        pg_loss = verl_F.masked_mean(torch.max(pg_losses, pg_losses2), eos_mask)
        pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses).float(), eos_mask)

        return pg_loss, pg_clipfrac, ppo_kl

    core_algos.compute_policy_loss = patched_compute_policy_loss

    _original_kl_penalty = core_algos.kl_penalty

    def patched_kl_penalty(logprob, ref_logprob, kl_penalty):
        if kl_penalty == "low_var_kl":
            kl = ref_logprob - logprob
            kl = torch.clamp(kl, min=-20, max=20)
            ratio = torch.exp(kl)
            kld = (ratio - kl - 1).contiguous()
            return torch.clamp(kld, min=-10, max=10)
        elif kl_penalty == "kl":
            return logprob - ref_logprob
        elif kl_penalty == "abs":
            return (logprob - ref_logprob).abs()
        elif kl_penalty == "full":
            return core_algos.compute_kl(logprob=logprob, ref_logprob=ref_logprob)
        else:
            raise NotImplementedError

    core_algos.kl_penalty = patched_kl_penalty


def _patch_fsdp_workers():
    """Add cosine warmup schedule support to FSDP actor and critic workers."""
    from verl.workers import fsdp_workers
    from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup
    import torch.optim as optim

    _original_actor_build = fsdp_workers.ActorRolloutRefWorker._build_model_optimizer_and_scheduler

    def patched_actor_build(self):
        result = _original_actor_build(self)
        # If cosine warmup was requested, rebuild the scheduler
        if self._is_actor:
            optim_config = self._config.actor.optim
            warmup_style = optim_config.get("warmup_style", "constant")
            if warmup_style == "cosine":
                total_steps = optim_config.get("total_training_steps", 0)
                num_warmup_steps = int(optim_config.get("lr_warmup_steps_ratio", 0.0) * total_steps)
                self._actor_lr_scheduler = get_cosine_schedule_with_warmup(
                    optimizer=self._actor_optimizer,
                    num_warmup_steps=num_warmup_steps,
                    num_training_steps=total_steps,
                )
        return result

    fsdp_workers.ActorRolloutRefWorker._build_model_optimizer_and_scheduler = patched_actor_build

    _original_critic_init = fsdp_workers.CriticWorker._build_critic_model_optimizer

    def patched_critic_init(self, config):
        result = _original_critic_init(self, config)
        warmup_style = config.optim.get("warmup_style", "constant")
        if warmup_style == "cosine":
            total_steps = config.optim.get("total_training_steps", 0)
            num_warmup_steps = int(config.optim.get("lr_warmup_steps_ratio", 0.0) * total_steps)
            critic_module, critic_optimizer, _ = result
            critic_lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer=critic_optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps,
            )
            return critic_module, critic_optimizer, critic_lr_scheduler
        return result

    fsdp_workers.CriticWorker._build_critic_model_optimizer = patched_critic_init


def _patch_qa_em():
    """Add debug_mode parameter to control print verbosity in QA exact match scoring."""
    from verl.utils.reward_score import qa_em
    import random

    _original_compute_score_em = qa_em.compute_score_em

    def patched_compute_score_em(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0, debug_mode=True):
        answer = qa_em.extract_solution(solution_str=solution_str)
        do_print = random.randint(1, 5120) == 1
        if not debug_mode:
            do_print = False

        if do_print:
            print(f"--------------------------------")
            print(f"Golden answers: {ground_truth['target']}")
            print(f"Extracted answer: {answer}")
            print(f"Full string: {solution_str}")
            print(f"EM: {qa_em.qa_exact_match(answer, ground_truth)}")
            print(f"--------------------------------")

        if answer is not None:
            if qa_em.qa_exact_match(answer, ground_truth):
                return score
        return format_score

    qa_em.compute_score_em = patched_compute_score_em


def _patch_registry():
    """Add Gemma2 model support to the rmpad registry."""
    from verl.models import registry
    try:
        from transformers import Gemma2Config
        registry._REOVEPAD_MODELS["gemma2"] = Gemma2Config
    except ImportError:
        pass
