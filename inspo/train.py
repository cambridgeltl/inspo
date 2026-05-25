"""
INSPO training entry point.

Replaces `python -m verl.trainer.main_ppo` with INSPO's modified trainer.
Uses Search-R1's worker infrastructure but swaps in RayINSPOTrainer and
INSPO's RewardManager.
"""

import ray
import hydra
import torch
from verl import DataProto

import inspo  # applies patches on import
from inspo.ray_trainer import RayINSPOTrainer, Role, ResourcePoolManager
from inspo.reward import RewardManager


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    if not ray.is_initialized():
        ray.init(
            runtime_env={
                "env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}
            }
        )
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from pprint import pprint
    from omegaconf import OmegaConf

    pprint(OmegaConf.to_container(config, resolve=True))
    OmegaConf.resolve(config)

    instruction = ""

    # Download checkpoint if needed
    from verl.utils import hf_tokenizer
    local_path = config.actor_rollout_ref.model.path

    tokenizer = hf_tokenizer(local_path)

    # Worker classes
    if config.actor_rollout_ref.actor.strategy == "fsdp":
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup
    elif config.actor_rollout_ref.actor.strategy == "megatron":
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup
    else:
        raise NotImplementedError

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = "global_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    if config.reward_model.enable:
        if config.reward_model.strategy == "fsdp":
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == "megatron":
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    # INSPO reward managers: train collects responses, val does not
    reward_fn = RewardManager(tokenizer=tokenizer, config=config, num_examine=0, collect_response=True)
    val_reward_fn = RewardManager(tokenizer=tokenizer, config=config, num_examine=1)
    inspo_reward_fn = RewardManager(tokenizer=tokenizer, config=config, num_examine=1, collect_response=True)

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    trainer = RayINSPOTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=ray_worker_group_cls,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
        inspo_reward_fn=inspo_reward_fn,
        instruction=instruction,
    )
    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    main()
