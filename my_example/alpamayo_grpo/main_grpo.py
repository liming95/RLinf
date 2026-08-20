"""RLinf reasoning GRPO entry point using the local Alpamayo dataset adapter."""

import json

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from my_example.alpamayo_grpo.dataset import create_alpamayo_datasets
from rlinf.config import validate_cfg
from rlinf.data.tokenizers import hf_tokenizer
from rlinf.runners.reasoning_runner import ReasoningRunner
from rlinf.scheduler import Cluster, NodePlacementStrategy
from rlinf.scheduler.dynamic_scheduler.scheduler_worker import SchedulerWorker
from rlinf.utils.placement import ModelParallelComponentPlacement, PlacementMode
from rlinf.utils.utils import output_redirector
from rlinf.workers.actor import get_actor_worker
from rlinf.workers.critic import get_critic_worker
from rlinf.workers.inference.utils import get_inference_backend_worker
from rlinf.workers.reward.reward_worker import RewardWorker
from rlinf.workers.rollout.utils import get_rollout_backend_worker

mp.set_start_method("spawn", force=True)


@hydra.main(version_base="1.1")
@output_redirector
def main(cfg) -> None:
    """Launch the stock reasoning workflow with Alpamayo input construction."""
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)

    rollout_cls = get_rollout_backend_worker(cfg)
    rollout = rollout_cls.create_group(cfg, placement).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"),
    )

    critic_inference = None
    if placement.is_pipeline and cfg.critic.use_critic_model:
        critic_inference_cls = get_inference_backend_worker(cfg, "critic")
        critic_inference = critic_inference_cls.create_group(
            cfg, placement, train_role="critic"
        ).launch(
            cluster,
            name=cfg.critic_inference.group_name,
            placement_strategy=placement.get_strategy("critic_inference"),
        )

    actor_inference = None
    if placement.is_pipeline and cfg.algorithm.recompute_logprobs:
        inference_name = "actor_inference" if critic_inference else "inference"
        actor_inference_cls = get_inference_backend_worker(cfg, "actor")
        actor_inference = actor_inference_cls.create_group(cfg, placement).launch(
            cluster,
            name=cfg.inference.group_name,
            placement_strategy=placement.get_strategy(inference_name),
        )

    reward = RewardWorker.create_group(cfg).launch(
        cluster,
        name=cfg.reward.group_name,
        placement_strategy=placement.get_strategy("reward"),
    )
    actor_cls = get_actor_worker(cfg)
    actor = actor_cls.create_group(cfg, placement).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )

    critic = None
    if cfg.critic.use_critic_model:
        critic_cls = get_critic_worker(cfg)
        critic = critic_cls.create_group(cfg, placement, role="critic").launch(
            cluster,
            name=cfg.critic.group_name,
            placement_strategy=placement.get_strategy("critic"),
        )

    scheduler = None
    if placement.placement_mode == PlacementMode.AUTO:
        scheduler = SchedulerWorker.create_group(cfg, placement).launch(
            cluster=cluster,
            name="DynamicScheduler",
            placement_strategy=NodePlacementStrategy(node_ranks=[0]),
        )

    tokenizer = hf_tokenizer(cfg.actor.tokenizer.tokenizer_model)
    train_dataset, val_dataset = create_alpamayo_datasets(cfg, tokenizer)
    runner = ReasoningRunner(
        cfg=cfg,
        placement=placement,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        rollout=rollout,
        actor_inference=actor_inference,
        actor=actor,
        reward=reward,
        scheduler=scheduler,
        critic_inference=critic_inference,
        critic=critic,
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
