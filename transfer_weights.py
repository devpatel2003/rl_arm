"""Transfer SAC actor/critic weights to a HER-compatible model.

The SAC (MlpPolicy, flat obs) and HER (MultiInputPolicy, Dict obs) models share
the same hidden layer sizes [512, 512] but have different input projections.
This script copies all compatible layers and saves a warm-started HER model.

Usage:
    python transfer_weights.py \\
        --sac  sac_yaw_results/SAC_2/grip10percent.zip \\
        --out  sac_yaw_results/her_warmstart \\
        --config config_yaw.yaml
"""

from __future__ import annotations

import argparse
import logging

import torch
from stable_baselines3 import SAC
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

from goal_env_yaw import PickAndPlaceGoalEnv
from utils import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _transfer_state_dict(src: dict, dst: dict) -> tuple[int, int]:
    """Copy matching keys (same name + same shape) from src into dst.

    Returns:
        (n_transferred, n_skipped)
    """
    transferred, skipped = 0, 0
    for k in dst:
        if k in src and dst[k].shape == src[k].shape:
            dst[k] = src[k].clone()
            transferred += 1
        else:
            reason = "shape mismatch" if k in src else "key not in source"
            logger.debug("  skip %-50s  (%s)", k, reason)
            skipped += 1
    return transferred, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sac",    required=True, help="Path to SAC .zip checkpoint")
    parser.add_argument("--out",    required=True, help="Output path for warm-started HER model")
    parser.add_argument("--config", default="config_yaw.yaml", help="Config YAML")
    args = parser.parse_args()

    config  = load_config(args.config)
    env_cfg = config["env"]
    sac_cfg = config.get("sac", {})
    her_cfg = config.get("her", {})
    net_cfg = config.get("network", {})

    # ── Load SAC checkpoint (no env needed for weight extraction) ─────
    logger.info("Loading SAC checkpoint: %s", args.sac)
    sac_model = SAC.load(args.sac)
    logger.info("SAC policy device: %s", sac_model.device)

    # ── Build fresh HER model with identical hyperparameters ──────────
    logger.info("Building fresh HER model...")
    her_env = PickAndPlaceGoalEnv(config=env_cfg, render=False)

    from actor_critic import build_policy_kwargs
    policy_kwargs = build_policy_kwargs(config)

    her_model = SAC(
        policy="MultiInputPolicy",
        env=her_env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs={
            "n_sampled_goal":          her_cfg.get("n_sampled_goal", 2),
            "goal_selection_strategy": her_cfg.get("goal_selection_strategy", "future"),
        },
        learning_rate=sac_cfg.get("learning_rate", 1.5e-4),
        buffer_size=sac_cfg.get("buffer_size", 1_000_000),
        learning_starts=sac_cfg.get("learning_starts", 10_000),
        batch_size=sac_cfg.get("batch_size", 512),
        tau=sac_cfg.get("tau", 0.01),
        gamma=sac_cfg.get("gamma", 0.98),
        train_freq=sac_cfg.get("train_freq", 1),
        gradient_steps=sac_cfg.get("gradient_steps", 1),
        ent_coef=sac_cfg.get("ent_coef", "auto"),
        target_entropy=sac_cfg.get("target_entropy", "auto"),
        verbose=sac_cfg.get("verbose", 1),
        policy_kwargs=policy_kwargs,
        device=sac_model.device,
    )

    # ── Transfer actor weights ────────────────────────────────────────
    logger.info("Transferring actor weights...")
    sac_actor_sd = sac_model.policy.actor.state_dict()
    her_actor_sd = her_model.policy.actor.state_dict()
    t, s = _transfer_state_dict(sac_actor_sd, her_actor_sd)
    her_model.policy.actor.load_state_dict(her_actor_sd)
    logger.info("  Actor:   %d transferred, %d skipped (input projection reset)", t, s)

    # ── Transfer critic + critic_target weights ───────────────────────
    for name, her_critic, sac_critic in [
        ("critic",        her_model.policy.critic,        sac_model.policy.critic),
        ("critic_target", her_model.policy.critic_target, sac_model.policy.critic_target),
    ]:
        logger.info("Transferring %s weights...", name)
        sac_sd = sac_critic.state_dict()
        her_sd = her_critic.state_dict()
        t, s = _transfer_state_dict(sac_sd, her_sd)
        her_critic.load_state_dict(her_sd)
        logger.info("  %s: %d transferred, %d skipped", name, t, s)

    # ── Also copy log_ent_coef if entropy tuning is active ───────────
    try:
        her_model.log_ent_coef.data.copy_(sac_model.log_ent_coef.data)
        logger.info("Entropy coefficient copied: %.4f", sac_model.log_ent_coef.exp().item())
    except AttributeError:
        logger.info("Entropy coefficient: fixed (not copied)")

    # ── Save ──────────────────────────────────────────────────────────
    her_model.save(args.out)
    logger.info("Warm-started HER model saved to: %s", args.out)

    # ── Quick sanity check ────────────────────────────────────────────
    logger.info("Sanity check: running one episode with transferred weights...")
    obs, _ = her_env.reset(seed=0)
    for _ in range(50):
        action, _ = her_model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = her_env.step(action)
        if terminated or truncated:
            break
    logger.info(
        "  Sanity check passed — grasp=%s  success=%s",
        info.get("grasp_achieved", False),
        info.get("success", False),
    )

    her_env.close()
    logger.info("Done.")


if __name__ == "__main__":
    main()
