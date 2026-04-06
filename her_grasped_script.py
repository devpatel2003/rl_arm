"""SAC + HER training on PreGraspedGoalEnv.

The object starts in the gripper every episode, so the agent only needs to
solve lift → transport → place.  No Phase 1 curriculum is needed.

Usage
-----
    python her_grasped_script.py                          # default config
    python her_grasped_script.py --config config_grasped_her.yaml
    python her_grasped_script.py --resume path/to/checkpoint.zip
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
    BaseCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv

from actor_critic import build_policy_kwargs, get_architecture_summary
from utils import load_config, set_seed
from environment_goal import PreGraspedGoalEnv


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

class SuccessRateCallback(BaseCallback):
    """Logs rolling success rate and grasp-retention rate to TensorBoard."""

    def __init__(self, window: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._window = window
        self._successes: list[bool] = []
        self._grasps:    list[bool] = []

    def _on_step(self) -> bool:
        for done, info in zip(
            self.locals.get("dones", []), self.locals.get("infos", [])
        ):
            if done:
                self._successes.append(bool(info.get("success", False)))
                self._grasps.append(bool(info.get("grasp_achieved", False)))
                for buf in (self._successes, self._grasps):
                    if len(buf) > self._window:
                        buf.pop(0)

        if self._successes:
            self.logger.record("rollout/success_rate",
                               float(np.mean(self._successes)))
            self.logger.record("rollout/grasp_retention",
                               float(np.mean(self._grasps)))
        return True


def _build_callbacks(
    results_dir: str,
    eval_env,
    eval_freq: int,
    checkpoint_freq: int,
    n_eval_episodes: int,
) -> CallbackList:
    best_model_dir  = os.path.join(results_dir, "best_model")
    checkpoint_dir  = os.path.join(results_dir, "checkpoints")
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    return CallbackList([
        EvalCallback(
            eval_env=eval_env,
            best_model_save_path=best_model_dir,
            log_path=results_dir,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
            render=False,
        ),
        CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=checkpoint_dir,
            name_prefix="her_grasped",
            save_replay_buffer=True,
            verbose=1,
        ),
        SuccessRateCallback(window=100),
    ])


def _make_env(cfg: dict):
    def _init():
        return PreGraspedGoalEnv(config=cfg, render=False)
    return _init


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="config_grasped_her.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--resume", metavar="PATH", default=None,
        help="Resume from this checkpoint .zip (replay buffer loaded automatically)",
    )
    args = parser.parse_args()

    config    = load_config(args.config)
    env_cfg   = config.get("env", {})
    sac_cfg   = config.get("sac", {})
    her_cfg   = config.get("her", {})
    train_cfg = config.get("training", {})
    paths_cfg = config.get("paths", {})

    seed: int = train_cfg.get("seed", 42)
    set_seed(seed)
    torch.backends.cudnn.benchmark = True

    results_dir: str = paths_cfg.get("results_dir", "her_grasped_results/")
    os.makedirs(results_dir, exist_ok=True)

    device_cfg: str = sac_cfg.get("device", "auto")
    device_str = (
        "cuda" if (device_cfg == "auto" and torch.cuda.is_available())
        else (device_cfg if device_cfg != "auto" else "cpu")
    )

    n_envs: int      = train_cfg.get("n_envs", 8)
    total_steps: int = sac_cfg.get("total_timesteps", 10_000_000)
    eval_freq: int   = train_cfg.get("eval_freq", 1_250)
    ckpt_freq: int   = train_cfg.get("checkpoint_freq", 6_250)
    n_eval: int      = train_cfg.get("n_eval_episodes", 10)

    policy_kwargs = build_policy_kwargs(config)
    arch_summary  = get_architecture_summary(policy_kwargs)

    # ── Sanity-check env ──────────────────────────────────────────────
    _check = PreGraspedGoalEnv(config=env_cfg, render=False)
    obs, info = _check.reset(seed=seed)
    assert info["grasp_achieved"], "Sanity check failed: object not grasped at reset"
    logger.info(
        "Env check — obs: %s  achieved_goal: %s  desired_goal: %s",
        obs["observation"].shape,
        obs["achieved_goal"].shape,
        obs["desired_goal"].shape,
    )
    logger.info("Architecture: %s  |  Device: %s", arch_summary, device_str)
    _check.close()

    # ── Vectorised training env ───────────────────────────────────────
    train_env = SubprocVecEnv([_make_env(env_cfg) for _ in range(n_envs)])
    eval_env  = PreGraspedGoalEnv(config=env_cfg, render=False)

    # HerReplayBuffer.sample() raises if called before at least one episode
    # has completed.  learning_starts must be > max_steps × n_envs.
    max_steps     = env_cfg.get("max_steps", 300)
    learning_starts = max(
        sac_cfg.get("learning_starts", 5_000),
        max_steps * n_envs + 1,
    )
    logger.info("learning_starts set to %d", learning_starts)

    if args.resume:
        # ── Resume from checkpoint ────────────────────────────────────
        logger.info("Resuming from: %s", args.resume)
        model = SAC.load(
            args.resume,
            env=train_env,
            tensorboard_log=results_dir,
            device=device_str,
        )
        replay_buffer_path = args.resume.replace(".zip", "_replay_buffer.pkl")
        if os.path.exists(replay_buffer_path):
            model.load_replay_buffer(replay_buffer_path)
            logger.info("Replay buffer loaded from: %s", replay_buffer_path)
        else:
            logger.warning("No replay buffer found at %s — starting fresh buffer", replay_buffer_path)
    else:
        # ── Fresh training run ────────────────────────────────────────
        model = SAC(
            policy="MultiInputPolicy",
            env=train_env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs={
                "n_sampled_goal":          her_cfg.get("n_sampled_goal", 4),
                "goal_selection_strategy": her_cfg.get("goal_selection_strategy", "future"),
            },
            learning_rate=sac_cfg.get("learning_rate", 1e-3),
            buffer_size=sac_cfg.get("buffer_size", 1_000_000),
            learning_starts=learning_starts,
            batch_size=sac_cfg.get("batch_size", 512),
            tau=sac_cfg.get("tau", 0.005),
            gamma=sac_cfg.get("gamma", 0.98),
            train_freq=sac_cfg.get("train_freq", 1),
            gradient_steps=sac_cfg.get("gradient_steps", 1),
            ent_coef=sac_cfg.get("ent_coef", "auto"),
            target_entropy=sac_cfg.get("target_entropy", "auto"),
            verbose=sac_cfg.get("verbose", 1),
            tensorboard_log=results_dir,
            policy_kwargs=policy_kwargs,
            device=device_str,
            seed=seed,
        )

    callbacks = _build_callbacks(results_dir, eval_env, eval_freq, ckpt_freq, n_eval)

    logger.info("=" * 60)
    logger.info("SAC + HER on PreGraspedGoalEnv — %d timesteps", total_steps)
    logger.info("=" * 60)

    try:
        model.learn(
            total_timesteps=total_steps,
            callback=callbacks,
            tb_log_name="SAC_HER_Grasped",
            reset_num_timesteps=(args.resume is None),
        )
    except KeyboardInterrupt:
        logger.warning("Training interrupted — saving model...")
        model.save(os.path.join(results_dir, "interrupted_model"))
        train_env.close()
        eval_env.close()
        return

    final_path = os.path.join(results_dir, "final_model")
    model.save(final_path)
    logger.info("Final model saved to: %s", final_path)

    # ── Final evaluation ──────────────────────────────────────────────
    final_eval_env = PreGraspedGoalEnv(config=env_cfg, render=False)
    rewards, successes, lengths = [], [], []

    for _ in range(n_eval):
        obs_e, _ = final_eval_env.reset()
        done = False
        ep_r, ep_l, ep_s = 0.0, 0, False
        while not done:
            action, _ = model.predict(obs_e, deterministic=True)
            obs_e, r, terminated, truncated, info = final_eval_env.step(action)
            ep_r += float(r)
            ep_l += 1
            done = terminated or truncated
            if info.get("success"):
                ep_s = True
        rewards.append(ep_r)
        successes.append(ep_s)
        lengths.append(ep_l)

    print("\n=== Final Evaluation ===")
    print(f"  Mean reward:          {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  Success rate:         {np.mean(successes) * 100:.1f}%")
    print(f"  Mean episode length:  {np.mean(lengths):.1f} steps")
    print("========================\n")

    final_eval_env.close()
    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
