"""Train an SAC agent for the SO-101 pick-and-place task."""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv

from actor_critic import build_policy_kwargs, get_architecture_summary
from sac_agent import SACAgent
from utils import load_config, plot_training_results, set_seed


class SuccessRateCallback(BaseCallback):
    """Log rolling success metrics during training."""

    def __init__(self, window: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._window = window
        self._episode_successes: list[bool] = []
        self._episode_grasps: list[bool] = []
        self._episode_early_terms: list[bool] = []  # collision or drop

    def _on_step(self) -> bool:
        """Update and log rollout metrics after each step."""
        dones: list[bool] = self.locals.get("dones", [])
        infos: list[dict] = self.locals.get("infos", [])

        for done, info in zip(dones, infos):
            if done:
                success = bool(info.get("success", False))
                grasp = bool(info.get("grasp_achieved", False))
                truncated = bool(info.get("TimeLimit.truncated", False))
                early_term = not success and not truncated

                self._episode_successes.append(success)
                self._episode_grasps.append(grasp)
                self._episode_early_terms.append(early_term)

                for buf in (
                    self._episode_successes,
                    self._episode_grasps,
                    self._episode_early_terms,
                ):
                    if len(buf) > self._window:
                        buf.pop(0)

        if self._episode_successes:
            self.logger.record("rollout/success_rate", float(np.mean(self._episode_successes)))
            self.logger.record("rollout/grasp_rate", float(np.mean(self._episode_grasps)))
            self.logger.record("rollout/collision_rate", float(np.mean(self._episode_early_terms)))

        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run the full training pipeline."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    # Derive which environment module to use from the config filename.
    # config.yaml       → environment.py
    # config_yaw.yaml   → environment_yaw.py
    config_stem = os.path.splitext(os.path.basename(args.config))[0]  # e.g. "config_yaw"
    env_module_name = config_stem.replace("config", "environment", 1)  # e.g. "environment_yaw"
    if not env_module_name.startswith("environment"):
        env_module_name = "environment"
    import importlib
    env_module = importlib.import_module(env_module_name)
    PickAndPlaceEnv = env_module.PickAndPlaceEnv
    logger.info("Using environment module: %s", env_module_name)

    # Load settings
    config = load_config(args.config)
    env_cfg = config.get("env", {})
    paths_cfg = config.get("paths", {})
    train_cfg = config.get("training", {})
    sac_cfg = config.get("sac", {})

    # Set random seed
    seed: int = train_cfg.get("seed", 42)
    set_seed(seed)
    torch.backends.cudnn.benchmark = True  # speed up fixed-size GPU workloads

    # Create results folder
    results_dir: str = paths_cfg.get("results_dir", "sac_results/")
    os.makedirs(results_dir, exist_ok=True)

    # Check environment setup
    env = PickAndPlaceEnv(config=env_cfg, render=False)
    obs, _ = env.reset(seed=seed)

    policy_kwargs = build_policy_kwargs(config)
    arch_summary = get_architecture_summary(policy_kwargs)

    # Pick device
    device_cfg: str = sac_cfg.get("device", "auto")
    if device_cfg == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = device_cfg

    # Test one random step
    action = env.action_space.sample()
    _, step_reward, step_terminated, _, _ = env.step(action)

    print()
    print("=== Environment Confirmation ===")
    print(
        f"Observation Space: shape={env.observation_space.shape}, "
        f"dtype={env.observation_space.dtype}, "
        f"low={env.observation_space.low.min():.3f}, "
        f"high={env.observation_space.high.max():.3f}"
    )
    print(
        f"Action Space: shape={env.action_space.shape}, "
        f"dtype={env.action_space.dtype}, "
        f"low={env.action_space.low.min():.3f}, "
        f"high={env.action_space.high.max():.3f}"
    )
    print(f"Device: {device_str}")
    print(f"Architecture: {arch_summary}")
    print(f"Reset observation shape: {obs.shape}")
    print(
        f"Step executed successfully. "
        f"Reward: {step_reward:.4f}, Terminated: {step_terminated}"
    )
    print("================================")
    print()

    # Replace single env with parallel training envs
    env.close()
    n_envs: int = train_cfg.get("n_envs", 8)

    def _make_env(cfg: dict):
        def _init():
            return PickAndPlaceEnv(config=cfg, render=False)
        return _init

    env = SubprocVecEnv([_make_env(env_cfg) for _ in range(n_envs)])
    logger.info("Created SubprocVecEnv with %d workers.", n_envs)

    # Callback settings
    eval_freq: int = train_cfg.get("eval_freq", 10_000)
    checkpoint_freq: int = train_cfg.get("checkpoint_freq", 50_000)
    n_eval_episodes: int = train_cfg.get("n_eval_episodes", 10)

    best_model_dir = os.path.join(results_dir, "best_model")
    checkpoint_dir = os.path.join(results_dir, "checkpoints")
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Separate env for evaluation
    eval_env = PickAndPlaceEnv(config=env_cfg, render=False)

    eval_callback = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=best_model_dir,
        log_path=results_dir,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=checkpoint_dir,
        name_prefix="sac_checkpoint",
        verbose=1,
    )

    # Log training success stats
    success_rate_callback = SuccessRateCallback(window=100)

    callbacks = CallbackList([eval_callback, checkpoint_callback, success_rate_callback])

    # Train agent
    total_timesteps: int = sac_cfg.get("total_timesteps", 500_000)
    resume_checkpoint: str = paths_cfg.get("resume_checkpoint", "")

    if resume_checkpoint:
        logger.info("Resuming from checkpoint: %s", resume_checkpoint)
        agent = SACAgent.resume_from_checkpoint(resume_checkpoint, env, config)
        reset_num_timesteps = False
    else:
        agent = SACAgent(env, config)
        reset_num_timesteps = True

    logger.info(
        "Training SAC for %d timesteps. Results → '%s'.",
        total_timesteps,
        results_dir,
    )

    try:
        agent.train(total_timesteps=total_timesteps, callback=callbacks, reset_num_timesteps=reset_num_timesteps)
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user. Saving current model...")
        interrupted_path = os.path.join(results_dir, "interrupted_model")
        agent.save(interrupted_path)
        print(f"\nModel saved to '{interrupted_path}' after interrupt.\n")

    # Save and evaluate final model
    final_model_path = os.path.join(results_dir, "final_model")
    agent.save(final_model_path)
    logger.info("Final model saved to '%s'.", final_model_path)

    final_eval_env = PickAndPlaceEnv(config=env_cfg, render=False)
    results = agent.evaluate(final_eval_env, n_episodes=n_eval_episodes)

    print("\n=== Final Evaluation ===")
    print(f"  Mean reward:          {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"  Success rate:         {results['success_rate'] * 100:.1f}%")
    print(f"  Mean episode length:  {results['mean_episode_length']:.1f} steps")
    print("========================\n")

    plot_training_results(results_dir)

    # Close environments
    env.close()
    eval_env.close()
    final_eval_env.close()


if __name__ == "__main__":
    main()