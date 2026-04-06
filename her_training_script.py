"""Train an SAC + HER agent for the SO-101 pick-and-place task.

Uses PickAndPlaceGoalEnv (gymnasium.GoalEnv with Dict observation) and
SB3's HerReplayBuffer.  HER adds hindsight transitions by relabelling past
episodes with goals the agent actually achieved, which dramatically improves
sample efficiency on sparse-reward tasks like pick-and-place.

Key differences from training_script.py:
  - Env: PickAndPlaceGoalEnv  (Dict obs: observation / achieved_goal / desired_goal)
  - Policy: MultiInputPolicy  (handles Dict obs)
  - Replay buffer: HerReplayBuffer  (adds hindsight transitions)
  - The flat 'observation' sub-vector is identical to before except
    delta_p_goal is replaced by ee_pos (EE world position from FK).
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv

from actor_critic import build_policy_kwargs, get_architecture_summary
from utils import load_config, plot_training_results, set_seed


class SuccessRateCallback(BaseCallback):
    """Log rolling success / grasp / collision metrics during training."""

    def __init__(self, window: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._window = window
        self._episode_successes: list[bool] = []
        self._episode_grasps: list[bool] = []
        self._episode_early_terms: list[bool] = []

    def _on_step(self) -> bool:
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

                for buf in (self._episode_successes, self._episode_grasps, self._episode_early_terms):
                    if len(buf) > self._window:
                        buf.pop(0)

        if self._episode_successes:
            self.logger.record("rollout/success_rate",    float(np.mean(self._episode_successes)))
            self.logger.record("rollout/grasp_rate",      float(np.mean(self._episode_grasps)))
            self.logger.record("rollout/collision_rate",  float(np.mean(self._episode_early_terms)))

        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _make_env(cfg: dict, env_cls):
    def _init():
        return env_cls(config=cfg, render=False)
    return _init


def main() -> None:
    """Run the full SAC + HER training pipeline."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    args = parser.parse_args()

    # Derive goal env module from config filename:
    # config.yaml → goal_env, config_yaw.yaml → goal_env_yaw
    config_stem = os.path.splitext(os.path.basename(args.config))[0]
    suffix = config_stem[len("config"):]   # e.g. "" or "_yaw"
    goal_env_module_name = "goal_env" + suffix
    PickAndPlaceGoalEnv = importlib.import_module(goal_env_module_name).PickAndPlaceGoalEnv
    logger.info("Using goal env module: %s", goal_env_module_name)

    # ── Config ────────────────────────────────────────────────────────
    config = load_config(args.config)
    env_cfg    = config.get("env", {})
    paths_cfg  = config.get("paths", {})
    train_cfg  = config.get("training", {})
    sac_cfg    = config.get("sac", {})
    her_cfg    = config.get("her", {})

    seed: int = train_cfg.get("seed", 42)
    set_seed(seed)
    torch.backends.cudnn.benchmark = True

    # Separate results dir from plain SAC to avoid overwriting checkpoints/best_model
    results_dir: str = paths_cfg.get("her_results_dir", "sac_her_results/")
    os.makedirs(results_dir, exist_ok=True)

    # ── Sanity-check env ──────────────────────────────────────────────
    env_check = PickAndPlaceGoalEnv(config=env_cfg, render=False)
    obs, _ = env_check.reset(seed=seed)
    action = env_check.action_space.sample()
    _, step_reward, step_terminated, _, _ = env_check.step(action)

    device_cfg: str = sac_cfg.get("device", "auto")
    device_str = "cuda" if (device_cfg == "auto" and torch.cuda.is_available()) else (
        device_cfg if device_cfg != "auto" else "cpu"
    )
    policy_kwargs = build_policy_kwargs(config)
    arch_summary  = get_architecture_summary(policy_kwargs)

    print()
    print("=== SAC + HER Environment Confirmation ===")
    print(f"  Obs['observation'] shape : {obs['observation'].shape}")
    print(f"  Obs['achieved_goal']     : {obs['achieved_goal']}  (object world pos)")
    print(f"  Obs['desired_goal']      : {obs['desired_goal']}   (goal world pos)")
    print(f"  Action Space             : {env_check.action_space.shape}")
    print(f"  Device                   : {device_str}")
    print(f"  Architecture             : {arch_summary}")
    print(f"  Step reward              : {step_reward:.4f}, terminated={step_terminated}")
    print("==========================================")
    print()
    env_check.close()

    # ── Parallel training envs ────────────────────────────────────────
    n_envs: int = train_cfg.get("n_envs", 8)
    env = SubprocVecEnv([_make_env(env_cfg, PickAndPlaceGoalEnv) for _ in range(n_envs)])
    logger.info("Created SubprocVecEnv with %d workers.", n_envs)

    # ── Callbacks ─────────────────────────────────────────────────────
    eval_freq:        int = train_cfg.get("eval_freq",       1_250)
    checkpoint_freq:  int = train_cfg.get("checkpoint_freq", 6_250)
    n_eval_episodes:  int = train_cfg.get("n_eval_episodes", 10)

    best_model_dir  = os.path.join(results_dir, "best_model")
    checkpoint_dir  = os.path.join(results_dir, "checkpoints")
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    eval_env = PickAndPlaceGoalEnv(config=env_cfg, render=False)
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
        name_prefix="sac_her_checkpoint",
        verbose=1,
    )

    success_rate_callback = SuccessRateCallback(window=100)
    callbacks = CallbackList([eval_callback, checkpoint_callback, success_rate_callback])

    # ── HER hyperparameters ───────────────────────────────────────────
    n_sampled_goal: int = her_cfg.get("n_sampled_goal", 4)
    goal_strategy: str  = her_cfg.get("goal_selection_strategy", "future")

    logger.info(
        "HER config — n_sampled_goal=%d  strategy=%s",
        n_sampled_goal, goal_strategy,
    )

    # ── SAC + HER model ───────────────────────────────────────────────
    total_timesteps: int = sac_cfg.get("total_timesteps", 60_000_000)
    resume_checkpoint: str = paths_cfg.get("resume_checkpoint", "")

    if resume_checkpoint:
        logger.info("Resuming from checkpoint: %s", resume_checkpoint)
        model = SAC.load(
            resume_checkpoint,
            env=env,
            tensorboard_log=results_dir,
            custom_objects={
                "learning_rate": sac_cfg.get("learning_rate", 1.5e-4),
                "tau":           sac_cfg.get("tau",  0.01),
                "gamma":         sac_cfg.get("gamma", 0.98),
            },
        )
        reset_num_timesteps = False
    else:
        model = SAC(
            policy="MultiInputPolicy",   # required for Dict obs
            env=env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs={
                "n_sampled_goal":          n_sampled_goal,
                "goal_selection_strategy": goal_strategy,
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
            tensorboard_log=results_dir,
            policy_kwargs=policy_kwargs,
            device=device_str,
            seed=seed,
        )
        reset_num_timesteps = True

    logger.info(
        "Training SAC+HER for %d timesteps. Results → '%s'.",
        total_timesteps, results_dir,
    )

    # ── Train ─────────────────────────────────────────────────────────
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            tb_log_name="SAC_HER",
            reset_num_timesteps=reset_num_timesteps,
        )
    except KeyboardInterrupt:
        logger.warning("Training interrupted. Saving current model...")
        interrupted_path = os.path.join(results_dir, "interrupted_model")
        model.save(interrupted_path)
        print(f"\nModel saved to '{interrupted_path}' after interrupt.\n")

    # ── Save final model ──────────────────────────────────────────────
    final_model_path = os.path.join(results_dir, "final_model")
    model.save(final_model_path)
    logger.info("Final model saved to '%s'.", final_model_path)

    # ── Final evaluation ──────────────────────────────────────────────
    final_eval_env = PickAndPlaceGoalEnv(config=env_cfg, render=False)
    episode_rewards, successes, ep_lengths = [], [], []

    for _ in range(n_eval_episodes):
        obs_eval, _ = final_eval_env.reset()
        done = False
        ep_reward, ep_length, ep_success = 0.0, 0, False

        while not done:
            action_eval, _ = model.predict(obs_eval, deterministic=True)
            obs_eval, reward, terminated, truncated, info = final_eval_env.step(action_eval)
            ep_reward += float(reward)
            ep_length += 1
            done = terminated or truncated
            if info.get("success", False):
                ep_success = True

        episode_rewards.append(ep_reward)
        ep_lengths.append(ep_length)
        successes.append(ep_success)

    print("\n=== Final Evaluation (SAC + HER) ===")
    print(f"  Mean reward:          {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Success rate:         {np.mean(successes) * 100:.1f}%")
    print(f"  Mean episode length:  {np.mean(ep_lengths):.1f} steps")
    print("=====================================\n")

    plot_training_results(results_dir)

    env.close()
    eval_env.close()
    final_eval_env.close()


if __name__ == "__main__":
    main()
