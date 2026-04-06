"""Two-phase SAC → SAC+HER curriculum training for the SO-101 pick-and-place task.

Phase 1 (dense SAC, no HER):
    Uses PickAndPlaceGoalEnv with MultiInputPolicy and a standard replay buffer.
    The agent learns to reach, grasp, lift, and place using shaped dense rewards.
    No HER relabelling — object rarely moves without a grasp, so HER is useless here.

Phase 2 (SAC + HER):
    Saves the Phase 1 model, creates a new SAC with HerReplayBuffer, and copies
    ALL weights from Phase 1.  Because both phases use identical policy types and
    observation spaces, the weight copy is exact — no shape mismatches, no warm-up
    needed.  HER now has meaningful transitions to relabel (the agent can grasp),
    so it accelerates convergence toward the final goal.

Usage:
    python her_curriculum_script.py --config config_yaw.yaml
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
    def __init__(self, window: int = 100, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._window = window
        self._episode_successes: list[bool] = []
        self._episode_grasps: list[bool] = []
        self._episode_early_terms: list[bool] = []

    def _on_step(self) -> bool:
        for done, info in zip(self.locals.get("dones", []), self.locals.get("infos", [])):
            if done:
                self._episode_successes.append(bool(info.get("success", False)))
                self._episode_grasps.append(bool(info.get("grasp_achieved", False)))
                truncated = bool(info.get("TimeLimit.truncated", False))
                self._episode_early_terms.append(
                    not info.get("success", False) and not truncated
                )
                for buf in (self._episode_successes, self._episode_grasps, self._episode_early_terms):
                    if len(buf) > self._window:
                        buf.pop(0)
        if self._episode_successes:
            self.logger.record("rollout/success_rate",   float(np.mean(self._episode_successes)))
            self.logger.record("rollout/grasp_rate",     float(np.mean(self._episode_grasps)))
            self.logger.record("rollout/collision_rate", float(np.mean(self._episode_early_terms)))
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


def _build_callbacks(results_dir: str, eval_env, eval_freq: int,
                     checkpoint_freq: int, n_eval_episodes: int,
                     name_prefix: str) -> CallbackList:
    best_model_dir = os.path.join(results_dir, "best_model")
    checkpoint_dir = os.path.join(results_dir, "checkpoints")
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
            name_prefix=name_prefix,
            save_replay_buffer=True,   # enables resume without buffer loss
            verbose=1,
        ),
        SuccessRateCallback(window=100),
    ])


def _transfer_all_weights(src: SAC, dst: SAC) -> None:
    """Copy every matching weight from src to dst.

    Both models must use MultiInputPolicy on the same observation space,
    so all layer names and shapes match exactly.
    """
    for src_net, dst_net, label in [
        (src.policy.actor,         dst.policy.actor,         "actor"),
        (src.policy.critic,        dst.policy.critic,        "critic"),
        (src.policy.critic_target, dst.policy.critic_target, "critic_target"),
    ]:
        src_sd = src_net.state_dict()
        dst_sd = dst_net.state_dict()
        transferred = skipped = 0
        for k in dst_sd:
            if k in src_sd and dst_sd[k].shape == src_sd[k].shape:
                dst_sd[k] = src_sd[k].clone()
                transferred += 1
            else:
                skipped += 1
        dst_net.load_state_dict(dst_sd)
        logger.info("  %-16s  %d transferred, %d skipped", label, transferred, skipped)

    # Copy entropy coefficient
    try:
        dst.log_ent_coef.data.copy_(src.log_ent_coef.data)
        logger.info("  log_ent_coef     copied: %.4f", src.log_ent_coef.exp().item())
    except AttributeError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config_yaw.yaml", help="Path to config YAML")
    parser.add_argument(
        "--skip-phase1", metavar="PATH",
        default=None,
        help="Skip Phase 1 and load this model directly into Phase 2. "
             "Example: sac_her_yaw_results/phase1/best_model/best_model.zip",
    )
    parser.add_argument(
        "--resume-phase1", metavar="PATH",
        default=None,
        help="Resume Phase 1 training from this checkpoint instead of starting fresh. "
             "Example: sac_her_yaw_results/phase1/best_model/best_model.zip",
    )
    args = parser.parse_args()

    config    = load_config(args.config)
    env_cfg   = config.get("env", {})

    # Derive goal env module — explicit key takes priority over filename heuristic
    if "goal_env_module" in config:
        goal_env_module_name = config["goal_env_module"]
    else:
        config_stem = os.path.splitext(os.path.basename(args.config))[0]
        suffix = config_stem[len("config"):]
        goal_env_module_name = "goal_env" + suffix
    GoalEnvCls = importlib.import_module(goal_env_module_name).PickAndPlaceGoalEnv
    logger.info("Using goal env module: %s", goal_env_module_name)
    paths_cfg = config.get("paths", {})
    train_cfg = config.get("training", {})
    sac_cfg   = config.get("sac", {})
    her_cfg   = config.get("her", {})

    # Phase 2 env config: start from Phase 1 settings and apply overrides.
    # Restores placement rewards (w_place, success_bonus) that are disabled in Phase 1.
    phase2_env_cfg = {**env_cfg, **config.get("phase2_env", {})}
    if config.get("phase2_env"):
        logger.info("Phase 2 env overrides: %s", config["phase2_env"])

    seed: int = train_cfg.get("seed", 42)
    set_seed(seed)
    torch.backends.cudnn.benchmark = True

    results_dir: str = paths_cfg.get("her_results_dir", "sac_her_yaw_results/")
    os.makedirs(results_dir, exist_ok=True)

    device_cfg: str = sac_cfg.get("device", "auto")
    device_str = "cuda" if (device_cfg == "auto" and torch.cuda.is_available()) else (
        device_cfg if device_cfg != "auto" else "cpu"
    )

    policy_kwargs  = build_policy_kwargs(config)
    arch_summary   = get_architecture_summary(policy_kwargs)
    n_envs: int    = train_cfg.get("n_envs", 8)
    eval_freq      = train_cfg.get("eval_freq", 1_250)
    checkpoint_freq = train_cfg.get("checkpoint_freq", 6_250)
    n_eval_episodes = train_cfg.get("n_eval_episodes", 10)

    total_timesteps: int = sac_cfg.get("total_timesteps", 60_000_000)
    phase1_steps: int    = sac_cfg.get("phase1_steps", 8_000_000)
    phase2_steps: int    = total_timesteps - phase1_steps

    logger.info(
        "Curriculum plan — Phase 1 (SAC, no HER): %d steps  |  Phase 2 (SAC+HER): %d steps",
        phase1_steps, phase2_steps,
    )

    # ── Sanity check ──────────────────────────────────────────────────
    env_check = GoalEnvCls(config=env_cfg, render=False)
    obs, _ = env_check.reset(seed=seed)
    logger.info(
        "Obs shapes — observation: %s  achieved_goal: %s  desired_goal: %s",
        obs["observation"].shape, obs["achieved_goal"].shape, obs["desired_goal"].shape,
    )
    logger.info("Architecture: %s  |  Device: %s", arch_summary, device_str)
    env_check.close()

    phase1_dir = os.path.join(results_dir, "phase1")
    os.makedirs(phase1_dir, exist_ok=True)

    if args.skip_phase1:
        # ── Skip Phase 1: load existing checkpoint directly ───────────
        logger.info("=" * 60)
        logger.info("PHASE 1 SKIPPED — loading model from: %s", args.skip_phase1)
        logger.info("=" * 60)
        # Need a temporary env just to load the model structure
        _tmp_env = GoalEnvCls(config=env_cfg, render=False)
        model_p1 = SAC.load(args.skip_phase1, env=_tmp_env, device=device_str)
        _tmp_env.close()
        logger.info("Phase 1 model loaded successfully.")
    else:
        # ═══════════════════════════════════════════════════════════════
        # PHASE 1 — SAC with standard replay buffer (no HER)
        # ═══════════════════════════════════════════════════════════════
        logger.info("=" * 60)
        logger.info("PHASE 1 — SAC (no HER) for %d steps", phase1_steps)
        logger.info("=" * 60)

        train_env_p1 = SubprocVecEnv([_make_env(env_cfg, GoalEnvCls) for _ in range(n_envs)])
        eval_env_p1  = GoalEnvCls(config=env_cfg, render=False)

        if args.resume_phase1:
            logger.info("Resuming Phase 1 from checkpoint: %s", args.resume_phase1)
            model_p1 = SAC.load(
                args.resume_phase1,
                env=train_env_p1,
                tensorboard_log=phase1_dir,
                device=device_str,
            )
            # Restore replay buffer if saved alongside the checkpoint
            replay_buffer_path = args.resume_phase1.replace(".zip", "_replay_buffer.pkl")
            if os.path.exists(replay_buffer_path):
                model_p1.load_replay_buffer(replay_buffer_path)
                logger.info("Replay buffer restored from: %s", replay_buffer_path)
            else:
                logger.warning(
                    "No replay buffer found at %s — agent will retrain on fresh data "
                    "for the first ~%d steps.", replay_buffer_path,
                    sac_cfg.get("learning_starts", 10_000),
                )
        else:
            model_p1 = SAC(
                policy="MultiInputPolicy",
                env=train_env_p1,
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
                tensorboard_log=phase1_dir,
                policy_kwargs=policy_kwargs,
                device=device_str,
                seed=seed,
            )

        callbacks_p1 = _build_callbacks(
            phase1_dir, eval_env_p1, eval_freq, checkpoint_freq,
            n_eval_episodes, name_prefix="phase1_sac",
        )

        try:
            model_p1.learn(
                total_timesteps=phase1_steps,
                callback=callbacks_p1,
                tb_log_name="Phase1_SAC",
                reset_num_timesteps=(args.resume_phase1 is None),
            )
        except KeyboardInterrupt:
            logger.warning("Phase 1 interrupted. Saving...")
            model_p1.save(os.path.join(phase1_dir, "interrupted_model"))
            train_env_p1.close()
            eval_env_p1.close()
            return

        phase1_model_path = os.path.join(phase1_dir, "phase1_final")
        model_p1.save(phase1_model_path)
        logger.info("Phase 1 model saved to: %s", phase1_model_path)

        train_env_p1.close()
        eval_env_p1.close()

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 2 — SAC + HER (weights copied exactly from Phase 1)
    # ═══════════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("PHASE 2 — SAC+HER for %d steps", phase2_steps)
    logger.info("=" * 60)

    phase2_dir = os.path.join(results_dir, "phase2")
    os.makedirs(phase2_dir, exist_ok=True)

    train_env_p2 = SubprocVecEnv([_make_env(phase2_env_cfg, GoalEnvCls) for _ in range(n_envs)])
    eval_env_p2  = GoalEnvCls(config=phase2_env_cfg, render=False)

    model_p2 = SAC(
        policy="MultiInputPolicy",
        env=train_env_p2,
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
        tensorboard_log=phase2_dir,
        policy_kwargs=policy_kwargs,
        device=device_str,
        seed=seed,
    )

    # Perfect weight transfer — identical policy type and obs space
    logger.info("Transferring weights from Phase 1 → Phase 2...")
    _transfer_all_weights(model_p1, model_p2)
    logger.info("Weight transfer complete.")

    # IMPORTANT: reset_num_timesteps=False tells SB3 that learning_starts has
    # already been reached, so Phase 2 begins gradient updates immediately from
    # the transferred policy rather than overwriting it with random-action exploration.
    # Set learning_starts high enough that SB3 won't try to call train() until
    # after learn() has collected at least one complete episode into the buffer.
    # HerReplayBuffer.sample() raises RuntimeError if called before episode end.
    max_steps = phase2_env_cfg.get("max_steps", 500)
    model_p2.learning_starts = max_steps * n_envs + 1
    model_p2.num_timesteps = 0   # let SB3 count Phase 2 steps from zero

    callbacks_p2 = _build_callbacks(
        phase2_dir, eval_env_p2, eval_freq, checkpoint_freq,
        n_eval_episodes, name_prefix="phase2_her",
    )

    try:
        model_p2.learn(
            total_timesteps=phase2_steps,
            callback=callbacks_p2,
            tb_log_name="Phase2_SAC_HER",
            reset_num_timesteps=True,  # num_timesteps already set to 0; policy weights preserved via _transfer_all_weights
        )
    except KeyboardInterrupt:
        logger.warning("Phase 2 interrupted. Saving...")
        model_p2.save(os.path.join(phase2_dir, "interrupted_model"))
        train_env_p2.close()
        eval_env_p2.close()
        return

    final_path = os.path.join(results_dir, "final_model")
    model_p2.save(final_path)
    logger.info("Final model saved to: %s", final_path)

    # ── Final evaluation ──────────────────────────────────────────────
    final_eval_env = GoalEnvCls(config=phase2_env_cfg, render=False)
    episode_rewards, successes, ep_lengths = [], [], []

    for _ in range(n_eval_episodes):
        obs_eval, _ = final_eval_env.reset()
        done = False
        ep_reward, ep_length, ep_success = 0.0, 0, False
        while not done:
            action_eval, _ = model_p2.predict(obs_eval, deterministic=True)
            obs_eval, reward, terminated, truncated, info = final_eval_env.step(action_eval)
            ep_reward += float(reward)
            ep_length += 1
            done = terminated or truncated
            if info.get("success", False):
                ep_success = True
        episode_rewards.append(ep_reward)
        ep_lengths.append(ep_length)
        successes.append(ep_success)

    print("\n=== Final Evaluation (Phase 2 SAC+HER) ===")
    print(f"  Mean reward:          {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Success rate:         {np.mean(successes) * 100:.1f}%")
    print(f"  Mean episode length:  {np.mean(ep_lengths):.1f} steps")
    print("==========================================\n")

    train_env_p2.close()
    eval_env_p2.close()
    final_eval_env.close()

    plot_training_results(phase2_dir)


if __name__ == "__main__":
    main()
