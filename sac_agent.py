"""Simple wrapper around Stable Baselines3 SAC for the pick-and-place task.

This class handles:
- Building the SAC model from the config
- Training
- Evaluation
- Saving and loading

It keeps SB3-specific setup out of the training script.
"""

from __future__ import annotations

import logging

import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC

from actor_critic import build_policy_kwargs

logger = logging.getLogger(__name__)


class SACAgent:
    """Light wrapper around SB3's SAC model.

    Provides a simple API for training, evaluation, saving, and loading.
    """

    def __init__(self, env: gym.Env, config: dict) -> None:
        """Create the SAC model from the given environment and config.

        Reads SAC hyperparameters from `config["sac"]`, network settings from
        `config["network"]`, and logging paths from `config["paths"]`.
        """
        sac_cfg = config.get("sac", {})
        paths_cfg = config.get("paths", {})

        policy_kwargs = build_policy_kwargs(config)

        self.model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=sac_cfg.get("learning_rate", 3e-4),
            buffer_size=sac_cfg.get("buffer_size", 1_000_000),
            learning_starts=sac_cfg.get("learning_starts", 1000),
            batch_size=sac_cfg.get("batch_size", 256),
            tau=sac_cfg.get("tau", 0.005),
            gamma=sac_cfg.get("gamma", 0.97),
            train_freq=sac_cfg.get("train_freq", 1),
            gradient_steps=sac_cfg.get("gradient_steps", 1),
            ent_coef=sac_cfg.get("ent_coef", "auto"),
            target_entropy=sac_cfg.get("target_entropy", "auto"),
            verbose=sac_cfg.get("verbose", 1),
            tensorboard_log=paths_cfg.get("results_dir", "sac_results/"),
            policy_kwargs=policy_kwargs,
            device=sac_cfg.get("device", "auto"),
        )

        logger.info("SACAgent initialised. Device: %s", self.model.device)

    def train(self, total_timesteps: int, callback=None, reset_num_timesteps: bool = True) -> None:
        """Train the agent for a set number of timesteps."""
        logger.info("Starting training for %d timesteps.", total_timesteps)
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            tb_log_name="SAC",
            reset_num_timesteps=reset_num_timesteps,
        )
        logger.info("Training complete.")

    def evaluate(self, env: gym.Env, n_episodes: int = 10) -> dict:
        """Evaluates the agent in pure exploitation mode over multiple episodes."""
        episode_rewards: list[float] = []
        episode_lengths: list[int] = []
        successes: list[bool] = []

        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            ep_reward = 0.0
            ep_length = 0
            ep_success = False

            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                ep_length += 1
                done = terminated or truncated

                if info.get("success", False):
                    ep_success = True

            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_length)
            successes.append(ep_success)

        results = {
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "success_rate": float(np.mean(successes)),
            "mean_episode_length": float(np.mean(episode_lengths)),
        }

        logger.info(
            "Evaluation over %d episodes — mean_reward=%.2f, success_rate=%.2f",
            n_episodes,
            results["mean_reward"],
            results["success_rate"],
        )
        return results

    def save(self, path: str) -> None:
        """Saves the SAC model to disk using SB3's built-in serialisation."""
        self.model.save(path)
        logger.info("Model saved to '%s'.", path)

    def load(self, path: str, env: gym.Env) -> None:
        """Loads a saved SAC model from disk and re-attaches an environment."""
        self.model = SAC.load(path, env=env)
        logger.info("Model loaded from '%s'.", path)

    @classmethod
    def resume_from_checkpoint(cls, path: str, env: gym.Env, config: dict) -> "SACAgent":
        """Load a checkpoint and patch new hyperparameters from config onto it.

        The replay buffer is intentionally NOT restored — the old buffer may
        contain data from a degraded policy. Fresh exploration is healthier.
        """
        sac_cfg = config.get("sac", {})
        paths_cfg = config.get("paths", {})

        lr = sac_cfg.get("learning_rate", 3e-4)
        tau = sac_cfg.get("tau", 0.005)
        gamma = sac_cfg.get("gamma", 0.99)

        model = SAC.load(
            path,
            env=env,
            tensorboard_log=paths_cfg.get("results_dir", "sac_results/"),
            # custom_objects lets us override saved hyperparams
            custom_objects={
                "learning_rate": lr,
                "tau": tau,
                "gamma": gamma,
            },
        )

        # Patch the optimizer learning rates in-place
        for opt in [model.actor.optimizer, model.critic.optimizer]:
            for pg in opt.param_groups:
                pg["lr"] = lr
        if hasattr(model, "ent_coef_optimizer"):
            for pg in model.ent_coef_optimizer.param_groups:
                pg["lr"] = lr

        # Delay gradient updates until the buffer has enough diverse data.
        # SB3 does NOT guard against sampling a near-empty buffer — without this,
        # the first update samples batch_size=512 from only ~8 transitions
        # (n_envs steps), causing heavily correlated updates that corrupt the critic.
        # We collect 10k steps × 8 envs = 80k transitions before the first update.
        warm_up_steps = 10_000
        model.learning_starts = model.num_timesteps + warm_up_steps

        agent = cls.__new__(cls)
        agent.model = model
        logger.info(
            "Resumed from '%s' — lr=%.2e, tau=%.4f, gamma=%.4f. "
            "Replay buffer cleared. Gradient updates delayed by %d steps (warm-up).",
            path, lr, tau, gamma, warm_up_steps,
        )
        return agent
