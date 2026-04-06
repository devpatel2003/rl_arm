"""Shared utilities for the SO-101 pick-and-place RL project.

Provides three functions consumed by ``training_script.py``:

  - ``load_config``: loads and returns the YAML config as a nested dict.
  - ``set_seed``: seeds NumPy, Python's ``random``, and PyTorch for reproducibility.
  - ``plot_training_results``: parses SB3's TensorBoard ``progress.csv`` and saves
    a multi-panel training curve figure to the results directory.

These utilities are intentionally kept small and dependency-light. Any
experiment-tracking integration (W&B, MLflow) would wrap or replace
``plot_training_results`` without touching the other files.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    """Loads a YAML configuration file and returns it as a nested dict.

    Args:
        path (str): Path to the YAML file. Resolved relative to the current
            working directory. Defaults to ``"config.yaml"``.

    Returns:
        dict: Parsed configuration. All YAML scalars, sequences, and mappings
            are converted to their Python equivalents.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        yaml.YAMLError: If the file is not valid YAML.

    Example:
        >>> config = load_config("config.yaml")
        >>> config['sac']['learning_rate']
        0.0003
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: '{path}'")

    with open(path, "r") as fh:
        config = yaml.safe_load(fh)

    logger.info("Config loaded from '%s'.", path)
    return config


def set_seed(seed: int) -> None:
    """Sets the global random seed for NumPy, Python's random, and PyTorch.

    Call this before constructing any environment or model to ensure
    reproducible runs. Note that full determinism in PyBullet physics
    is not guaranteed across platforms.

    Args:
        seed (int): The integer seed value. Passed to ``numpy.random.seed``,
            ``random.seed``, ``torch.manual_seed``, and
            ``torch.cuda.manual_seed_all``.

    Example:
        >>> set_seed(42)
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass  # torch not installed; NumPy/random seeds still set

    logger.info("Global seed set to %d.", seed)


def plot_training_results(results_dir: str) -> None:
    """Plots training curves from SB3's evaluation log and saves to results_dir.

    Reads ``evaluations.npz`` written by SB3's ``EvalCallback`` and produces
    a two-panel figure:

      - **Panel 1**: Mean episodic reward ± std vs training timesteps.
      - **Panel 2**: Mean episode length vs training timesteps.

    The figure is saved as ``training_curves.png`` inside ``results_dir``.
    If the evaluation log does not exist yet (e.g. training was interrupted
    before the first eval), the function logs a warning and returns without
    raising.

    Args:
        results_dir (str): Directory containing SB3 output files, including
            ``evaluations.npz``. Typically ``config['paths']['results_dir']``.

    Example:
        >>> plot_training_results("sac_results/")
        # saves sac_results/training_curves.png
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed — skipping plot.")
        return

    eval_path = os.path.join(results_dir, "evaluations.npz")
    if not os.path.exists(eval_path):
        logger.warning(
            "Evaluation log not found at '%s'. Skipping plot.", eval_path
        )
        return

    data = np.load(eval_path)
    timesteps = data["timesteps"]                 # shape (n_evals,)
    results = data["results"]                     # shape (n_evals, n_eval_episodes)
    ep_lengths = data.get("ep_lengths", None)     # shape (n_evals, n_eval_episodes) or None

    mean_rewards = results.mean(axis=1)
    std_rewards = results.std(axis=1)

    n_panels = 2 if ep_lengths is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 4))
    if n_panels == 1:
        axes = [axes]

    # Panel 1 — reward
    ax = axes[0]
    ax.plot(timesteps, mean_rewards, label="Mean reward", linewidth=1.5)
    ax.fill_between(
        timesteps,
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        alpha=0.25,
        label="±1 std",
    )
    ax.set_xlabel("Timesteps")
    ax.set_ylabel("Episode return")
    ax.set_title("Training reward")
    ax.legend()
    ax.grid(True, linewidth=0.4)

    # Panel 2 — episode length (optional)
    if ep_lengths is not None:
        ax2 = axes[1]
        mean_lengths = ep_lengths.mean(axis=1)
        ax2.plot(timesteps, mean_lengths, color="tab:orange", linewidth=1.5)
        ax2.set_xlabel("Timesteps")
        ax2.set_ylabel("Steps")
        ax2.set_title("Mean episode length")
        ax2.grid(True, linewidth=0.4)

    fig.tight_layout()
    out_path = os.path.join(results_dir, "training_curves.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Training curves saved to '%s'.", out_path)
