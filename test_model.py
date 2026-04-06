"""Model evaluation / testing script for the SO-101 pick-and-place task.

Loads a saved SAC model and runs it against the environment for a configurable
number of episodes, printing per-episode metrics and a final summary.

Usage examples:
    # Evaluate best model with GUI rendering (10 episodes):
    python test_model.py sac_results/best_model/best_model

    # Headless evaluation, 50 episodes, custom config:
    python test_model.py path/to/model --no-render -n 50 --config my_config.yaml

    # Scan a checkpoints directory and evaluate every checkpoint:
    python test_model.py --scan sac_results/checkpoints/ -n 5 --no-render

    # Save a per-episode CSV report:
    python test_model.py sac_results/final_model --csv results/eval.csv
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import logging
import os
import select
import sys
import termios
import time
import tty

import numpy as np
from stable_baselines3 import SAC

from utils import load_config, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Column widths for the per-episode table ───────────────────────────────────
_TABLE_HEADER = (
    f"{'Ep':>4}  {'Return':>9}  {'Steps':>6}  "
    f"{'Grasped':>7}  {'Success':>7}  {'Term reason':<16}"
)
_TABLE_SEP = "-" * len(_TABLE_HEADER)


@contextlib.contextmanager
def _raw_terminal():
    """Put stdin in cbreak mode so keystrokes are readable without Enter."""
    if not sys.stdin.isatty():
        yield
        return
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _space_pressed() -> bool:
    """Return True if Space is waiting in stdin (non-blocking)."""
    if not sys.stdin.isatty():
        return False
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1) == " "
    return False


def _term_reason(info: dict, terminated: bool, truncated: bool) -> str:
    if info.get("success", False):
        return "success"
    if truncated:
        return "timeout"
    if info.get("collision", False):
        return "collision"
    if info.get("drop", False):
        return "drop"
    return "terminated"


def evaluate_model(
    model: SAC,
    env: PickAndPlaceEnv,
    n_episodes: int,
    seed: int,
    render_delay: float = 0.0,
) -> list[dict]:
    """Run ``n_episodes`` episodes and return per-episode result dicts.

    Args:
        model: Loaded SB3 SAC model.
        env: Environment instance (may have GUI enabled).
        n_episodes: Number of episodes to run.
        seed: Base random seed; episode i uses ``seed + i``.
        render_delay: Seconds to sleep between steps (0 = as fast as possible).

    Returns:
        List of dicts, one per episode, with keys:
            episode, reward, length, grasped, success, term_reason.
    """
    records: list[dict] = []
    interactive = render_delay > 0 and sys.stdin.isatty()

    print()
    if interactive:
        print("(press Space to skip to the next episode)")
    print(_TABLE_HEADER)
    print(_TABLE_SEP)

    with _raw_terminal():
        for ep in range(1, n_episodes + 1):
            obs, _ = env.reset(seed=seed + ep - 1)
            done = False
            skipped = False
            ep_reward = 0.0
            ep_length = 0
            ep_grasped = False
            ep_success = False
            last_info: dict = {}
            last_terminated = False
            last_truncated = False

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += float(reward)
                ep_length += 1
                done = terminated or truncated
                last_info = info
                last_terminated = terminated
                last_truncated = truncated

                if info.get("grasp_achieved", False) or info.get("grasped", False):
                    ep_grasped = True
                if info.get("success", False):
                    ep_success = True

                if render_delay > 0:
                    time.sleep(render_delay)

                if interactive and _space_pressed():
                    skipped = True
                    break

        reason = "skipped" if skipped else _term_reason(last_info, last_terminated, last_truncated)
        record = {
            "episode": ep,
            "reward": ep_reward,
            "length": ep_length,
            "grasped": ep_grasped,
            "success": ep_success,
            "term_reason": reason,
        }
        records.append(record)

        print(
            f"{ep:>4}  {ep_reward:>9.2f}  {ep_length:>6}  "
            f"{'yes' if ep_grasped else 'no':>7}  "
            f"{'yes' if ep_success else 'no':>7}  {reason:<16}"
        )

    print(_TABLE_SEP)
    return records


def print_summary(records: list[dict], model_path: str) -> None:
    rewards = [r["reward"] for r in records]
    lengths = [r["length"] for r in records]
    n = len(records)

    success_rate = sum(r["success"] for r in records) / n
    grasp_rate = sum(r["grasped"] for r in records) / n
    timeout_rate = sum(r["term_reason"] == "timeout" for r in records) / n
    collision_rate = sum(r["term_reason"] == "collision" for r in records) / n
    drop_rate = sum(r["term_reason"] == "drop" for r in records) / n

    print()
    print("=== Evaluation Summary ===")
    print(f"  Model:                {model_path}")
    print(f"  Episodes:             {n}")
    print(f"  Mean return:          {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"  Min / Max return:     {np.min(rewards):.2f} / {np.max(rewards):.2f}")
    print(f"  Mean episode length:  {np.mean(lengths):.1f} steps")
    print(f"  Success rate:         {success_rate * 100:.1f}%")
    print(f"  Grasp rate:           {grasp_rate * 100:.1f}%")
    print(f"  Timeout rate:         {timeout_rate * 100:.1f}%")
    print(f"  Collision rate:       {collision_rate * 100:.1f}%")
    print(f"  Drop rate:            {drop_rate * 100:.1f}%")
    print("==========================")
    print()


def save_csv(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = ["episode", "reward", "length", "grasped", "success", "term_reason"]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    logger.info("Per-episode CSV saved to '%s'.", path)


def _load_model(model_path: str, env: PickAndPlaceEnv) -> SAC:
    # SB3 appends .zip automatically; strip it if the user included it
    clean_path = model_path.rstrip("/")
    if clean_path.endswith(".zip"):
        clean_path = clean_path[:-4]

    logger.info("Loading model from '%s'.", clean_path)
    model = SAC.load(clean_path, env=env)
    logger.info("Model loaded. Device: %s", model.device)
    return model


def scan_and_evaluate(
    scan_dir: str,
    env_cfg: dict,
    n_episodes: int,
    seed: int,
    render: bool,
) -> None:
    """Find every .zip checkpoint in ``scan_dir`` and evaluate each one."""
    pattern = os.path.join(scan_dir, "*.zip")
    checkpoints = sorted(glob.glob(pattern))
    if not checkpoints:
        print(f"No .zip files found in '{scan_dir}'.", file=sys.stderr)
        sys.exit(1)

    print(f"\nFound {len(checkpoints)} checkpoint(s) in '{scan_dir}'.\n")
    all_summaries: list[dict] = []

    for ckpt in checkpoints:
        env = PickAndPlaceEnv(config=env_cfg, render=render)
        model = _load_model(ckpt, env)
        records = evaluate_model(model, env, n_episodes, seed)
        print_summary(records, ckpt)

        rewards = [r["reward"] for r in records]
        all_summaries.append(
            {
                "checkpoint": os.path.basename(ckpt),
                "mean_reward": float(np.mean(rewards)),
                "success_rate": float(np.mean([r["success"] for r in records])),
                "grasp_rate": float(np.mean([r["grasped"] for r in records])),
            }
        )
        env.close()

    # Print comparative table
    print("\n=== Checkpoint Comparison ===")
    print(f"{'Checkpoint':<40}  {'MeanRet':>9}  {'Success%':>8}  {'Grasp%':>7}")
    print("-" * 70)
    for s in all_summaries:
        print(
            f"{s['checkpoint']:<40}  {s['mean_reward']:>9.2f}  "
            f"{s['success_rate'] * 100:>7.1f}%  {s['grasp_rate'] * 100:>6.1f}%"
        )
    print("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved SAC model on the SO-101 pick-and-place task.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "model_path",
        nargs="?",
        default=None,
        help="Path to saved model (.zip or without extension). "
             "Required unless --scan is used.",
    )
    parser.add_argument(
        "--scan",
        metavar="DIR",
        default=None,
        help="Evaluate every .zip checkpoint found in DIR.",
    )
    parser.add_argument(
        "-n", "--n-episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes (default: 10).",
    )
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Open PyBullet GUI (default: --render). Use --no-render for headless.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config YAML (default: config.yaml).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed (default: 0).",
    )
    parser.add_argument(
        "--csv",
        metavar="PATH",
        default=None,
        help="If given, save per-episode results to this CSV file.",
    )
    parser.add_argument(
        "--render-delay",
        type=float,
        default=0.033,
        metavar="SEC",
        help="Sleep between steps when rendering (default: 0.016 s ≈ 60 fps). "
             "Set 0 to run at max speed.",
    )
    parser.add_argument(
        "--goal-env",
        action="store_true",
        default=False,
        help="Use the GoalEnv variant (goal_env_yaw.PickAndPlaceGoalEnv) instead of the "
             "plain env. Required when testing Phase 2 / HER models.",
    )
    parser.add_argument(
        "--env-module",
        default=None,
        metavar="MODULE",
        help="Explicit Python module to import the env class from. "
             "E.g. --env-module environment_goal --env-class PreGraspedGoalEnv",
    )
    parser.add_argument(
        "--env-class",
        default=None,
        metavar="CLASS",
        help="Class name to load from --env-module. Used together with --env-module.",
    )

    args = parser.parse_args()

    if args.model_path is None and args.scan is None:
        parser.error("Provide a model path or use --scan DIR.")

    import importlib

    if args.env_module and args.env_class:
        # Explicit override — e.g. for PreGraspedGoalEnv
        PickAndPlaceEnv = getattr(
            importlib.import_module(args.env_module), args.env_class
        )
        logger.info("Using env: %s.%s", args.env_module, args.env_class)
    else:
        # Derive environment module from config filename:
        # config.yaml → environment, config_yaw.yaml → environment_yaw
        config_stem = os.path.splitext(os.path.basename(args.config))[0]
        env_module_name = config_stem.replace("config", "environment", 1)
        if not env_module_name.startswith("environment"):
            env_module_name = "environment"

        if args.goal_env:
            goal_module_name = env_module_name.replace("environment", "goal_env", 1)
            PickAndPlaceEnv = importlib.import_module(goal_module_name).PickAndPlaceGoalEnv
            logger.info("Using GoalEnv module: %s", goal_module_name)
        else:
            PickAndPlaceEnv = importlib.import_module(env_module_name).PickAndPlaceEnv
            logger.info("Using environment module: %s", env_module_name)

    config = load_config(args.config)
    env_cfg = config.get("env", {})
    set_seed(args.seed)

    # ── Scan mode ────────────────────────────────────────────────────────────
    if args.scan:
        scan_and_evaluate(
            scan_dir=args.scan,
            env_cfg=env_cfg,
            n_episodes=args.n_episodes,
            seed=args.seed,
            render=args.render,
        )
        return

    # ── Single-model mode ────────────────────────────────────────────────────
    render_delay = args.render_delay if args.render else 0.0
    env = PickAndPlaceEnv(config=env_cfg, render=args.render)
    model = _load_model(args.model_path, env)

    records = evaluate_model(
        model, env, args.n_episodes, seed=args.seed, render_delay=render_delay
    )
    print_summary(records, args.model_path)

    if args.csv:
        save_csv(records, args.csv)

    env.close()


if __name__ == "__main__":
    main()
