"""SAC policy deployment on the physical SO-101 arm.

Loads a trained SAC model, connects to the real robot and RealSense camera,
then runs closed-loop control episodes at the configured frequency.

Usage
-----
    # Default model, 5 episodes, debug overlay window:
    python real_deploy.py --debug-vis

    # Specify model and episode count:
    python real_deploy.py --model sac_results/SAC_20_goated/final_model -n 3

    # Dry-run: compute actions without moving the arm (safe first test):
    python real_deploy.py --dry-run -n 1

    # Full options:
    python real_deploy.py --help

Episode lifecycle
-----------------
1. Camera must see the base ArUco marker to establish the coordinate frame.
2. Camera must see the object and goal markers before the episode starts.
3. The policy runs at the configured Hz until max_steps is reached or the
   user presses Ctrl-C.
4. A soft success heuristic (object within success_threshold of goal) is
   reported but does NOT terminate the episode automatically — the arm
   continues to hold.  Press Ctrl-C to end an episode early.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml
from stable_baselines3 import SAC

from real_fkin import FKSolver
from real_perception import ArucoPerception, RealSenseCamera, build_T_robot_marker
from real_robot import RealRobotInterface

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────────
_DEFAULT_CONFIG = "deploy_config.yaml"
_DEFAULT_MODEL = "sac_results/SAC_20_goated/final_model"


# ── Config helpers ────────────────────────────────────────────────────────────

def load_deploy_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _get(cfg: dict, *keys, default=None):
    """Nested dict accessor with a default."""
    node = cfg
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(
    robot: RealRobotInterface,
    model: SAC,
    max_steps: int,
    hz: float,
    success_threshold: float,
    debug_vis: bool,
    dry_run: bool,
    episode_idx: int,
) -> dict:
    """Run one deployment episode.

    Parameters
    ----------
    robot : RealRobotInterface
    model : SAC
        Loaded stable-baselines3 SAC model.
    max_steps : int
    hz : float
        Target control frequency.
    success_threshold : float
        Object-to-goal distance (metres) considered a success.
    debug_vis : bool
        Show OpenCV window with camera + ArUco overlays.
    dry_run : bool
        Compute actions but do not send them to the hardware.
    episode_idx : int

    Returns
    -------
    dict with keys: episode, steps, success, mean_step_ms
    """
    dt_target = 1.0 / hz
    step_times: list[float] = []

    logger.info("═" * 60)
    logger.info("Episode %d  |  max_steps=%d  hz=%.0f  dry_run=%s",
                episode_idx, max_steps, hz, dry_run)
    logger.info("═" * 60)

    obs = robot.get_observation()
    success = False

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()

        # ── Policy inference ──────────────────────────────────────────────
        action, _ = model.predict(obs, deterministic=True)

        # ── Execute on hardware ───────────────────────────────────────────
        sent = robot.execute_action(action, dry_run=dry_run)

        # ── Next observation ──────────────────────────────────────────────
        obs = robot.get_observation()

        # ── Debug window ──────────────────────────────────────────────────
        if debug_vis:
            # Perception already captured the frame; re-trigger to get the
            # annotated overlay (only costs one extra grab).
            result = robot._perception.get()
            if result.debug_frame is not None:
                status = (
                    f"Ep{episode_idx} step{step}  "
                    f"obj_vis={result.obj_visible}  goal_vis={result.goal_visible}  "
                    f"base_vis={result.base_visible}"
                )
                cv2.putText(result.debug_frame, status, (8, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
                cv2.imshow("deploy — ArUco overlay", result.debug_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("User pressed 'q' — stopping episode.")
                    break

        # ── Soft success heuristic ────────────────────────────────────────
        # Δp_goal is indices [13:16] in the 19-dim obs vector.
        dist_obj_goal = float(np.linalg.norm(obs[13:16]))
        if dist_obj_goal < success_threshold:
            logger.info("  ✓ Success heuristic triggered at step %d  "
                        "(dist_obj_goal=%.3f m)", step, dist_obj_goal)
            success = True

        # ── Step timing ───────────────────────────────────────────────────
        elapsed = time.perf_counter() - t0
        step_times.append(elapsed * 1e3)
        remaining = dt_target - elapsed
        if remaining > 0.0:
            time.sleep(remaining)

        # ── Periodic status ───────────────────────────────────────────────
        if step % 50 == 0:
            logger.info(
                "  step %4d / %d  |  Δp_obj=[%.3f %.3f %.3f]  gt=%.2f  "
                "step_ms=%.1f",
                step, max_steps,
                obs[10], obs[11], obs[12],   # Δp_obj
                obs[16],                      # gt
                elapsed * 1e3,
            )

    mean_ms = float(np.mean(step_times)) if step_times else 0.0
    logger.info(
        "Episode %d done  |  steps=%d  success=%s  mean_step_ms=%.1f",
        episode_idx, step, success, mean_ms,
    )
    return {
        "episode": episode_idx,
        "steps": step,
        "success": success,
        "mean_step_ms": mean_ms,
    }


# ── Startup checks ────────────────────────────────────────────────────────────

def wait_for_base_marker(
    robot: RealRobotInterface,
    timeout_s: float = 10.0,
) -> bool:
    """Block until the base ArUco marker is detected.  Returns True on success."""
    logger.info("Waiting for base ArUco marker (timeout %.0f s)…", timeout_s)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if robot._perception.has_transform:
            logger.info("  Base marker found — coordinate frame established.")
            return True
        robot._perception.get()   # keep capturing frames
        time.sleep(0.05)
    logger.error("Base marker NOT detected within %.0f s.  Check marker ID and lighting.", timeout_s)
    return False


def wait_for_object_and_goal(
    robot: RealRobotInterface,
    timeout_s: float = 10.0,
) -> bool:
    """Block until both object and goal markers have been seen at least once."""
    logger.info("Waiting for object and goal markers (timeout %.0f s)…", timeout_s)
    t0 = time.perf_counter()
    seen_obj = False
    seen_goal = False
    while time.perf_counter() - t0 < timeout_s:
        result = robot._perception.get()
        seen_obj = seen_obj or result.obj_visible
        seen_goal = seen_goal or result.goal_visible
        if seen_obj and seen_goal:
            logger.info("  Object and goal markers both found.")
            return True
        missing = []
        if not seen_obj:
            missing.append("object")
        if not seen_goal:
            missing.append("goal")
        logger.debug("  Still waiting for: %s", ", ".join(missing))
        time.sleep(0.1)
    logger.error("Could not see all markers.  seen_obj=%s  seen_goal=%s", seen_obj, seen_goal)
    return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deploy a trained SAC model on the physical SO-101 arm.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", default=_DEFAULT_CONFIG,
        help=f"Path to deploy_config.yaml (default: {_DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--model", default=None,
        help=(
            f"Path to .zip model (without extension). "
            f"Overrides deploy.model_path in config. "
            f"Default: {_DEFAULT_MODEL}"
        ),
    )
    parser.add_argument(
        "-n", "--n-episodes", type=int, default=None,
        help="Number of episodes to run. Overrides deploy.n_episodes in config.",
    )
    parser.add_argument(
        "--debug-vis", action="store_true",
        help="Show OpenCV window with ArUco overlay.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Compute actions without sending them to the robot.",
    )
    parser.add_argument(
        "--hz", type=float, default=None,
        help="Control frequency (Hz). Overrides deploy.hz in config.",
    )
    args = parser.parse_args()

    # ── Load config ───────────────────────────────────────────────────────
    cfg = load_deploy_config(args.config)
    deploy_cfg = cfg.get("deploy", {})
    robot_cfg = cfg.get("robot", {})
    camera_cfg = cfg.get("camera", {})
    aruco_cfg = cfg.get("aruco", {})
    perception_cfg = cfg.get("perception", {})

    model_path: str = args.model or deploy_cfg.get("model_path", _DEFAULT_MODEL)
    n_episodes: int = args.n_episodes or deploy_cfg.get("n_episodes", 5)
    hz: float = args.hz or float(deploy_cfg.get("hz", 60.0))
    max_steps: int = int(deploy_cfg.get("max_steps", 1000))
    success_threshold: float = float(deploy_cfg.get("success_threshold", 0.05))
    debug_vis: bool = args.debug_vis or bool(deploy_cfg.get("debug_vis", False))

    # ── Build systems ─────────────────────────────────────────────────────
    logger.info("Loading FK solver…")
    urdf_path: str = cfg.get("urdf_path", "so_arm101.urdf")
    fk = FKSolver(urdf_path)
    logger.info("  FK solver ready.  URDF: %s", urdf_path)

    logger.info("Connecting to RealSense camera…")
    cam = RealSenseCamera(
        width=int(camera_cfg.get("width", 640)),
        height=int(camera_cfg.get("height", 480)),
        fps=int(camera_cfg.get("fps", 30)),
    )
    logger.info("  Camera ready.  K=\n%s", cam.K)

    logger.info("Building ArUco perception pipeline…")
    T_robot_marker = build_T_robot_marker(
        marker_pos_in_robot=aruco_cfg.get("base_marker_pos_in_robot", [0.0, 0.0, 0.0]),
        marker_rpy_in_robot=aruco_cfg.get("base_marker_rpy_in_robot", [0.0, 0.0, 0.0]),
    )
    perception = ArucoPerception(
        camera=cam,
        base_id=int(aruco_cfg.get("base_id", 0)),
        obj_id=int(aruco_cfg.get("obj_id", 1)),
        goal_id=int(aruco_cfg.get("goal_id", 2)),
        T_robot_marker=T_robot_marker,
        marker_size_m=float(aruco_cfg.get("marker_size_m", 0.05)),
        debug_vis=debug_vis,
    )
    logger.info("  ArUco perception ready.  IDs: base=%d obj=%d goal=%d",
                aruco_cfg.get("base_id", 0), aruco_cfg.get("obj_id", 1),
                aruco_cfg.get("goal_id", 2))

    logger.info("Building robot interface…")
    robot = RealRobotInterface(
        port=robot_cfg.get("port", "/dev/ttyACM0"),
        calib_path=Path(robot_cfg.get("calib_path",
            "~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower_arm.json"
        )).expanduser(),
        fk_solver=fk,
        perception=perception,
        joint_zero_offsets_deg=robot_cfg.get("joint_zero_offsets_deg", [0.0] * 5),
        max_delta_deg=float(robot_cfg.get("max_delta_deg", 8.6)),
        gripper_open_obs=float(robot_cfg.get("gripper_open_obs", 100.0)),
        gripper_closed_obs=float(robot_cfg.get("gripper_closed_obs", 0.0)),
    )

    if args.dry_run:
        logger.info("DRY-RUN mode — actions will NOT be sent to the robot.")

    logger.info("Connecting to robot on %s…", robot_cfg.get("port", "/dev/ttyACM0"))
    robot.connect()
    logger.info("  Robot connected.")

    # ── Load SAC model ────────────────────────────────────────────────────
    model_path_clean = model_path.rstrip("/")
    if model_path_clean.endswith(".zip"):
        model_path_clean = model_path_clean[:-4]
    logger.info("Loading SAC model from '%s'…", model_path_clean)
    model = SAC.load(model_path_clean)
    logger.info("  Model loaded on device: %s", model.device)

    # ── Wait for coordinate frame ─────────────────────────────────────────
    if not wait_for_base_marker(robot, timeout_s=float(perception_cfg.get("base_marker_timeout_s", 10.0))):
        logger.error("Aborting — base marker required to establish coordinate frame.")
        robot.disconnect()
        cam.stop()
        fk.close()
        sys.exit(1)

    # ── Run episodes ──────────────────────────────────────────────────────
    results: list[dict] = []
    try:
        for ep in range(1, n_episodes + 1):
            # Wait for object and goal before each episode
            if not wait_for_object_and_goal(
                robot,
                timeout_s=float(perception_cfg.get("object_marker_timeout_s", 10.0)),
            ):
                logger.warning("Skipping episode %d — markers not found.", ep)
                continue

            result = run_episode(
                robot=robot,
                model=model,
                max_steps=max_steps,
                hz=hz,
                success_threshold=success_threshold,
                debug_vis=debug_vis,
                dry_run=args.dry_run,
                episode_idx=ep,
            )
            results.append(result)

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        robot.disconnect()
        cam.stop()
        fk.close()
        if debug_vis:
            cv2.destroyAllWindows()

    # ── Summary ───────────────────────────────────────────────────────────
    if results:
        n = len(results)
        success_rate = sum(r["success"] for r in results) / n
        mean_ms = float(np.mean([r["mean_step_ms"] for r in results]))
        print()
        print("=" * 50)
        print("  Deployment summary")
        print(f"  Episodes run      : {n}")
        print(f"  Success rate      : {success_rate * 100:.1f}%")
        print(f"  Mean step latency : {mean_ms:.1f} ms")
        print("=" * 50)


if __name__ == "__main__":
    main()
