"""Real SO-101 robot interface for SAC policy deployment.

Wraps LeRobot's ``SO101Follower`` and combines it with the FK solver and
perception pipeline to produce an observation vector that is bit-for-bit
compatible with what the trained SAC policy saw during simulation training.

Observation vector (19-dim float32)
------------------------------------
    [ qt(5), q̇t(5), Δp_obj(3), Δp_goal(3), gt(1), vt(1), ft(1) ]

    qt        Joint positions in **radians** (converted from LeRobot degrees)
    q̇t        Joint velocities in **rad/s** (finite-difference estimate, ±3 clip)
    Δp_obj    obj_pos − ee_pos  in robot-base frame (metres)
    Δp_goal   goal_pos − ee_pos in robot-base frame (metres)
    gt        Gripper closure [0 = fully open, 1 = fully closed]
    vt        Object marker visibility {0.0, 1.0}
    ft        Grasp signal heuristic {0.0, 1.0}  (no force sensors on real arm)

Action vector (6-dim float32)
------------------------------
    [ Δq1, Δq2, Δq3, Δq4, Δq5 (rad),  ug ∈ [0, 1] ]

    Δqᵢ   incremental joint commands from the policy (radians)
    ug    gripper target: 0 = open, 1 = closed

Unit conversions
----------------
LeRobot arm joints   : degrees   (use_degrees=True in SOFollowerConfig)
Policy                : radians
Relationship          : q_rad = (q_real_deg − zero_offset_deg) × (π/180)

Calibration step (required before first deployment)
----------------------------------------------------
1. Move the real arm to the configuration where ALL five joints are at their
   URDF zero position (0 rad each).  In practice this is the position where
   the arm is pointing straight out horizontally with no wrist bend.
2. Read the motor values via keyboard_control.py (obs_units mode).
3. Enter those five values as ``joint_zero_offsets_deg`` in deploy_config.yaml.

If you skip calibration, set all offsets to 0.0 and the arm will still move,
but joint-position observations will be shifted from what the policy expects.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# ── LeRobot path setup ────────────────────────────────────────────────────────
# Adjust if your lerobot installation is elsewhere or installed as a package.
_LEROBOT_SRC = Path(__file__).parent / "lerobot" / "lerobot" / "src"
if str(_LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(_LEROBOT_SRC))

from lerobot.robots.so_follower import SO101Follower  # noqa: E402
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig  # noqa: E402

from real_fkin import FKSolver  # noqa: E402
from real_perception import ArucoPerception  # noqa: E402

# ── Constants ─────────────────────────────────────────────────────────────────
_ARM_JOINTS: list[str] = [
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
]
_N_ARM = len(_ARM_JOINTS)
_RAD2DEG: float = 180.0 / np.pi
_DEG2RAD: float = np.pi / 180.0

# Observation clipping bounds (must match environment.py)
_DELTA_P_LOW = np.array([-0.5, -0.5, -0.2], dtype=np.float32)
_DELTA_P_HIGH = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_GRASP_DIST_THRESHOLD = 0.12   # metres — EE-to-object distance for grasp heuristic


class RealRobotInterface:
    """Hardware interface for the SO-101 arm, producing training-compatible observations.

    Parameters
    ----------
    port : str
        Serial port the robot is connected to (e.g. ``"/dev/ttyACM0"``).
    calib_path : Path
        Path to the robot calibration JSON file
        (e.g. ``~/.cache/huggingface/lerobot/calibration/robots/so_follower/follower_arm.json``).
    fk_solver : FKSolver
        Initialised FK solver (headless PyBullet with SO-101 URDF loaded).
    perception : ArucoPerception
        Initialised perception pipeline (camera + ArUco detector).
    joint_zero_offsets_deg : array-like, shape (5,)
        Real-arm degree reading when each joint is at its URDF 0-radian position.
        Set all to 0.0 if uncalibrated (joint-position obs will be offset but
        the arm will still move correctly).
    max_delta_deg : float
        Per-step safety cap on joint displacement (degrees).  The policy uses
        max_delta_q = 0.10 rad ≈ 5.73°; a cap of 8.6° gives a 50% margin.
    gripper_open_obs : float
        LeRobot ``gripper.pos`` reading when the gripper is fully open.
        Default 100.0 (RANGE_0_100 normalisation, fully open = 100).
    gripper_closed_obs : float
        LeRobot ``gripper.pos`` reading when the gripper is fully closed.
        Default 0.0 (RANGE_0_100 normalisation, fully closed = 0).
    robot_id : str
        LeRobot robot identifier string (must match the calibration file name).
    """

    def __init__(
        self,
        port: str,
        calib_path: Path,
        fk_solver: FKSolver,
        perception: ArucoPerception,
        joint_zero_offsets_deg: list[float] | np.ndarray,
        max_delta_deg: float = 8.6,
        gripper_open_obs: float = 100.0,
        gripper_closed_obs: float = 0.0,
        robot_id: str = "follower_arm",
    ) -> None:
        self._fk = fk_solver
        self._perception = perception
        self._zero_offsets = np.asarray(joint_zero_offsets_deg, dtype=np.float32)
        self._max_delta_deg = float(max_delta_deg)
        self._gripper_open = float(gripper_open_obs)
        self._gripper_closed = float(gripper_closed_obs)

        calib_path = Path(calib_path)
        cfg = SO101FollowerConfig(
            port=port,
            id=robot_id,
            calibration_dir=calib_path.parent,
            use_degrees=True,
            disable_torque_on_disconnect=True,
        )
        self._robot = SO101Follower(cfg)

        # ── Per-step state ────────────────────────────────────────────────
        self._prev_q_rad: Optional[np.ndarray] = None
        self._prev_t: float = 0.0

        # Last-known positions (fall back when perception loses the marker)
        self._last_obj_pos: np.ndarray = np.zeros(3, dtype=np.float32)
        self._last_goal_pos: np.ndarray = np.zeros(3, dtype=np.float32)

    # ── Connection management ─────────────────────────────────────────────────

    def connect(self) -> None:
        """Connect to the robot, auto-accepting calibration prompts."""
        import builtins
        _real_input = builtins.input
        builtins.input = lambda *a, **kw: ""
        try:
            self._robot.connect()
        finally:
            builtins.input = _real_input

    def disconnect(self) -> None:
        """Disconnect from the robot."""
        self._robot.disconnect()

    # ── Unit conversion helpers ───────────────────────────────────────────────

    def _deg_to_rad(self, q_deg: np.ndarray) -> np.ndarray:
        """Convert real-arm degrees to URDF radians using calibrated zero offsets."""
        return (q_deg - self._zero_offsets) * _DEG2RAD

    def _rad_to_deg(self, q_rad: np.ndarray) -> np.ndarray:
        """Convert URDF radians back to real-arm degrees."""
        return q_rad * _RAD2DEG + self._zero_offsets

    def _gripper_to_closure(self, obs_val: float) -> float:
        """Map LeRobot gripper obs value → training closure scalar [0=open, 1=closed]."""
        span = self._gripper_open - self._gripper_closed
        if abs(span) < 1e-6:
            return 0.0
        return float(np.clip((self._gripper_open - obs_val) / span, 0.0, 1.0))

    def _closure_to_gripper(self, ug: float) -> float:
        """Map training gripper command ug ∈ [0,1] → LeRobot gripper obs units."""
        # ug=0 → open (gripper_open_obs), ug=1 → closed (gripper_closed_obs)
        return self._gripper_open + ug * (self._gripper_closed - self._gripper_open)

    # ── Low-level hardware reads ──────────────────────────────────────────────

    def _read_joints(self) -> tuple[np.ndarray, float]:
        """Read current joint state from the robot.

        Returns
        -------
        arm_deg : np.ndarray shape (5,)
            Arm joint positions in degrees (LeRobot units).
        gripper_obs : float
            Gripper motor value in LeRobot RANGE_0_100 units.
        """
        obs = self._robot.get_observation()
        arm_deg = np.array([float(obs[f"{j}.pos"]) for j in _ARM_JOINTS], dtype=np.float32)
        gripper_obs = float(obs["gripper.pos"])
        return arm_deg, gripper_obs

    # ── Observation assembly ──────────────────────────────────────────────────

    def get_observation(self) -> np.ndarray:
        """Assemble the 19-dim observation vector compatible with the trained SAC policy.

        Returns
        -------
        np.ndarray, shape (19,), dtype float32
            [ qt(5), q̇t(5), Δp_obj(3), Δp_goal(3), gt(1), vt(1), ft(1) ]
        """
        t_now = time.perf_counter()
        arm_deg, gripper_obs = self._read_joints()
        q_rad = self._deg_to_rad(arm_deg)

        # ── Joint velocity: finite-difference, zeroed on first call ──────
        dt = (t_now - self._prev_t) if self._prev_t > 0.0 else (1.0 / 60.0)
        qdot = (
            np.clip((q_rad - self._prev_q_rad) / dt, -3.0, 3.0)
            if self._prev_q_rad is not None
            else np.zeros(_N_ARM, dtype=np.float32)
        )
        self._prev_q_rad = q_rad.copy()
        self._prev_t = t_now

        # ── End-effector position via FK ──────────────────────────────────
        ee_pos = self._fk.get_ee_position(q_rad)

        # ── Object and goal positions from perception ─────────────────────
        perc = self._perception.get()

        if perc.obj_pos is not None:
            self._last_obj_pos = perc.obj_pos.astype(np.float32)
        if perc.goal_pos is not None:
            self._last_goal_pos = perc.goal_pos.astype(np.float32)

        obj_pos = self._last_obj_pos
        goal_pos = self._last_goal_pos

        # ── Relative displacements (clipped to observation bounds) ────────
        delta_p_obj = np.clip(obj_pos - ee_pos, _DELTA_P_LOW, _DELTA_P_HIGH).astype(np.float32)
        delta_p_goal = np.clip(goal_pos - ee_pos, _DELTA_P_LOW, _DELTA_P_HIGH).astype(np.float32)

        # ── Gripper closure scalar ────────────────────────────────────────
        gt = np.array([self._gripper_to_closure(gripper_obs)], dtype=np.float32)

        # ── Visibility flag ───────────────────────────────────────────────
        vt = np.array([1.0 if perc.obj_visible else 0.0], dtype=np.float32)

        # ── Grasp signal heuristic ────────────────────────────────────────
        # The sim uses a physics-based contact signal.  Without force sensors
        # we approximate: gripper >50% closed AND EE within 12 cm of object.
        dist_ee_obj = float(np.linalg.norm(ee_pos - obj_pos))
        ft = np.array(
            [1.0 if (float(gt[0]) > 0.5 and dist_ee_obj < _GRASP_DIST_THRESHOLD) else 0.0],
            dtype=np.float32,
        )

        return np.concatenate([q_rad, qdot, delta_p_obj, delta_p_goal, gt, vt, ft]).astype(
            np.float32
        )

    # ── Action execution ──────────────────────────────────────────────────────

    def execute_action(self, action: np.ndarray, dry_run: bool = False) -> dict:
        """Apply a 6-dim SAC action to the physical robot.

        Parameters
        ----------
        action : np.ndarray, shape (6,)
            [ Δq1, Δq2, Δq3, Δq4, Δq5 (rad),  ug ∈ [0, 1] ]
        dry_run : bool
            If True, compute the target positions but do NOT send them to the
            robot.  Useful for a first-pass sanity check.

        Returns
        -------
        dict
            The action dict actually sent (or that would be sent in dry-run mode),
            keyed by ``"{joint}.pos"``.

        Steps
        -----
        1. Read current arm positions (degrees).
        2. Convert to radians; add Δq; clamp to URDF joint limits.
        3. Convert back to degrees.
        4. Apply per-joint safety cap (``max_delta_deg``).
        5. Map gripper command ug → motor target value.
        6. Send absolute positions via ``robot.send_action``.
        """
        arm_deg, _ = self._read_joints()
        current_rad = self._deg_to_rad(arm_deg).astype(np.float64)

        delta_q = np.clip(action[:5], -0.2, 0.2).astype(np.float64)  # loose pre-clip
        ug = float(np.clip(action[5], 0.0, 1.0))

        # ── Target in radians, clamped to URDF joint limits ───────────────
        target_rad = current_rad + delta_q
        for i, (lo, hi) in enumerate(self._fk.joint_limits):
            target_rad[i] = np.clip(target_rad[i], lo, hi)

        # ── Convert to degrees ────────────────────────────────────────────
        target_deg = self._rad_to_deg(target_rad)

        # ── Safety cap: limit per-step displacement ───────────────────────
        for i in range(_N_ARM):
            delta = target_deg[i] - arm_deg[i]
            if abs(delta) > self._max_delta_deg:
                target_deg[i] = arm_deg[i] + np.sign(delta) * self._max_delta_deg

        # ── Gripper target ────────────────────────────────────────────────
        gripper_target = self._closure_to_gripper(ug)

        # ── Build and send action dict ────────────────────────────────────
        action_dict = {f"{j}.pos": float(target_deg[i]) for i, j in enumerate(_ARM_JOINTS)}
        action_dict["gripper.pos"] = float(gripper_target)

        if not dry_run:
            self._robot.send_action(action_dict)

        return action_dict

    # ── Convenience ───────────────────────────────────────────────────────────

    def get_current_q_rad(self) -> np.ndarray:
        """Return the current arm joint positions in radians."""
        arm_deg, _ = self._read_joints()
        return self._deg_to_rad(arm_deg)
