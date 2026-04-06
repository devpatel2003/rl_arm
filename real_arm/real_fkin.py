"""Forward kinematics solver for the SO-101 using a headless PyBullet client.

Loads the SO-101 URDF once in DIRECT (no GUI) mode and reuses the same physics
client for the lifetime of the solver.  Calling ``get_ee_position`` simply sets
joint states and reads the EE link position — no simulation stepping required,
so each call costs ~0.3 ms.

Coordinate frame
----------------
The URDF base is fixed at the origin with yaw = π/2 (arm faces +Y), matching
the orientation used during simulation training.  FK results are therefore in
the robot-base frame:

    origin : URDF world-link centre (physical bolt plate of the arm)
    +Y     : forward  (into the workspace)
    +X     : right    (when facing the robot from the front)
    +Z     : up

This is the same relative frame used to express Δp_obj and Δp_goal in the
training observations, so no further rotation is needed.
"""

from __future__ import annotations

import numpy as np
import pybullet as p
import pybullet_data

# ── URDF joint / link names ───────────────────────────────────────────────────
_ARM_JOINT_NAMES: list[str] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
_EE_LINK_NAME: str = "gripper_frame_link"

# Must match the simulation's robot_base_orn (yaw = π/2 → arm faces +Y)
_BASE_ORN_RPY: tuple[float, float, float] = (0.0, 0.0, np.pi / 2)


class FKSolver:
    """Headless forward-kinematics solver for the SO-101 arm.

    Parameters
    ----------
    urdf_path : str
        Path to ``so_arm101.urdf`` — the same file used for simulation
        training so that joint axes and link geometry are identical.
    """

    def __init__(self, urdf_path: str) -> None:
        self._cid: int = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self._cid)

        self._robot_id: int = p.loadURDF(
            urdf_path,
            basePosition=[0.0, 0.0, 0.0],
            baseOrientation=p.getQuaternionFromEuler(list(_BASE_ORN_RPY)),
            useFixedBase=True,
            physicsClientId=self._cid,
        )

        self._arm_indices: list[int]
        self._ee_link_idx: int
        self._arm_indices, self._ee_link_idx = self._discover_joints()
        self._joint_limits: list[tuple[float, float]] = self._discover_limits()

    # ── Setup helpers ─────────────────────────────────────────────────────────

    def _discover_joints(self) -> tuple[list[int], int]:
        """Scan URDF joints and collect arm-joint indices + EE link index."""
        n = p.getNumJoints(self._robot_id, physicsClientId=self._cid)
        arm_map: dict[str, int] = {}
        ee_idx = -1

        for i in range(n):
            info = p.getJointInfo(self._robot_id, i, physicsClientId=self._cid)
            joint_name: str = info[1].decode()
            link_name: str = info[12].decode()

            if joint_name in _ARM_JOINT_NAMES:
                arm_map[joint_name] = i
            if link_name == _EE_LINK_NAME:
                ee_idx = i

        missing = set(_ARM_JOINT_NAMES) - set(arm_map)
        if missing:
            raise RuntimeError(f"FKSolver: missing arm joints in URDF: {missing}")
        if ee_idx < 0:
            raise RuntimeError(f"FKSolver: EE link '{_EE_LINK_NAME}' not found in URDF.")

        return [arm_map[j] for j in _ARM_JOINT_NAMES], ee_idx

    def _discover_limits(self) -> list[tuple[float, float]]:
        """Read URDF lower/upper position limits for each arm joint (radians)."""
        limits = []
        for idx in self._arm_indices:
            info = p.getJointInfo(self._robot_id, idx, physicsClientId=self._cid)
            limits.append((float(info[8]), float(info[9])))
        return limits

    # ── Public API ────────────────────────────────────────────────────────────

    def get_ee_position(self, q_rad: np.ndarray) -> np.ndarray:
        """Return the EE position in robot-base frame for the given joint angles.

        Parameters
        ----------
        q_rad : np.ndarray, shape (5,)
            Joint angles in radians in proximal-to-distal order:
            [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll].

        Returns
        -------
        np.ndarray, shape (3,), dtype float32
            EE position [x, y, z] in the robot-base frame.
        """
        for i, idx in enumerate(self._arm_indices):
            p.resetJointState(
                self._robot_id, idx, float(q_rad[i]), physicsClientId=self._cid
            )
        state = p.getLinkState(
            self._robot_id,
            self._ee_link_idx,
            computeForwardKinematics=True,
            physicsClientId=self._cid,
        )
        # state[4] = world-frame link position (= robot-base frame since base at origin)
        return np.array(state[4], dtype=np.float32)

    @property
    def joint_limits(self) -> list[tuple[float, float]]:
        """URDF joint limits [(lower_rad, upper_rad)] in proximal-to-distal order."""
        return self._joint_limits

    def close(self) -> None:
        """Disconnect the headless PyBullet client."""
        p.disconnect(self._cid)
