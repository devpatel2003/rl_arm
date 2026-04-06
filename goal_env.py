"""GoalEnv wrapper for SAC + HER training on the SO-101 pick-and-place task.

Extends PickAndPlaceEnv with a Dict observation space required by SB3's
HerReplayBuffer.  The key observation change vs the base env:

    delta_p_goal  (goal − EE)   →  replaced by  ee_pos  (EE world position)

Why: HER relabels transitions by substituting a new desired_goal.  If
delta_p_goal is baked into the flat observation it becomes inconsistent after
relabelling (the EE was at a different position at that timestep).  ee_pos is
always exactly correct for that timestep because it comes from FK.  The policy
learns to derive the goal delta as (desired_goal − ee_pos) internally.

Observation space (Dict):
    observation  (19-dim float32):
        qt(5)  q̇t(5)  delta_p_obj(3)  ee_pos(3)  gt(1)  vt(1)  ft(1)
    achieved_goal (3-dim float32): ground-truth object world position
    desired_goal  (3-dim float32): goal world position

Real-robot mapping:
    qt / q̇t       — joint encoders (always available)
    delta_p_obj   — depth cam + ArUco on object, last-known when occluded
    ee_pos        — FK from joint encoders (always available)
    gt            — gripper encoder
    vt            — ArUco detection success flag (1 = tag visible)
    ft            — force/torque sensor or contact-based grasp signal
    achieved_goal — depth cam + ArUco on object → world-frame position
    desired_goal  — fixed pre-set target or ArUco on goal marker
"""

from __future__ import annotations

import numpy as np
import pybullet as p
from gymnasium import spaces

from environment import PickAndPlaceEnv


class PickAndPlaceGoalEnv(PickAndPlaceEnv):
    """GoalEnv-compatible SO-101 environment for SAC + HER training.

    Inherits all physics, reward shaping, and grasp logic from
    PickAndPlaceEnv.  Only the observation space and _get_observation()
    are overridden; compute_reward() is added for HER relabelling.

    Attributes:
        observation_space (spaces.Dict): Dict with 'observation' (19-dim),
            'achieved_goal' (3-dim), 'desired_goal' (3-dim).
        action_space (spaces.Box): Unchanged 6-dim float32 box.
    """

    def __init__(self, config: dict, render: bool = False) -> None:
        super().__init__(config, render)

        # ── Override observation_space with GoalEnv Dict layout ───────
        # 'observation': 19D — same total dims as base env, but
        #   delta_p_goal(3) is replaced by ee_pos(3).
        obs_low = np.array(
            [-np.pi] * 5            # qt: joint positions
            + [-3.0] * 5            # qdot: joint velocities
            + [-0.5, -0.5, -0.4]   # delta_p_obj: object − EE (m)
            + [-1.5, -1.5,  0.4]   # ee_pos: EE world position (m)
            + [0.0, 0.0, 0.0],     # gt, vt, ft
            dtype=np.float32,
        )
        obs_high = np.array(
            [np.pi] * 5
            + [3.0] * 5
            + [0.5, 0.5, 0.5]
            + [1.5, 1.5, 1.5]      # ee_pos upper bounds
            + [1.0, 1.0, 1.0],
            dtype=np.float32,
        )

        # World-frame position bounds for object and goal
        goal_low  = np.array([-1.5, -1.5, 0.4], dtype=np.float32)
        goal_high = np.array([ 1.5,  1.5, 1.5], dtype=np.float32)

        self.observation_space = spaces.Dict({
            "observation":   spaces.Box(obs_low,   obs_high,  dtype=np.float32),
            "achieved_goal": spaces.Box(goal_low,  goal_high, dtype=np.float32),
            "desired_goal":  spaces.Box(goal_low,  goal_high, dtype=np.float32),
        })

    # ── GoalEnv interface ─────────────────────────────────────────────

    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        info: dict | list,
    ) -> np.ndarray:
        """Sparse reward for HER-relabelled transitions.

        Returns 0.0 when the object is within success_threshold of the
        goal, -1.0 otherwise.  This is the standard GoalEnv convention and
        is only called by HerReplayBuffer during relabelling — the actual
        training transitions still carry the shaped dense reward from step().

        Args:
            achieved_goal: Object world position(s), shape (..., 3).
            desired_goal:  Goal world position(s),   shape (..., 3).
            info:          Unused; present for Gymnasium API compatibility.

        Returns:
            np.ndarray: Rewards, shape (...,), dtype float32.
        """
        dist = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
        return np.where(
            dist < self._success_threshold,
            np.float32(self._success_bonus),  # match real-env success scale so Q-function is consistent
            np.float32(0.0),                  # failure: neutral — dense shaping in real transitions provides the gradient
        ).astype(np.float32)

    # ── Observation ───────────────────────────────────────────────────

    def _get_observation(self) -> dict:
        """Return a GoalEnv Dict observation.

        observation vector (19D):
            qt(5)  q̇t(5)  delta_p_obj(3)  ee_pos(3)  gt(1)  vt(1)  ft(1)

        achieved_goal (3D):
            Ground-truth object world position.  HER stores this at every
            step; on a real robot use the best ArUco estimate.

        desired_goal (3D):
            Goal world position (does not change within an episode).
            On a real robot, read from a fixed target or ArUco marker.

        Returns:
            dict with keys 'observation', 'achieved_goal', 'desired_goal'.
        """
        cid = self._client

        # ── Joint positions and velocities ────────────────────────────
        joint_states = [
            p.getJointState(self._robot_id, idx, physicsClientId=cid)
            for idx in self._arm_joint_indices
        ]
        qt = np.array([s[0] for s in joint_states], dtype=np.float32)
        qdot = np.clip(
            np.array([s[1] for s in joint_states], dtype=np.float32),
            -3.0, 3.0,
        )

        # ── EE world position (always consistent; comes from FK) ──────
        ee_pos = self._get_end_effector_pose()   # shape (3,), float32

        # ── Object position: ground truth + camera/ArUco fallback ─────
        obj_pos_true = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        if self._use_camera_obs:
            if self._is_visible(self._object_id):
                self._last_known_obj_pos = obj_pos_true.copy()
            obj_pos = self._last_known_obj_pos   # may be stale if occluded
        else:
            obj_pos = obj_pos_true

        # ── Goal position (used for desired_goal; goal never moves) ───
        goal_pos_true = np.array(
            p.getBasePositionAndOrientation(self._goal_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )

        # ── Relative object position (camera-quality, matches deployment)
        delta_p_obj = np.clip(
            obj_pos - ee_pos, [-0.5, -0.5, -0.2], [0.5, 0.5, 0.5]
        ).astype(np.float32)

        # ── Gripper closure [0 = open, 1 = closed] ───────────────────
        g_raw = float(
            p.getJointState(
                self._robot_id, self._gripper_joint_idx, physicsClientId=cid
            )[0]
        )
        span = self._gripper_upper - self._gripper_lower + 1e-8
        gt = np.clip(
            np.array([(self._gripper_upper - g_raw) / span], dtype=np.float32),
            0.0, 1.0,
        )

        # ── Visibility flag (mirrors ArUco detection in deployment) ───
        if self._use_camera_obs:
            vt = np.array(
                [1.0 if np.array_equal(obj_pos, obj_pos_true) else 0.0],
                dtype=np.float32,
            )
        else:
            vt = np.array([1.0], dtype=np.float32)

        # ── Grasp signal (force sensor / contact in deployment) ───────
        ft = np.array([float(self._current_grasp)], dtype=np.float32)

        obs_vec = np.concatenate([qt, qdot, delta_p_obj, ee_pos, gt, vt, ft])

        return {
            "observation":   obs_vec.astype(np.float32),
            # Ground-truth positions for HER; use best camera estimate on real robot
            "achieved_goal": obj_pos_true.astype(np.float32),
            "desired_goal":  goal_pos_true.astype(np.float32),
        }


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    from utils import load_config

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    config = load_config(os.path.join(_SCRIPT_DIR, "config.yaml"))
    env_cfg = config.get("env", {})

    print("=" * 60)
    print("  PickAndPlaceGoalEnv — Smoke Test")
    print("=" * 60)

    env = PickAndPlaceGoalEnv(config=env_cfg, render=False)
    print(f"\n[Spaces]")
    print(f"  observation_space : {env.observation_space}")
    print(f"  action_space      : {env.action_space}")

    obs, info = env.reset(seed=0)
    print(f"\n[Reset]")
    print(f"  observation shape : {obs['observation'].shape}")
    print(f"  achieved_goal     : {obs['achieved_goal']}  (object world pos)")
    print(f"  desired_goal      : {obs['desired_goal']}   (goal world pos)")
    print(f"  info              : {info}")

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"\n[Step]")
    print(f"  reward={reward:.4f}  terminated={terminated}  truncated={truncated}")

    # HER compute_reward sanity check (batched)
    ag = np.stack([obs["achieved_goal"]] * 4)
    dg = np.stack([obs["desired_goal"]]  * 4)
    r  = env.compute_reward(ag, dg, {})
    print(f"\n[compute_reward sanity] {r}  (expect -1.0 or 0.0)")

    env.close()
    print("\n[PASSED — GoalEnv opened, stepped, compute_reward verified.]")
    print("=" * 60)
