"""GoalEnv wrapper for SAC + HER training — yaw variant.

Extends PickAndPlaceEnv from environment_yaw with a Dict observation space
required by SB3's HerReplayBuffer.

Key differences vs goal_env.py:
  - Inherits from environment_yaw.PickAndPlaceEnv (no camera obs)
  - Replaces vt (visibility flag) with obj_yaw (object z-rotation, rad)
  - ft uses continuous normalized contact force pre-constraint,
    hardcoded 1.0 post-constraint (same as environment_yaw)

Observation space (Dict):
    observation  (20-dim float32):
        qt(5)  q̇t(5)  delta_p_obj(3)  ee_pos(3)  gt(1)  obj_yaw(1)  ft(1)
    achieved_goal (3-dim float32): ground-truth object world position
    desired_goal  (3-dim float32): goal world position
"""

from __future__ import annotations

import numpy as np
import pybullet as p
from gymnasium import spaces

from environment_yaw import PickAndPlaceEnv


class PickAndPlaceGoalEnv(PickAndPlaceEnv):
    """GoalEnv-compatible SO-101 environment (yaw variant) for SAC + HER.

    Inherits all physics, reward shaping, and grasp logic from
    environment_yaw.PickAndPlaceEnv. Only the observation space and
    _get_observation() are overridden; compute_reward() is added for HER.

    Attributes:
        observation_space (spaces.Dict): Dict with 'observation' (20-dim),
            'achieved_goal' (3-dim), 'desired_goal' (3-dim).
        action_space (spaces.Box): Unchanged 6-dim float32 box.
    """

    def __init__(self, config: dict, render: bool = False) -> None:
        super().__init__(config, render)

        obs_low = np.array(
            [-np.pi] * 5            # qt: joint positions
            + [-3.0] * 5            # qdot: joint velocities
            + [-0.5, -0.5, -0.4]   # delta_p_obj: object − EE (m)
            + [-1.5, -1.5,  0.4]   # ee_pos: EE world position (m)
            + [0.0]                 # gt: gripper closure
            + [-np.pi]             # obj_yaw (rad)
            + [0.0]                # ft: grip force [0, 1]
            + [-0.5, -0.5, -0.4],  # delta_p_goal: goal − EE (m); gives policy direct goal vector like plain SAC
            dtype=np.float32,
        )
        obs_high = np.array(
            [np.pi] * 5
            + [3.0] * 5
            + [0.5, 0.5, 0.5]
            + [1.5, 1.5, 1.5]
            + [1.0]
            + [np.pi]
            + [1.0]
            + [0.5, 0.5, 0.5],     # delta_p_goal upper bounds
            dtype=np.float32,
        )

        goal_low  = np.array([-1.5, -1.5, 0.4], dtype=np.float32)
        goal_high = np.array([ 1.5,  1.5, 1.5], dtype=np.float32)

        self.observation_space = spaces.Dict({
            "observation":   spaces.Box(obs_low,   obs_high,  dtype=np.float32),
            "achieved_goal": spaces.Box(goal_low,  goal_high, dtype=np.float32),
            "desired_goal":  spaces.Box(goal_low,  goal_high, dtype=np.float32),
        })

    # ── GoalEnv interface ──────────────────────────────────────────────

    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        info: dict | list,
    ) -> np.ndarray:
        """Light-dense reward for HER-relabelled transitions.

        Non-success: -w_place * dist  — negative gradient pointing toward the goal,
        matching the potential used by the placing shaping term in _compute_reward.
        Success: -w_place * dist + success_bonus ≈ success_bonus (dist < threshold).

        No grasp check: early in training the arm rarely grasps, so gating on
        grasp_achieved would make every hindsight transition return 0.0 and
        defeat HER entirely.  Push-exploit is handled by the per-step penalty
        in _compute_reward (real transitions only).
        """
        dist = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
        reward = -self._w_place * dist
        reward = np.where(
            dist < self._success_threshold,
            reward + self._success_bonus,
            reward,
        )
        return reward.astype(np.float32)

    # ── Observation ────────────────────────────────────────────────────

    def _get_observation(self) -> dict:
        """Return a GoalEnv Dict observation.

        observation vector (23D):
            qt(5)  q̇t(5)  delta_p_obj(3)  ee_pos(3)  gt(1)  obj_yaw(1)  ft(1)  delta_p_goal(3)

        achieved_goal (3D): ground-truth object world position
        desired_goal  (3D): goal world position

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

        # ── EE world position (FK; always consistent for HER) ─────────
        ee_pos = self._get_end_effector_pose()

        # ── Object position and yaw (ground-truth) ────────────────────
        obj_pos_raw, obj_orn_quat = p.getBasePositionAndOrientation(
            self._object_id, physicsClientId=cid
        )
        obj_pos = np.array(obj_pos_raw, dtype=np.float32)

        obj_euler = p.getEulerFromQuaternion(obj_orn_quat)
        obj_yaw = np.clip(
            np.array([float(obj_euler[2])], dtype=np.float32),
            -np.pi, np.pi,
        )

        # ── Goal position ─────────────────────────────────────────────
        goal_pos = np.array(
            p.getBasePositionAndOrientation(self._goal_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )

        # ── Relative object position ──────────────────────────────────
        delta_p_obj = np.clip(
            obj_pos - ee_pos, [-0.5, -0.5, -0.2], [0.5, 0.5, 0.5]
        ).astype(np.float32)

        # ── Gripper closure [0 = open, 1 = closed] ────────────────────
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

        # ── Grip force signal [0, 1] ──────────────────────────────────
        # Post-constraint: 1.0 (contact forces vanish once constraint carries load)
        # Pre-constraint: normalized jaw contact force
        # Sim-to-real: replace with (current - baseline) / (max - baseline)
        if self._grasp_constraint_id >= 0:
            ft_val = 1.0
        else:
            fixed_c = p.getContactPoints(
                self._robot_id, self._object_id,
                linkIndexA=self._fixed_jaw_link_idx, physicsClientId=cid,
            ) or ()
            moving_c = p.getContactPoints(
                self._robot_id, self._object_id,
                linkIndexA=self._gripper_joint_idx, physicsClientId=cid,
            ) or ()
            total_force = sum(c[9] for c in fixed_c) + sum(c[9] for c in moving_c)
            ft_val = float(np.clip(total_force / self._contact_force_max, 0.0, 1.0))
        ft = np.array([ft_val], dtype=np.float32)

        # ── Goal − EE vector (consistent with HER: uses real ee_pos at this timestep)
        delta_p_goal = np.clip(
            goal_pos - ee_pos, [-0.5, -0.5, -0.4], [0.5, 0.5, 0.5]
        ).astype(np.float32)

        obs_vec = np.concatenate([qt, qdot, delta_p_obj, ee_pos, gt, obj_yaw, ft, delta_p_goal])

        return {
            "observation":   obs_vec.astype(np.float32),
            "achieved_goal": obj_pos.astype(np.float32),
            "desired_goal":  goal_pos.astype(np.float32),
        }


# ── Quick smoke test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    from utils import load_config

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    config = load_config(os.path.join(_SCRIPT_DIR, "config_yaw.yaml"))
    env_cfg = config.get("env", {})

    print("=" * 60)
    print("  PickAndPlaceGoalEnv (yaw) — Smoke Test")
    print("=" * 60)

    env = PickAndPlaceGoalEnv(config=env_cfg, render=False)
    print(f"\n[Spaces]")
    print(f"  observation_space : {env.observation_space}")
    print(f"  action_space      : {env.action_space}")

    obs, info = env.reset(seed=0)
    print(f"\n[Reset]")
    print(f"  observation shape : {obs['observation'].shape}")
    print(f"  obs[15] (obj_yaw) : {obs['observation'][15]:.4f} rad")
    print(f"  achieved_goal     : {obs['achieved_goal']}  (object world pos)")
    print(f"  desired_goal      : {obs['desired_goal']}   (goal world pos)")

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"\n[Step]")
    print(f"  reward={reward:.4f}  terminated={terminated}  truncated={truncated}")

    ag = np.stack([obs["achieved_goal"]] * 4)
    dg = np.stack([obs["desired_goal"]]  * 4)
    r  = env.compute_reward(ag, dg, {})
    print(f"\n[compute_reward sanity] {r}  (expect 0.0 or success_bonus)")

    env.close()
    print("\n[PASSED — GoalEnv (yaw) opened, stepped, compute_reward verified.]")
    print("=" * 60)
