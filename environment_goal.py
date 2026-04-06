"""GoalEnv wrapper around PreGraspedEnv for SAC + HER training.

Every episode starts with the object already in the gripper (via
PreGraspedEnv).  The observation is restructured into the dict format
required by SB3's HER:

    {
        "observation":   robot state (16-dim)
        "achieved_goal": object world position (3-dim)
        "desired_goal":  goal  world position (3-dim)
    }

``compute_reward`` uses a sparse -1 / 0 signal so HER can relabel
transitions with counterfactual goals without needing full state.

Usage
-----
    from environment_goal import PreGraspedGoalEnv
    from stable_baselines3 import SAC
    from stable_baselines3.her import HerReplayBuffer

    env = PreGraspedGoalEnv(config)
    model = SAC("MultiInputPolicy", env,
                replay_buffer_class=HerReplayBuffer,
                replay_buffer_kwargs={"n_sampled_goal": 4,
                                      "goal_selection_strategy": "future"},
                ...)
"""

from __future__ import annotations

import numpy as np
import pybullet as p
from gymnasium import spaces

from environment_grasped import PreGraspedEnv


# Observation vector layout (16-dim):
#   qt    [0:5]   — arm joint positions (rad)
#   qdot  [5:10]  — arm joint velocities (rad/s), clipped ±3
#   Δp_obj[10:13] — object pos − EE pos (m), helps policy aim at goal
#   gt    [13]    — gripper closure [0=open, 1=closed]
#   vt    [14]    — object visibility flag
#   ft    [15]    — grasp signal (1 if constrained grasp active)
_OBS_DIM  = 16
_GOAL_DIM = 3


class PreGraspedGoalEnv(PreGraspedEnv):
    """PreGraspedEnv with a GoalEnv-compatible dict observation space.

    Inherits the grasped-start reset and the constraint-persistence fix
    from :class:`PreGraspedEnv`.  Only the observation format, the reward
    function, and the step/reset return types are changed.

    Attributes
    ----------
    observation_space : spaces.Dict
        Keys: ``observation`` (16,), ``achieved_goal`` (3,),
        ``desired_goal`` (3,) — all float32.
    """

    def __init__(self, config: dict, render: bool = False) -> None:
        super().__init__(config, render=render)

        # ── Replace flat obs space with GoalEnv dict space ────────────
        # Workspace bounds for goal keys (conservative; SB3 clips anyway)
        goal_low  = np.array([-0.30, 0.00, 0.60], dtype=np.float32)
        goal_high = np.array([ 0.30, 0.40, 0.90], dtype=np.float32)

        obs_low  = np.full(_OBS_DIM, -np.inf, dtype=np.float32)
        obs_high = np.full(_OBS_DIM,  np.inf, dtype=np.float32)

        self.observation_space = spaces.Dict({
            "observation":   spaces.Box(obs_low,  obs_high,  dtype=np.float32),
            "achieved_goal": spaces.Box(goal_low, goal_high, dtype=np.float32),
            "desired_goal":  spaces.Box(goal_low, goal_high, dtype=np.float32),
        })

    # ------------------------------------------------------------------
    # GoalEnv interface
    # ------------------------------------------------------------------

    def compute_reward(
        self,
        achieved_goal: np.ndarray,
        desired_goal: np.ndarray,
        info: dict,
    ) -> np.ndarray:
        """Sparse reward: 0.0 on success, -1.0 otherwise.

        Operates on batched arrays so HER can vectorise relabelling.

        Args:
            achieved_goal: shape (..., 3) — object world position.
            desired_goal:  shape (..., 3) — goal  world position.
            info: unused; present for API compatibility.

        Returns:
            np.ndarray: float32 scalar or array of shape (...,).
        """
        d = np.linalg.norm(
            np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1
        )
        return -(d > self._success_threshold).astype(np.float32)

    # ------------------------------------------------------------------
    # Observation helper
    # ------------------------------------------------------------------

    def _get_dict_obs(self) -> dict[str, np.ndarray]:
        """Build the dict observation from current simulation state."""
        cid = self._client

        # Joint states
        joint_states = [
            p.getJointState(self._robot_id, idx, physicsClientId=cid)
            for idx in self._arm_joint_indices
        ]
        qt   = np.array([s[0] for s in joint_states], dtype=np.float32)
        qdot = np.clip(
            np.array([s[1] for s in joint_states], dtype=np.float32),
            -3.0, 3.0,
        )

        # EE position
        ee_pos = self._get_end_effector_pose()

        # Object position (use last-known if camera obs enabled)
        obj_pos_true = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        if self._use_camera_obs:
            if self._is_visible(self._object_id):
                self._last_known_obj_pos = obj_pos_true.copy()
            obj_pos = self._last_known_obj_pos
        else:
            obj_pos = obj_pos_true

        # Goal position (always ground-truth for HER relabelling to be valid)
        goal_pos = np.array(
            p.getBasePositionAndOrientation(self._goal_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )

        # delta_p_obj: tells the policy where the object is relative to EE
        delta_p_obj = np.clip(
            obj_pos - ee_pos, [-0.5, -0.5, -0.2], [0.5, 0.5, 0.5]
        ).astype(np.float32)

        # Gripper closure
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

        # Visibility
        if self._use_camera_obs:
            vt = np.array(
                [1.0 if np.array_equal(obj_pos, obj_pos_true) else 0.0],
                dtype=np.float32,
            )
        else:
            vt = np.array([1.0], dtype=np.float32)

        # Grasp signal
        ft = np.array([float(self._current_grasp)], dtype=np.float32)

        obs_vec = np.concatenate([qt, qdot, delta_p_obj, gt, vt, ft])

        return {
            "observation":   obs_vec.astype(np.float32),
            "achieved_goal": obj_pos_true.copy(),   # always ground-truth for HER
            "desired_goal":  goal_pos.copy(),
        }

    # ------------------------------------------------------------------
    # reset / step — return dict obs and sparse reward
    # ------------------------------------------------------------------

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[dict, dict]:
        _, info = super().reset(seed=seed, options=options)
        obs = self._get_dict_obs()
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[dict, float, bool, bool, dict]:
        # Run parent step for physics + termination logic; discard its flat obs
        _, _, terminated, truncated, info = super().step(action)

        obs = self._get_dict_obs()

        # Sparse reward (HER-relabelable)
        reward = float(
            self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info)
        )

        return obs, reward, terminated, truncated, info


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import time

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _config = {
        "urdf_path": os.path.join(_SCRIPT_DIR, "so_arm101.urdf"),
        "sim_timestep": 1.0 / 240.0,
        "n_substeps": 4,
        "max_steps": 300,
        "success_threshold": 0.05,
        "table_height": 0.625,
        "object_half_size": 0.025,
        "robot_base_orn": [0.0, 0.0, np.pi / 2],
        "obj_spawn_bounds":  {"x": [-0.15, 0.15], "y": [0.15, 0.35]},
        "goal_spawn_bounds": {"x": [-0.15, 0.15], "y": [0.15, 0.35]},
        "min_obj_goal_dist": 0.10,
        "max_delta_q": 0.10,
        "home_config":        [0.0, -1.0, 1.0, 0.0, 0.0],
        "grasp_start_config": [0.0, -1.0, 1.0, 0.0, 0.0],
    }

    print("PreGraspedGoalEnv smoke test")
    env = PreGraspedGoalEnv(_config, render=True)
    action_dt = _config["sim_timestep"] * _config["n_substeps"]

    print(f"obs space : {env.observation_space}")
    print(f"act space : {env.action_space}")

    # Verify compute_reward shapes
    ag = np.zeros((4, 3), dtype=np.float32)
    dg = np.zeros((4, 3), dtype=np.float32)
    dg[0] = [1.0, 0.0, 0.0]   # far — should give -1
    r = env.compute_reward(ag, dg, {})
    assert r.shape == (4,), f"unexpected shape {r.shape}"
    assert r[1] == 0.0 and r[0] == -1.0, f"unexpected rewards {r}"
    print(f"compute_reward batch test passed: {r}")

    for episode in range(2):
        obs, info = env.reset()
        assert set(obs.keys()) == {"observation", "achieved_goal", "desired_goal"}
        assert obs["observation"].shape == (_OBS_DIM,)
        assert obs["achieved_goal"].shape == (_GOAL_DIM,)
        assert info["grasp_achieved"], "Object should start grasped!"
        print(
            f"\n[ep {episode}] grasp_achieved={info['grasp_achieved']} "
            f"obj_pos={obs['achieved_goal']}  goal_pos={obs['desired_goal']}"
        )

        for step in range(_config["max_steps"]):
            action = env.action_space.sample()
            action[5] = 1.0   # keep gripper closed
            obs, reward, terminated, truncated, info = env.step(action)
            time.sleep(action_dt)
            if terminated or truncated:
                print(
                    f"  done step {step+1} — reward={reward:.1f} "
                    f"success={info['success']}"
                )
                break

    env.close()
    print("\nSmoke test passed.")
