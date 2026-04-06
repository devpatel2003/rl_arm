"""Grasped-start variant of PickAndPlaceEnv.

Every episode resets with the object already held in the gripper so the
agent only needs to solve the lift → transport → place subtask.  Useful
for isolating the placing half of the task when comparing pure SAC against
SAC + HER without the confound of sparse grasp events.

Usage
-----
    from environment_grasped import PreGraspedEnv
    env = PreGraspedEnv(config, render=False)

Extra config key (optional)
---------------------------
    grasp_start_config : list[float]
        5-element arm joint config (rad) used when resetting into the
        grasped state.  Defaults to ``home_config``.  Should position
        the EE clear of the table so the object can fit between the open
        jaws before they close.
"""

from __future__ import annotations

import numpy as np
import pybullet as p
import gymnasium

from environment import PickAndPlaceEnv


class PreGraspedEnv(PickAndPlaceEnv):
    """PickAndPlaceEnv where every episode begins with the object in the gripper.

    The full grasp-acquisition phase is skipped; ``_grasp_bonus_given`` is set
    True at reset so the reward is immediately in the lift→transport→place phase.

    One important override: :meth:`_update_grasp_constraint` no longer requires
    physical jaw-contact points to keep the constraint alive.  Once a constraint
    exists it is released only when the gripper opens past ``min_gripper_closure``.
    This is necessary because the fixed constraint absorbs the jaw forces so
    contact points can vanish even while the object is firmly held.
    """

    def __init__(self, config: dict, render: bool = False) -> None:
        self._grasp_start_config: list[float] = config.get(
            "grasp_start_config",
            config.get("home_config", [0.0, -1.0, 1.0, 0.0, 0.0]),
        )
        super().__init__(config, render=render)

    # ------------------------------------------------------------------
    # Constraint management override
    # ------------------------------------------------------------------

    def _update_grasp_constraint(self) -> None:
        """Keep an existing constraint alive based on gripper closure alone.

        When no constraint exists, falls back to the parent's bilateral-contact
        logic.  When a constraint *does* exist, it is removed only if the gripper
        opens past ``min_gripper_closure`` — not when jaw contact forces vanish
        (which happens naturally once the fixed constraint carries the load).
        """
        cid = self._client

        if self._grasp_constraint_id >= 0:
            # Constraint is active: release only if gripper opens
            g_raw = float(
                p.getJointState(
                    self._robot_id, self._gripper_joint_idx,
                    physicsClientId=cid,
                )[0]
            )
            span = self._gripper_upper - self._gripper_lower + 1e-8
            gt = (self._gripper_upper - g_raw) / span   # 0=open, 1=closed
            if gt < self._min_gripper_closure:
                p.removeConstraint(self._grasp_constraint_id, physicsClientId=cid)
                self._grasp_constraint_id = -1
        else:
            # No constraint: use parent logic (bilateral jaw contact required)
            super()._update_grasp_constraint()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset into a grasped start state.

        Sequence
        --------
        1. Seed RNG (via ``gymnasium.Env.reset``); release any carry-over constraint.
        2. Reset arm to ``grasp_start_config`` with gripper fully open.
        3. Settle 10 sim steps so the arm reaches its target config.
        4. Teleport object to the EE world position.
        5. Close gripper to near-minimum; settle 40 steps so jaw contacts form.
        6. Record the current EE→object relative pose and create a fixed constraint.
        7. Spawn goal at a random reachable position.
        8. Mark ``_grasp_bonus_given = True`` and initialise all distance trackers.
        """
        # Step 1: seed RNG only — skip the full parent reset to avoid double
        # physics work (parent would spawn object on table and settle it).
        gymnasium.Env.reset(self, seed=seed)
        cid = self._client

        # Release any carry-over constraint from the previous episode
        if self._grasp_constraint_id >= 0:
            try:
                p.removeConstraint(self._grasp_constraint_id, physicsClientId=cid)
            except Exception:
                pass
            self._grasp_constraint_id = -1

        # Reset per-episode counters
        self._current_step = 0
        self._current_grasp = False
        self._prev_grasp = False
        self._grasp_bonus_given = False
        self._prev_constrained_grasp = False

        # Step 2: arm to grasp-start config, gripper fully open
        for i, joint_idx in enumerate(self._arm_joint_indices):
            p.resetJointState(
                self._robot_id, joint_idx,
                targetValue=self._grasp_start_config[i],
                targetVelocity=0.0,
                physicsClientId=cid,
            )
            p.setJointMotorControl2(
                self._robot_id, joint_idx,
                p.POSITION_CONTROL,
                targetPosition=self._grasp_start_config[i],
                force=150.0,
                physicsClientId=cid,
            )

        p.resetJointState(
            self._robot_id, self._gripper_joint_idx,
            targetValue=self._gripper_upper,
            targetVelocity=0.0,
            physicsClientId=cid,
        )
        p.setJointMotorControl2(
            self._robot_id, self._gripper_joint_idx,
            p.POSITION_CONTROL,
            targetPosition=self._gripper_upper,
            force=20.0,
            physicsClientId=cid,
        )

        # Step 3: let arm settle
        for _ in range(10):
            p.stepSimulation(physicsClientId=cid)

        # Step 4: teleport object to EE position (hide it first to flush stale contacts)
        p.resetBasePositionAndOrientation(
            self._object_id, [0.0, 0.0, -2.0], [0, 0, 0, 1],
            physicsClientId=cid,
        )
        p.stepSimulation(physicsClientId=cid)

        ee_pos = self._get_end_effector_pose()
        p.resetBasePositionAndOrientation(
            self._object_id,
            [float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2])],
            [0, 0, 0, 1],
            physicsClientId=cid,
        )
        p.resetBaseVelocity(
            self._object_id,
            linearVelocity=[0, 0, 0],
            angularVelocity=[0, 0, 0],
            physicsClientId=cid,
        )

        # Step 5: close gripper — 15% above lower limit fits a ~5 cm cube without
        # bottoming out and creating huge impulse forces.
        span = self._gripper_upper - self._gripper_lower
        gripper_target = self._gripper_lower + 0.15 * span
        p.resetJointState(
            self._robot_id, self._gripper_joint_idx,
            targetValue=gripper_target,
            targetVelocity=0.0,
            physicsClientId=cid,
        )
        p.setJointMotorControl2(
            self._robot_id, self._gripper_joint_idx,
            p.POSITION_CONTROL,
            targetPosition=gripper_target,
            force=20.0,
            physicsClientId=cid,
        )

        for _ in range(40):
            p.stepSimulation(physicsClientId=cid)

        # Step 6: create fixed constraint at current EE→object relative pose
        ee_state = p.getLinkState(
            self._robot_id, self._ee_link_idx,
            computeForwardKinematics=True, physicsClientId=cid,
        )
        ee_pos_w = ee_state[4]
        ee_orn_w = ee_state[5]

        obj_pos_w, obj_orn_w = p.getBasePositionAndOrientation(
            self._object_id, physicsClientId=cid,
        )
        inv_ee_pos, inv_ee_orn = p.invertTransform(ee_pos_w, ee_orn_w)
        rel_pos, rel_orn = p.multiplyTransforms(
            inv_ee_pos, inv_ee_orn, obj_pos_w, obj_orn_w,
        )
        self._grasp_constraint_id = p.createConstraint(
            self._robot_id, self._ee_link_idx,
            self._object_id, -1,
            p.JOINT_FIXED, [0, 0, 0],
            rel_pos, [0, 0, 0],
            rel_orn, [0, 0, 0, 1],
            physicsClientId=cid,
        )
        p.changeConstraint(
            self._grasp_constraint_id, maxForce=150, physicsClientId=cid,
        )

        # Step 7: spawn goal at a random reachable position
        goal_xy = self._sample_reachable(self._goal_bounds)
        goal_z_offset = float(self.np_random.uniform(self._goal_z_min, self._goal_z_max))
        goal_pos = [
            float(goal_xy[0]),
            float(goal_xy[1]),
            self._table_height + self._object_half_size + goal_z_offset,
        ]
        p.resetBasePositionAndOrientation(
            self._goal_id, goal_pos,
            p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
            physicsClientId=cid,
        )

        # Randomise camera pose
        jitter = self.np_random.uniform(-1.0, 1.0, size=3) * np.array(
            self._cam_pos_jitter, dtype=np.float64
        )
        self._cam_pos = [
            self._cam_pos_base[0] + float(jitter[0]),
            self._cam_pos_base[1] + float(jitter[1]),
            self._cam_pos_base[2] + float(jitter[2]),
        ]
        p.resetBasePositionAndOrientation(
            self._cam_marker_id, self._cam_pos, [0, 0, 0, 1],
            physicsClientId=cid,
        )

        # Step 8: mark grasp as already achieved and initialise trackers
        self._grasp_bonus_given = True
        self._prev_constrained_grasp = True
        self._current_grasp = True

        obj_pos_np = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        goal_pos_np = np.array(goal_pos, dtype=np.float32)
        ee_pos_np = self._get_end_effector_pose()

        self._prev_ee_obj_dist = float(np.linalg.norm(ee_pos_np - obj_pos_np))
        self._prev_obj_goal_dist = float(np.linalg.norm(obj_pos_np - goal_pos_np))
        self._prev_obj_z = float(obj_pos_np[2])
        self._last_known_obj_pos = obj_pos_np.copy()
        self._last_known_goal_pos = goal_pos_np.copy()

        obs = self._get_observation()
        info: dict = {
            "success": False,
            "grasp_achieved": True,
            "distance_to_object": self._prev_ee_obj_dist,
            "distance_to_goal": self._prev_obj_goal_dist,
        }
        return obs, info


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
        "home_config": [0.0, -1.0, 1.0, 0.0, 0.0],
        "grasp_start_config": [0.0, -1.0, 1.0, 0.0, 0.0],
    }

    print("PreGraspedEnv smoke test")
    env = PreGraspedEnv(_config, render=True)
    action_dt = _config["sim_timestep"] * _config["n_substeps"]

    for episode in range(3):
        obs, info = env.reset()
        assert info["grasp_achieved"], "Object should start grasped!"
        print(
            f"\n[ep {episode}] reset — grasp_achieved={info['grasp_achieved']} "
            f"obj_z={obs[13]:.3f}  dist_to_goal={info['distance_to_goal']:.3f}"
        )

        for step in range(_config["max_steps"]):
            action = env.action_space.sample()
            action[5] = 1.0   # keep gripper closed
            obs, reward, terminated, truncated, info = env.step(action)
            time.sleep(action_dt)
            if terminated or truncated:
                print(
                    f"  done at step {step+1} — success={info['success']} "
                    f"grasp={info['grasp_achieved']}"
                )
                break

    env.close()
    print("\nSmoke test passed.")
