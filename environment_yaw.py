"""Gymnasium environment for the SO-101 pick-and-place task in PyBullet.

Variant: **environment_yaw** — identical to environment.py except:
- Observation includes object yaw (z-rotation, rad) instead of camera visibility.
- All camera / raycast / last-known-position machinery is removed.
"""

from __future__ import annotations

import numpy as np
import pybullet as p
import pybullet_data
import gymnasium as gym
from gymnasium import spaces

# Joint / link names as defined in the SO-101 URDF
_ARM_JOINT_NAMES: list[str] = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
_GRIPPER_JOINT_NAME: str = "gripper"
_FIXED_JAW_LINK_NAME: str = "gripper_link"       # fixed jaw; child of wrist_roll
_EE_LINK_NAME: str = "gripper_frame_link"



class PickAndPlaceEnv(gym.Env):
    """PyBullet pick-and-place environment for the SO-101 arm (yaw variant).

    Identical to PickAndPlaceEnv in environment.py except the observation
    replaces the camera-visibility flag with the object's yaw angle (rad).

    Attributes:
        observation_space (spaces.Box): 20-dim float32 observation box.
        action_space (spaces.Box): 6-dim float32 action box.
    """

    metadata = {"render_modes": ["human"]}


    def __init__(self, config: dict, render: bool = False) -> None:
        """Initialize the environment and launch the PyBullet simulation.

        Args:
            config (dict): Environment configuration dictionary.
            render (bool, optional): GUI mode if True. Defaults to False.
        """
        super().__init__()

        # Simulation
        self._urdf_path: str = config["urdf_path"]
        self._sim_timestep: float = config.get("sim_timestep", 1.0 / 240.0)
        self._n_substeps: int = config.get("n_substeps", 4)

        # Episode
        self._max_steps: int = config.get("max_steps", 1000)
        self._success_threshold: float = config.get("success_threshold", 0.05)

        # Robot
        self._home_config: list[float] = config.get(
            "home_config", [0.0, 0.0, 0.0, 0.0, 0.0]
        )
        self._max_delta_q: float = config.get("max_delta_q", 0.10)

        # Scene
        self._table_height: float = config.get("table_height", 0.625)
        self._robot_base_pos: list[float] = config.get(
            "robot_base_pos", [0.0, -0.038, self._table_height]
        )
        self._robot_base_orn: list[float] = config.get(
            "robot_base_orn", [0.0, 0.0, np.pi / 2]
        )
        self._object_half_size: float = config.get("object_half_size", 0.025)

        # Limits for where object and goal can spawn
        self._obj_bounds: dict = config.get(
            "obj_spawn_bounds", {"x": [-0.15, 0.15], "y": [0.08, 0.27]}
        )
        self._goal_bounds: dict = config.get(
            "goal_spawn_bounds", {"x": [-0.15, 0.15], "y": [0.08, 0.27]}
        )
        self._min_obj_goal_dist: float = config.get("min_obj_goal_dist", 0.10)
        _goal_z_range: list = config.get("goal_z_range", [0.0, 0.0])
        self._goal_z_min: float = float(_goal_z_range[0])
        self._goal_z_max: float = float(_goal_z_range[1])

        self._reach_min: float = config.get("reach_min", 0.08)
        self._reach_max: float = config.get("reach_max", 0.27)

        # Reward
        self._contact_force_max: float = config.get("contact_force_max", 20.0)
        self._min_grasp_force: float = config.get("min_grasp_force", 0.5)
        self._min_gripper_closure: float = config.get("min_gripper_closure", 0.35)
        self._grasp_lift_margin: float = config.get("grasp_lift_margin", 0.01)
        self._w_reach: float = config.get("w_reach", 0.01)
        self._w_place: float = config.get("w_place", 0.02)
        self._w_lift: float = config.get("w_lift", 2.0)
        self._w_hold: float = config.get("w_hold", 1.0)   # flat per-step bonus while constrained and lifted
        self._w_action_reg: float = config.get("w_action_reg", 0.002)
        self._w_proximity: float = config.get("w_proximity", 0.5)
        self._proximity_threshold: float = config.get("proximity_threshold", 0.06)
        self._w_pregrasp: float = config.get("w_pregrasp", 0.3)
        self._pregrasp_dist_threshold: float = config.get("pregrasp_dist_threshold", 0.10)
        _lift_height: float = config.get("lift_height", 0.04)
        self._lift_threshold: float = (
            self._table_height + self._object_half_size + _lift_height
        )
        self._start_config_noise: float = config.get("start_config_noise", 0.0)

        self._grasp_bonus: float = config.get("grasp_bonus", 50.0)
        self._success_bonus: float = config.get("success_bonus", 100.0)
        self._collision_penalty: float = config.get("collision_penalty", -1.0)
        self._drop_penalty: float = config.get("drop_penalty", -5.0)
        self._debug_reward: bool = bool(config.get("debug_reward", False))

        import logging as _logging
        _logging.getLogger(__name__).info(
            "Reward weights — w_reach=%.3f w_lift=%.3f w_place=%.3f "
            "w_action_reg=%.4f w_proximity=%.2f w_pregrasp=%.2f "
            "grasp_bonus=%.1f success_bonus=%.1f collision=%.1f drop=%.1f",
            self._w_reach, self._w_lift, self._w_place, self._w_action_reg,
            self._w_proximity, self._w_pregrasp,
            self._grasp_bonus, self._success_bonus,
            self._collision_penalty, self._drop_penalty,
        )

        # Gym spaces
        # Observation: [qt(5), q̇t(5), Δp_obj(3), Δp_goal(3), gt(1), obj_yaw(1), ft(1)]
        obs_low = np.array(
            [-np.pi] * 5            # joint positions
            + [-3.0] * 5            # joint velocities
            + [-0.5, -0.5, -0.4]   # Δp_obj  x,y,z
            + [-0.5, -0.5, -0.4]   # Δp_goal x,y,z
            + [0.0]                 # gt (gripper closure)
            + [-np.pi]             # obj_yaw (rad)
            + [0.0],               # ft (grasp signal)
            dtype=np.float32,
        )
        obs_high = np.array(
            [np.pi] * 5            # joint positions
            + [3.0] * 5            # joint velocities
            + [0.5, 0.5, 0.5]     # Δp_obj  x,y,z
            + [0.5, 0.5, 0.5]     # Δp_goal x,y,z
            + [1.0]                # gt
            + [np.pi]             # obj_yaw (rad)
            + [1.0],              # ft
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=obs_low, high=obs_high, dtype=np.float32
        )

        # Action: [Δq1..Δq5 (rad), ug ∈ [0,1] continuous gripper closure]
        act_low = np.array(
            [-self._max_delta_q] * 5 + [0.0], dtype=np.float32
        )
        act_high = np.array(
            [self._max_delta_q] * 5 + [1.0], dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=act_low, high=act_high, dtype=np.float32
        )

        # ── PyBullet body / joint handles ─────────────────────────────
        self._client: int = -1
        self._plane_id: int = -1
        self._table_id: int = -1
        self._robot_id: int = -1
        self._object_id: int = -1
        self._goal_id: int = -1
        self._arm_joint_indices: list[int] = []
        self._arm_joint_limits: list[tuple[float, float]] = []
        self._gripper_joint_idx: int = -1
        self._fixed_jaw_link_idx: int = -1
        self._ee_link_idx: int = -1
        self._gripper_lower: float = 0.0
        self._gripper_upper: float = 1.0
        self._shoulder_xy: np.ndarray = np.zeros(2)
        self._grasp_constraint_id: int = -1

        # ── Per-episode state ─────────────────────────────────────────
        self._current_step: int = 0
        self._current_grasp: bool = False
        self._prev_grasp: bool = False
        self._grasp_bonus_given: bool = False
        self._prev_constrained_grasp: bool = False
        self._prev_ee_obj_dist: float = 0.0
        self._prev_obj_goal_dist: float = 0.0
        self._prev_obj_z: float = 0.0

        # ── Launch simulation ─────────────────────────────────────────
        self._launch_simulation(render)


    def _launch_simulation(self, render: bool) -> None:
        """Create the PyBullet simulation and load all scene elements."""
        mode = p.GUI if render else p.DIRECT
        self._client = p.connect(mode)
        cid = self._client

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(self._sim_timestep, physicsClientId=cid)
        p.setPhysicsEngineParameter(
            numSolverIterations=200,
            enableConeFriction=True,
            contactERP=0.2,
            frictionERP=0.8,
            physicsClientId=cid,
        )

        # Ground plane
        self._plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)

        # Table
        self._table_id = p.loadURDF(
            "table/table.urdf",
            basePosition=[0.0, 0.15, 0.0],
            useFixedBase=True,
            physicsClientId=cid,
        )

        # SO-101 arm
        self._robot_id = p.loadURDF(
            self._urdf_path,
            basePosition=self._robot_base_pos,
            baseOrientation=p.getQuaternionFromEuler(self._robot_base_orn),
            useFixedBase=True,
            physicsClientId=cid,
        )

        self._discover_joints()

        shoulder_state = p.getLinkState(
            self._robot_id, self._arm_joint_indices[0],
            computeForwardKinematics=True, physicsClientId=cid,
        )
        self._shoulder_xy = np.array(shoulder_state[4][:2], dtype=np.float64)

        # Disable collision between robot and table
        n_links = p.getNumJoints(self._robot_id, physicsClientId=cid)
        for link_idx in range(-1, n_links):
            p.setCollisionFilterPair(
                self._robot_id, self._table_id, link_idx, -1,
                enableCollision=False, physicsClientId=cid,
            )
        for jaw_link in [self._fixed_jaw_link_idx, self._gripper_joint_idx]:
            if jaw_link >= 0:
                p.setCollisionFilterPair(
                    self._robot_id, self._table_id, jaw_link, -1,
                    enableCollision=True, physicsClientId=cid,
                )

        for joint_idx in self._arm_joint_indices:
            p.changeDynamics(
                self._robot_id, joint_idx,
                jointDamping=0.1,
                physicsClientId=cid,
            )

        for jaw_link in [self._fixed_jaw_link_idx, self._gripper_joint_idx]:
            if jaw_link >= 0:
                p.changeDynamics(
                    self._robot_id, jaw_link,
                    lateralFriction=5.0,
                    spinningFriction=2.0,
                    rollingFriction=0.05,
                    restitution=0.0,
                    physicsClientId=cid,
                )

        # ── Manipulable object: small red box ────────────────────────
        col_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[self._object_half_size] * 3,
            physicsClientId=cid,
        )
        vis_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[self._object_half_size] * 3,
            rgbaColor=[0.85, 0.20, 0.20, 1.0],
            physicsClientId=cid,
        )
        self._object_id = p.createMultiBody(
            baseMass=0.05,
            baseCollisionShapeIndex=col_shape,
            baseVisualShapeIndex=vis_shape,
            basePosition=[0.0, 0.0, -2.0],
            physicsClientId=cid,
        )
        p.changeDynamics(
            self._object_id, -1,
            lateralFriction=2.0,
            spinningFriction=1.0,
            rollingFriction=0.05,
            restitution=0.0,
            angularDamping=0.5,
            linearDamping=0.1,
            physicsClientId=cid,
        )

        # ── Goal marker: visual-only semi-transparent flat cylinder ──
        vis_goal = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.04,
            length=0.003,
            rgbaColor=[0.10, 0.90, 0.10, 0.6],
            physicsClientId=cid,
        )
        self._goal_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis_goal,
            basePosition=[0.0, 0.0, -2.0],
            physicsClientId=cid,
        )

    def _discover_joints(self) -> None:
        """Identify joint and link indices from the loaded URDF."""
        cid = self._client
        n_joints = p.getNumJoints(self._robot_id, physicsClientId=cid)
        arm_map: dict[str, int] = {}

        for i in range(n_joints):
            info = p.getJointInfo(self._robot_id, i, physicsClientId=cid)
            joint_name: str = info[1].decode("utf-8")
            link_name: str = info[12].decode("utf-8")

            if joint_name in _ARM_JOINT_NAMES:
                arm_map[joint_name] = i

            if joint_name == _GRIPPER_JOINT_NAME:
                self._gripper_joint_idx = i
                self._gripper_lower = float(info[8])
                self._gripper_upper = float(info[9])

            if link_name == _FIXED_JAW_LINK_NAME:
                self._fixed_jaw_link_idx = i

            if link_name == _EE_LINK_NAME:
                self._ee_link_idx = i

        missing_joints = set(_ARM_JOINT_NAMES) - set(arm_map)
        if missing_joints:
            raise ValueError(f"Missing arm joints in URDF: {missing_joints}")
        if self._gripper_joint_idx < 0:
            raise ValueError(f'Gripper joint "{_GRIPPER_JOINT_NAME}" not found in URDF.')
        if self._ee_link_idx < 0:
            raise ValueError(f'End-effector link "{_EE_LINK_NAME}" not found in URDF.')

        self._arm_joint_indices = [arm_map[j] for j in _ARM_JOINT_NAMES]
        self._arm_joint_limits = []
        for idx in self._arm_joint_indices:
            info = p.getJointInfo(self._robot_id, idx, physicsClientId=cid)
            self._arm_joint_limits.append((float(info[8]), float(info[9])))


    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """Reset the environment for a new episode."""
        super().reset(seed=seed)
        cid = self._client

        if self._grasp_constraint_id >= 0:
            try:
                p.removeConstraint(self._grasp_constraint_id, physicsClientId=self._client)
            except Exception:
                pass
            self._grasp_constraint_id = -1

        self._current_step = 0
        self._current_grasp = False
        self._prev_grasp = False
        self._grasp_bonus_given = False
        self._prev_constrained_grasp = False

        # ── Reset arm joints ──────────────────────────────────────────
        if self._start_config_noise > 0.0:
            start_config = self._sample_valid_start_config()
        else:
            start_config = self._home_config

        for i, joint_idx in enumerate(self._arm_joint_indices):
            p.resetJointState(
                self._robot_id, joint_idx,
                targetValue=start_config[i],
                targetVelocity=0.0,
                physicsClientId=cid,
            )
            p.setJointMotorControl2(
                self._robot_id, joint_idx,
                p.POSITION_CONTROL,
                targetPosition=start_config[i],
                force=150.0,
                physicsClientId=cid,
            )

        # Gripper fully open at reset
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

        # ── Spawn object ──────────────────────────────────────────────
        obj_xy = self._sample_reachable(self._obj_bounds)
        obj_z = self._table_height + self._object_half_size
        obj_pos = [float(obj_xy[0]), float(obj_xy[1]), obj_z]
        p.resetBasePositionAndOrientation(
            self._object_id, obj_pos, [0, 0, 0, 1],
            physicsClientId=cid,
        )

        # ── Spawn goal ────────────────────────────────────────────────
        goal_xy = obj_xy.copy()
        for _ in range(200):
            candidate = self._sample_reachable(self._goal_bounds)
            if np.linalg.norm(candidate - obj_xy) >= self._min_obj_goal_dist:
                goal_xy = candidate
                break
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

        # ── Settle physics ────────────────────────────────────────────
        for _ in range(20):
            p.stepSimulation(physicsClientId=cid)

        # ── Initialise distance trackers ──────────────────────────────
        ee_pos = self._get_end_effector_pose()
        obj_pos_np = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        goal_pos_np = np.array(goal_pos, dtype=np.float32)

        self._prev_ee_obj_dist = float(np.linalg.norm(ee_pos - obj_pos_np))
        self._prev_obj_goal_dist = float(np.linalg.norm(obj_pos_np - goal_pos_np))
        self._prev_obj_z = float(obj_pos_np[2])

        obs = self._get_observation()
        info: dict = {
            "success": False,
            "grasp_achieved": False,
            "distance_to_object": self._prev_ee_obj_dist,
            "distance_to_goal": self._prev_obj_goal_dist,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply action, step simulation, compute reward, check termination."""
        self._apply_action(action)

        cid = self._client
        for _ in range(self._n_substeps):
            p.stepSimulation(physicsClientId=cid)

        self._current_step += 1

        self._update_grasp_constraint()
        self._current_grasp = self._check_grasp()

        reward, terminated, truncated = self._compute_reward(action)

        if self._current_step >= self._max_steps:
            truncated = True

        obs = self._get_observation()
        self._prev_grasp = self._current_grasp

        obj_pos_np = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        goal_pos_np = np.array(
            p.getBasePositionAndOrientation(self._goal_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        ee_pos = self._get_end_effector_pose()

        info: dict = {
            "success": bool(
                np.linalg.norm(obj_pos_np - goal_pos_np) < self._success_threshold
                and self._grasp_bonus_given   # push-only episodes never count as success
            ),
            "grasp_achieved": bool(self._current_grasp),
            "distance_to_object": float(np.linalg.norm(ee_pos - obj_pos_np)),
            "distance_to_goal": float(np.linalg.norm(obj_pos_np - goal_pos_np)),
        }
        return obs, reward, terminated, truncated, info

    # ── Core computation methods ───────────────────────────────────────────────

    def _get_observation(self) -> np.ndarray:
        """Compute and return the full 20-dim observation vector.

        ============  =====  ==========================================
        Component     Dims   Description
        ============  =====  ==========================================
        qt            5      Arm joint positions (rad)
        q̇t            5      Arm joint velocities (rad/s), clipped ±3
        Δp_obj        3      Object position − EE position (m)
        Δp_goal       3      Goal position − EE position (m)
        gt            1      Gripper closure in [0 (open), 1 (closed)]
        obj_yaw       1      Object yaw angle (rad), wrapped to [−π, π]
        ft            1      Grasp binary signal {0, 1}
        ============  =====  ==========================================

        Returns:
            np.ndarray: Shape (20,), dtype float32.
        """
        cid = self._client

        # ── Joint positions and velocities ───────────────────────────
        joint_states = [
            p.getJointState(self._robot_id, idx, physicsClientId=cid)
            for idx in self._arm_joint_indices
        ]
        qt = np.array([s[0] for s in joint_states], dtype=np.float32)
        qdot = np.clip(
            np.array([s[1] for s in joint_states], dtype=np.float32),
            -3.0, 3.0,
        )

        # ── End-effector world position ───────────────────────────────
        ee_pos = self._get_end_effector_pose()

        # ── Object position and yaw (ground-truth, no camera) ────────
        obj_pos_raw, obj_orn_quat = p.getBasePositionAndOrientation(
            self._object_id, physicsClientId=cid
        )
        obj_pos = np.array(obj_pos_raw, dtype=np.float32)

        # Extract yaw from quaternion and wrap to [−π, π]
        obj_euler = p.getEulerFromQuaternion(obj_orn_quat)
        obj_yaw = np.array([float(obj_euler[2])], dtype=np.float32)
        obj_yaw = np.clip(obj_yaw, -np.pi, np.pi)

        # ── Goal position (ground-truth) ──────────────────────────────
        goal_pos = np.array(
            p.getBasePositionAndOrientation(self._goal_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )

        # ── Relative positions ────────────────────────────────────────
        delta_p_obj = np.clip(
            obj_pos - ee_pos, [-0.5, -0.5, -0.2], [0.5, 0.5, 0.5]
        )
        delta_p_goal = np.clip(
            goal_pos - ee_pos, [-0.5, -0.5, -0.2], [0.5, 0.5, 0.5]
        )

        # ── Gripper state: 0 = fully open, 1 = fully closed ──────────
        g_raw = float(
            p.getJointState(
                self._robot_id, self._gripper_joint_idx, physicsClientId=cid
            )[0]
        )
        span = self._gripper_upper - self._gripper_lower + 1e-8
        gt = np.clip(
            np.array(
                [(self._gripper_upper - g_raw) / span],
                dtype=np.float32,
            ),
            0.0, 1.0,
        )

        # ── Grip force signal [0, 1] ──────────────────────────────────
        # Post-constraint: contact forces vanish as the constraint carries the
        # load, so report 1.0 directly.
        # Pre-constraint: normalize summed jaw contact forces by contact_force_max
        # to get a continuous [0, 1] signal the policy can differentiate through.
        # Sim-to-real: replace with (current - baseline) / (max - baseline) on
        # the real arm's servo amplifier current reading.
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

        obs = np.concatenate([qt, qdot, delta_p_obj, delta_p_goal, gt, obj_yaw, ft])
        return obs.astype(np.float32)

    def _compute_reward(
        self, action: np.ndarray
    ) -> tuple[float, bool, bool]:
        """Compute phase-gated reward and determine termination conditions."""
        cid = self._client
        reward = 0.0
        terminated = False

        ee_pos = self._get_end_effector_pose()
        obj_pos = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0]
        )
        goal_pos = np.array(
            p.getBasePositionAndOrientation(self._goal_id, physicsClientId=cid)[0]
        )
        curr_ee_obj_dist = float(np.linalg.norm(ee_pos - obj_pos))
        curr_obj_goal_dist = float(np.linalg.norm(obj_pos - goal_pos))

        constrained_grasp = self._grasp_constraint_id >= 0
        transport_height = self._lift_threshold + 0.03
        at_transport_height = obj_pos[2] >= transport_height
        obj_is_lifted = obj_pos[2] >= self._lift_threshold

        # ── Phase 1–2: pre-grasp ──────────────────────────────────────
        if not constrained_grasp:
            delta_d_obj = self._prev_ee_obj_dist - curr_ee_obj_dist
            reward += self._w_reach * delta_d_obj

            if curr_ee_obj_dist < self._proximity_threshold and float(action[5]) > 0.5:
                reward += self._w_proximity

            if curr_ee_obj_dist < self._pregrasp_dist_threshold:
                fixed_c = p.getContactPoints(
                    self._robot_id, self._object_id,
                    linkIndexA=self._fixed_jaw_link_idx, physicsClientId=cid,
                ) or ()
                moving_c = p.getContactPoints(
                    self._robot_id, self._object_id,
                    linkIndexA=self._gripper_joint_idx, physicsClientId=cid,
                ) or ()
                jaw_c = fixed_c + moving_c
                partial_force = sum(c[9] for c in jaw_c) if jaw_c else 0.0
                reward += self._w_pregrasp * min(
                    partial_force / max(self._min_grasp_force, 1e-6), 1.0
                )

            delta_d_goal_ungrasped = self._prev_obj_goal_dist - curr_obj_goal_dist
            if delta_d_goal_ungrasped > 0.0:
                reward -= self._w_place * delta_d_goal_ungrasped

        # ── Phase 3: grasp event ──────────────────────────────────────
        if constrained_grasp and not self._prev_constrained_grasp and not self._grasp_bonus_given:
            reward += self._grasp_bonus
            self._grasp_bonus_given = True

        # ── Phase 4: lift ─────────────────────────────────────────────
        if constrained_grasp and not at_transport_height:
            reward += self._w_lift * max(0.0, obj_pos[2] - self._prev_obj_z)

        # Per-step hold bonus: flat reward every step the object is lifted and grasped.
        # With drop_penalty = -grasp_bonus, grasp→drop→regrasp nets 0 so no farming.
        # This is the only sustained positive signal, teaching the agent to hold the grasp.
        if constrained_grasp and obj_is_lifted:
            reward += self._w_hold

        if constrained_grasp and obj_pos[2] > transport_height:
            overshoot = obj_pos[2] - transport_height
            reward -= 0.5 * overshoot

        # ── Phase 5: transport ────────────────────────────────────────
        if constrained_grasp and obj_is_lifted:
            delta_d_goal = self._prev_obj_goal_dist - curr_obj_goal_dist
            reward += self._w_place * delta_d_goal

        # ── Action regularisation ─────────────────────────────────────
        delta_q = action[:5]
        reward -= self._w_action_reg * float(np.linalg.norm(delta_q))

        # ── Phase 6: success ──────────────────────────────────────────
        if (
            self._grasp_bonus_given
            and curr_obj_goal_dist < self._success_threshold
        ):
            reward += self._success_bonus
            terminated = True

        # ── Collision penalty ─────────────────────────────────────────
        if self._check_collision():
            reward += self._collision_penalty

        # ── Drop penalty ──────────────────────────────────────────────
        if (
            not terminated
            and self._grasp_bonus_given
            and self._prev_constrained_grasp
            and not constrained_grasp
        ):
            reward += self._drop_penalty
            # Reset so the agent can earn the grasp bonus again by re-grasping.
            # Net of grasp→drop→regrasp = +grasp_bonus + drop_penalty + grasp_bonus,
            # which is strongly positive and incentivises picking the object back up.
            self._grasp_bonus_given = False

        # ── Advance trackers ──────────────────────────────────────────
        self._prev_ee_obj_dist = curr_ee_obj_dist
        self._prev_obj_goal_dist = curr_obj_goal_dist
        self._prev_obj_z = float(obj_pos[2])
        self._prev_constrained_grasp = constrained_grasp

        if self._debug_reward:
            if not constrained_grasp:
                phase = "PRE-GRASP"
            elif not at_transport_height:
                phase = "LIFT"
            else:
                phase = "TRANSPORT"
            print(
                f"[reward] step={self._current_step:5d} | {phase:9s} "
                f"cg={int(constrained_grasp)} at_h={int(at_transport_height)} "
                f"obj_z={obj_pos[2]:.3f} | total={reward:+.4f}"
            )

        return reward, terminated, False

    def _check_collision(self) -> bool:
        """Check for unsafe collisions: arm-ground or arm self-collision."""
        cid = self._client

        for c in p.getContactPoints(self._robot_id, self._plane_id, physicsClientId=cid) or []:
            if c[3] != -1:
                return True

        n_arm = len(self._arm_joint_indices)
        for i in range(n_arm):
            for j in range(i + 2, n_arm):
                contacts = p.getContactPoints(
                    self._robot_id, self._robot_id,
                    self._arm_joint_indices[i],
                    self._arm_joint_indices[j],
                    physicsClientId=cid,
                )
                if contacts:
                    return True

        return False

    def _check_grasp(self) -> bool:
        """Infer whether the object is currently grasped."""
        cid = self._client

        if self._grasp_constraint_id >= 0:
            g_raw = float(
                p.getJointState(self._robot_id, self._gripper_joint_idx, physicsClientId=cid)[0]
            )
            span = self._gripper_upper - self._gripper_lower + 1e-8
            gt = (self._gripper_upper - g_raw) / span
            if gt < self._min_gripper_closure:
                return False
            obj_pos = np.array(
                p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0]
            )
            lift_threshold = self._table_height + self._object_half_size + self._grasp_lift_margin
            return bool(obj_pos[2] >= lift_threshold)

        fixed_contacts = p.getContactPoints(
            self._robot_id, self._object_id,
            linkIndexA=self._fixed_jaw_link_idx, physicsClientId=cid,
        ) or ()
        moving_contacts = p.getContactPoints(
            self._robot_id, self._object_id,
            linkIndexA=self._gripper_joint_idx, physicsClientId=cid,
        ) or ()
        if not fixed_contacts or not moving_contacts:
            return False

        total_force = sum(c[9] for c in fixed_contacts) + sum(c[9] for c in moving_contacts)
        if total_force < self._min_grasp_force:
            return False

        g_raw = float(
            p.getJointState(self._robot_id, self._gripper_joint_idx, physicsClientId=cid)[0]
        )
        span = self._gripper_upper - self._gripper_lower + 1e-8
        gt = (self._gripper_upper - g_raw) / span
        if gt < self._min_gripper_closure:
            return False

        obj_pos = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0]
        )
        lift_threshold = self._table_height + self._object_half_size + self._grasp_lift_margin
        if obj_pos[2] < lift_threshold:
            return False

        ee_pos = self._get_end_effector_pose()
        if np.linalg.norm(ee_pos - obj_pos) > 0.10:
            return False

        return True

    def _check_pre_grasp(self) -> bool:
        """Return True when the jaws have a firm bilateral grip (no lift requirement)."""
        cid = self._client
        fixed_contacts = p.getContactPoints(
            self._robot_id, self._object_id,
            linkIndexA=self._fixed_jaw_link_idx, physicsClientId=cid,
        ) or ()
        moving_contacts = p.getContactPoints(
            self._robot_id, self._object_id,
            linkIndexA=self._gripper_joint_idx, physicsClientId=cid,
        ) or ()
        if not fixed_contacts or not moving_contacts:
            return False

        total_force = sum(c[9] for c in fixed_contacts) + sum(c[9] for c in moving_contacts)
        if total_force < self._min_grasp_force:
            return False

        g_raw = float(
            p.getJointState(self._robot_id, self._gripper_joint_idx, physicsClientId=cid)[0]
        )
        span = self._gripper_upper - self._gripper_lower + 1e-8
        gt = (self._gripper_upper - g_raw) / span
        if gt < self._min_gripper_closure:
            return False

        obj_pos = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0]
        )
        ee_pos = self._get_end_effector_pose()
        if np.linalg.norm(ee_pos - obj_pos) > 0.12:
            return False

        return True

    def _update_grasp_constraint(self) -> None:
        """Create or release the fixed constraint that holds the object in the jaws."""
        cid = self._client
        pre_grasp = self._check_pre_grasp()

        if pre_grasp and self._grasp_constraint_id < 0:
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

        elif not pre_grasp and self._grasp_constraint_id >= 0:
            p.removeConstraint(self._grasp_constraint_id, physicsClientId=cid)
            self._grasp_constraint_id = -1

    def _apply_action(self, action: np.ndarray) -> None:
        """Clip action to bounds and apply joint position + gripper commands."""
        cid = self._client
        action = np.clip(action, self.action_space.low, self.action_space.high)

        delta_q = action[:5]
        gripper_cmd = float(action[5])

        current_pos = np.array(
            [
                p.getJointState(self._robot_id, idx, physicsClientId=cid)[0]
                for idx in self._arm_joint_indices
            ]
        )
        target_pos = current_pos + delta_q

        for i, joint_idx in enumerate(self._arm_joint_indices):
            info = p.getJointInfo(self._robot_id, joint_idx, physicsClientId=cid)
            lo, hi = float(info[8]), float(info[9])
            target = float(np.clip(target_pos[i], lo, hi))
            p.setJointMotorControl2(
                self._robot_id, joint_idx,
                p.POSITION_CONTROL,
                targetPosition=target,
                force=150.0,
                maxVelocity=10.0,
                physicsClientId=cid,
            )

        gripper_target = (
            self._gripper_upper + (self._gripper_lower - self._gripper_upper) * gripper_cmd
        )
        p.setJointMotorControl2(
            self._robot_id, self._gripper_joint_idx,
            p.POSITION_CONTROL,
            targetPosition=gripper_target,
            force=20.0,
            maxVelocity=2.0,
            physicsClientId=cid,
        )

    def _get_end_effector_pose(self) -> np.ndarray:
        """Return the 3D world-frame position of the end-effector link."""
        state = p.getLinkState(
            self._robot_id,
            self._ee_link_idx,
            computeForwardKinematics=True,
            physicsClientId=self._client,
        )
        return np.array(state[4], dtype=np.float32)

    def render(self) -> None:
        """No-op: PyBullet GUI updates automatically in GUI mode."""

    def close(self) -> None:
        """Disconnect from the PyBullet physics server."""
        if self._client >= 0:
            p.disconnect(self._client)
            self._client = -1

    # ── Private helpers ────────────────────────────────────────────────────────

    def _sample_valid_start_config(self) -> list[float]:
        """Sample a randomised start joint configuration near home_config."""
        cid = self._client
        noise = self._start_config_noise

        for _ in range(50):
            candidate = []
            for i, (lo, hi) in enumerate(self._arm_joint_limits):
                raw = self._home_config[i] + self.np_random.uniform(-noise, noise)
                candidate.append(float(np.clip(raw, lo, hi)))

            for i, joint_idx in enumerate(self._arm_joint_indices):
                p.resetJointState(
                    self._robot_id, joint_idx,
                    targetValue=candidate[i],
                    targetVelocity=0.0,
                    physicsClientId=cid,
                )
            for _ in range(5):
                p.stepSimulation(physicsClientId=cid)

            if not self._check_collision():
                return candidate

        return list(self._home_config)

    def _sample_xy(self, bounds: dict) -> np.ndarray:
        """Sample a random (x, y) point within the given tabletop bounds."""
        x = self.np_random.uniform(bounds["x"][0], bounds["x"][1])
        y = self.np_random.uniform(bounds["y"][0], bounds["y"][1])
        return np.array([x, y], dtype=np.float64)

    def _sample_reachable(self, bounds: dict) -> np.ndarray:
        """Sample a random (x, y) point within the arm's reachable annulus."""
        candidate = self._sample_xy(bounds)
        for _ in range(500):
            candidate = self._sample_xy(bounds)
            dist = np.linalg.norm(candidate - self._shoulder_xy)
            if self._reach_min <= dist <= self._reach_max:
                break
        return candidate


# Quick environment smoke test
if __name__ == "__main__":
    import os
    import platform

    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _minimal_config = {
        "urdf_path": os.path.join(_SCRIPT_DIR, "so_arm101.urdf"),
        "sim_timestep": 1.0 / 240.0,
        "n_substeps": 4,
        "max_steps": 1000,
        "success_threshold": 0.05,
        "table_height": 0.625,
        "object_half_size": 0.025,
        "robot_base_orn": [0.0, 0.0, np.pi / 2],
        "obj_spawn_bounds":  {"x": [-0.15, 0.15], "y": [0.15, 0.35]},
        "goal_spawn_bounds": {"x": [-0.15, 0.15], "y": [0.15, 0.35]},
        "min_obj_goal_dist": 0.10,
        "max_delta_q": 0.10,
        "home_config": [0.0, -1.0, 1.0, 0.0, 0.0],
    }

    print("=" * 60)
    print("  PickAndPlaceEnv (yaw variant) – Smoke Test")
    print("=" * 60)

    print(f"\n[System]")
    print(f"  Platform : {platform.system()} {platform.release()}")
    print(f"  Python   : {platform.python_version()}")
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  PyTorch  : {torch.__version__}  |  device = {device}")
    except ImportError:
        print("  PyTorch  : not installed")

    print("\n[Instantiating PickAndPlaceEnv (yaw) ...]")
    env = PickAndPlaceEnv(_minimal_config, render=True)

    print(f"\n[Spaces]")
    print(f"  observation_space : {env.observation_space}")
    print(f"  action_space      : {env.action_space}")

    print("\n[Calling reset() ...]")
    obs, info = env.reset(seed=43)
    print(f"  obs shape  : {obs.shape}  |  dtype : {obs.dtype}")
    print(f"  obs[:5]    : {obs[:5]}  (joint positions)")
    print(f"  obs[15]    : {obs[15]:.4f}  (obj_yaw rad)")
    print(f"  info       : {info}")

    import time
    _action_dt = _minimal_config["sim_timestep"] * _minimal_config["n_substeps"]

    print("\n[Running full episode ...]")
    total_reward = 0.0
    for step_idx in range(1, _minimal_config["max_steps"] + 1):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        time.sleep(_action_dt)
        total_reward += reward
        print(
            f"  step {step_idx:4d}: reward={reward:+.4f}  total={total_reward:+.4f}  "
            f"d_obj={info['distance_to_object']:.4f} m  "
            f"d_goal={info['distance_to_goal']:.4f} m  "
            f"grasp={info['grasp_achieved']}  success={info['success']}"
        )
        if terminated or truncated:
            outcome = "SUCCESS" if info["success"] else ("TERMINATED" if terminated else "TRUNCATED")
            print(f"\n  Episode ended at step {step_idx} — {outcome}")
            print(f"  Total reward: {total_reward:+.4f}")
            break

    env.close()
    print("\n[Test PASSED — environment opened, stepped, and closed cleanly.]")
    print("=" * 60)
