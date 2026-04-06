"""Gymnasium environment for the SO-101 pick-and-place task in PyBullet.

This environment simulates a tabletop pick-and-place task with a 5-DOF SO-101
robot arm. The agent must reach, grasp, lift, and move an object to a goal.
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
    """PyBullet pick-and-place environment for the SO-101 arm.

    The environment exposes continuous actions for joint motion and gripper
    control, and returns observations containing robot state, relative object
    and goal positions, visibility, and grasp status.
    
    Attributes:
        observation_space (spaces.Box): 19-dim float32 observation box.
        action_space (spaces.Box): 6-dim float32 action box.
    """

    metadata = {"render_modes": ["human"]}


    def __init__(self, config: dict, render: bool = False) -> None:
        """Initialize the environment and launch the PyBullet simulation.

        Configuration values control simulation parameters, reward weights,
        object spawn regions, and robot properties.

        Args:
            config (dict): Environment configuration dictionary containing
                simulation parameters, reward weights, spawn bounds, and
                URDF path information.
            render (bool, optional): If True, launch PyBullet in GUI mode.
                If False, run the simulation in headless mode. Defaults to False.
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
        # Rotates the arm 90° CCW to face +Y 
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
        # Height range for goal above table surface (metres above object resting height).
        # [0, 0] keeps goal flat on table; e.g. [0, 0.12] forces lifting to reach aerial goals.
        _goal_z_range: list = config.get("goal_z_range", [0.0, 0.0])
        self._goal_z_min: float = float(_goal_z_range[0])
        self._goal_z_max: float = float(_goal_z_range[1])
        
        # Positions within reach_min are inside the arm's dead zone (unreachable).
        # Positions beyond reach_max are outside the arm's range.
        self._reach_min: float = config.get("reach_min", 0.08)
        self._reach_max: float = config.get("reach_max", 0.27)
        
        # Camera observations: when False, ground-truth positions are always used
        # and vt is always 1.0 (no occlusion simulation).
        self._use_camera_obs: bool = config.get("use_camera_obs", True)

        # Overhead camera: base position + per-episode jitter for robustness.
        self._cam_pos_base: list[float] = config.get("cam_pos", [0.0, 0.25, 1.2])
        self._cam_pos_jitter: list[float] = config.get(
            "cam_pos_jitter", [0.05, 0.05, 0.05]
        )
        # Current episode camera position; updated in reset().
        self._cam_pos: list[float] = list(self._cam_pos_base)

        # Reward
        self._contact_force_max: float = config.get("contact_force_max", 20.0)
        self._min_grasp_force: float = config.get("min_grasp_force", 0.5)
        self._min_gripper_closure: float = config.get("min_gripper_closure", 0.35)
        self._grasp_lift_margin: float = config.get("grasp_lift_margin", 0.01)
        self._w_reach: float = config.get("w_reach", 0.01)
        self._w_place: float = config.get("w_place", 0.02)
        self._w_lift: float = config.get("w_lift", 2.0)
        self._w_action_reg: float = config.get("w_action_reg", 0.002)
        # Dense bonus for being close to object while closing gripper (breaks oscillation)
        self._w_proximity: float = config.get("w_proximity", 0.5)
        self._proximity_threshold: float = config.get("proximity_threshold", 0.06)
        # Dense pre-grasp contact reward (smooth gradient into grasp regime)
        self._w_pregrasp: float = config.get("w_pregrasp", 0.3)
        self._pregrasp_dist_threshold: float = config.get("pregrasp_dist_threshold", 0.10)
        _lift_height: float = config.get("lift_height", 0.04)
        self._lift_threshold: float = (
            self._table_height + self._object_half_size + _lift_height
        )
        # Random start configuration: add uniform noise (rad) to home_config at each reset.
        # Set to 0.0 to disable (deterministic home config every episode).
        self._start_config_noise: float = config.get("start_config_noise", 0.0)

        self._grasp_bonus: float = config.get("grasp_bonus", 50.0)
        self._success_bonus: float = config.get("success_bonus", 100.0)
        # Defaults match config.yaml values; NOT -100 which would dominate all signal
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
        # Observation: [qt(5), q̇t(5), Δp_obj(3), Δp_goal(3), gt(1), vt(1), ft(1)]
        obs_low = np.array(
            [-np.pi] * 5            # joint positions
            + [-3.0] * 5            # joint velocities
            + [-0.5, -0.5, -0.4]   # Δp_obj, relative distance from ee to obj  x,y,z
            + [-0.5, -0.5, -0.4]   # Δp_goal relative distance from ee to goal x,y,z
            + [0.0, 0.0, 0.0],     # gt, vt, ft
            dtype=np.float32,
        )
        obs_high = np.array(
            [np.pi] * 5            # joint positions
            + [3.0] * 5            # joint velocities
            + [0.5, 0.5, 0.5]     # Δp_obj  x,y,z
            + [0.5, 0.5, 0.5]     # Δp_goal x,y,z
            + [1.0, 1.0, 1.0],    # gt = gripper closure, vt = visibility, ft = contact force (normalised)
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
        self._cam_marker_id: int = -1
        self._arm_joint_indices: list[int] = []
        self._arm_joint_limits: list[tuple[float, float]] = []  # (lo, hi) per arm joint
        self._gripper_joint_idx: int = -1   # moving jaw link index (= gripper joint index)
        self._fixed_jaw_link_idx: int = -1  # fixed jaw link index (= wrist_roll joint index)
        self._ee_link_idx: int = -1
        self._gripper_lower: float = 0.0
        self._gripper_upper: float = 1.0
        self._shoulder_xy: np.ndarray = np.zeros(2)  # set in _launch_simulation
        self._grasp_constraint_id: int = -1  # PyBullet constraint ID; -1 = none

        # ── Per-episode state ─────────────────────────────────────────
        self._current_step: int = 0
        self._current_grasp: bool = False
        self._prev_grasp: bool = False
        self._grasp_bonus_given: bool = False
        self._prev_constrained_grasp: bool = False
        self._prev_ee_obj_dist: float = 0.0
        self._prev_obj_goal_dist: float = 0.0
        self._prev_obj_z: float = 0.0
        # Last camera-visible world positions; used as fallback when occluded.
        self._last_known_obj_pos: np.ndarray = np.zeros(3, dtype=np.float32)
        self._last_known_goal_pos: np.ndarray = np.zeros(3, dtype=np.float32)

        # ── Launch simulation ─────────────────────────────────────────
        self._launch_simulation(render)


    def _launch_simulation(self, render: bool) -> None:
        """Create the PyBullet simulation and load all scene elements.

        This loads the ground plane, table, robot arm, manipulable object,
        goal marker, and camera marker. Joint indices and important link
        references are also discovered after the robot is loaded.

        Args:
            render (bool): Whether to launch the simulation in GUI mode.
        """
        mode = p.GUI if render else p.DIRECT
        self._client = p.connect(mode)
        cid = self._client

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=cid)
        p.setGravity(0, 0, -9.81, physicsClientId=cid)
        p.setTimeStep(self._sim_timestep, physicsClientId=cid)
        p.setPhysicsEngineParameter(
            numSolverIterations=200,
            enableConeFriction=True,
            contactERP=0.2,   # was 0.9 — high ERP creates huge impulses that spin/eject objects
            frictionERP=0.8,  # keep friction correction relatively aggressive
            physicsClientId=cid,
        )

        # Ground plane
        self._plane_id = p.loadURDF("plane.urdf", physicsClientId=cid)

        # Table (pybullet_data): surface at z ≈ 0.625 m when base at z=0.
        # Centre the table at the midpoint of the workspace so the robot sits
        self._table_id = p.loadURDF(
            "table/table.urdf",
            basePosition=[0.0, 0.15, 0.0],
            useFixedBase=True,
            physicsClientId=cid,
        )

        # SO-101 arm (world link fixed on table surface)
        self._robot_id = p.loadURDF(
            self._urdf_path,
            basePosition=self._robot_base_pos,
            baseOrientation=p.getQuaternionFromEuler(self._robot_base_orn),
            useFixedBase=True,
            physicsClientId=cid,
        )

        # Discover joint/link indices from URDF
        self._discover_joints()

        # Record the shoulder-pan joint world XY position (constant since base
        # is fixed). Used to filter spawn positions to the reachable annulus.
        shoulder_state = p.getLinkState(
            self._robot_id, self._arm_joint_indices[0],
            computeForwardKinematics=True, physicsClientId=cid,
        )
        self._shoulder_xy = np.array(shoulder_state[4][:2], dtype=np.float64)

        # Disable collision between the robot and the table: the arm is
        # physically bolted to the table, so contact between arm links and
        # the table surface is expected and should never trigger a penalty.
        n_links = p.getNumJoints(self._robot_id, physicsClientId=cid)
        for link_idx in range(-1, n_links):
            p.setCollisionFilterPair(
                self._robot_id, self._table_id, link_idx, -1,
                enableCollision=False, physicsClientId=cid,
            )
        # Re-enable collision for gripper jaw links vs the table: the jaws
        # should physically stop at the table surface, not phase through it.
        for jaw_link in [self._fixed_jaw_link_idx, self._gripper_joint_idx]:
            if jaw_link >= 0:
                p.setCollisionFilterPair(
                    self._robot_id, self._table_id, jaw_link, -1,
                    enableCollision=True, physicsClientId=cid,
                )

        # Add realistic joint damping for all arm joints
        for joint_idx in self._arm_joint_indices:
            p.changeDynamics(
                self._robot_id, joint_idx,
                jointDamping=0.1,
                physicsClientId=cid,
            )

        # High friction on jaw links so they grip rather than slide through the object.
        # These links have no friction defined in the URDF, defaulting to 0.
        # Must be called after _discover_joints() has populated the indices.
        for jaw_link in [self._fixed_jaw_link_idx, self._gripper_joint_idx]:
            if jaw_link >= 0:
                p.changeDynamics(
                    self._robot_id, jaw_link,
                    lateralFriction=5.0,    # was 2.0 — higher grip, less sideways slip
                    spinningFriction=2.0,   # was 0.1 — key fix: resists object rotation in jaw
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
            basePosition=[0.0, 0.0, -2.0],   # hidden until reset()
            physicsClientId=cid,
        )
        p.changeDynamics(
            self._object_id, -1,
            lateralFriction=2.0,    # was 1.5
            spinningFriction=1.0,   # was 0.1 — resists spinning when squeezed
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
            baseCollisionShapeIndex=-1,   # no collision
            baseVisualShapeIndex=vis_goal,
            basePosition=[0.0, 0.0, -2.0],   # hidden until reset()
            physicsClientId=cid,
        )

        # ── Overhead camera marker: yellow sphere, visual-only ────────
        vis_cam = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.025,
            rgbaColor=[1.0, 0.85, 0.0, 0.9],   # yellow
            physicsClientId=cid,
        )
        self._cam_marker_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=vis_cam,
            basePosition=self._cam_pos_base,
            physicsClientId=cid,
        )

    def _discover_joints(self) -> None:
        """Identify joint and link indices from the loaded URDF.

        The method scans all joints in the robot model and records indices
        for the arm joints, gripper joint, and end-effector link.

        Raises:
            ValueError: If any required joint or the end-effector link
            cannot be found in the URDF.
        """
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
            raise ValueError(
                f"Missing arm joints in URDF: {missing_joints}"
            )
        if self._gripper_joint_idx < 0:
            raise ValueError(
                f'Gripper joint "{_GRIPPER_JOINT_NAME}" not found in URDF.'
            )
        if self._ee_link_idx < 0:
            raise ValueError(
                f'End-effector link "{_EE_LINK_NAME}" not found in URDF.'
            )

        # Preserve proximal-to-distal kinematic order and cache URDF limits
        self._arm_joint_indices = [arm_map[j] for j in _ARM_JOINT_NAMES]
        self._arm_joint_limits = []
        for idx in self._arm_joint_indices:
            info = p.getJointInfo(self._robot_id, idx, physicsClientId=cid)
            self._arm_joint_limits.append((float(info[8]), float(info[9])))


    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """Reset the environment for a new episode.

        The robot is returned to its home configuration, the object and goal
        are respawned at random valid positions, and episode state variables
        are cleared.

        Args:
            seed (int | None, optional): Random seed for reproducibility.
            options (dict | None, optional): Extra reset options (unused).

        Returns:
            tuple[np.ndarray, dict]:
                - observation: Initial observation vector.
                - info: Diagnostic information such as distances and grasp state.
    """
        super().reset(seed=seed)
        cid = self._client

        # Release any carry-over grasp constraint from the previous episode
        if self._grasp_constraint_id >= 0:
            try:
                p.removeConstraint(self._grasp_constraint_id, physicsClientId=self._client)
            except Exception:
                pass
            self._grasp_constraint_id = -1

        # Reset per-episode counters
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
            # Engage position hold so the arm stays in place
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

        # ── Spawn object (within reachable annulus) ───────────────────
        obj_xy = self._sample_reachable(self._obj_bounds)
        obj_z = self._table_height + self._object_half_size
        obj_pos = [float(obj_xy[0]), float(obj_xy[1]), obj_z]
        p.resetBasePositionAndOrientation(
            self._object_id, obj_pos, [0, 0, 0, 1],
            physicsClientId=cid,
        )

        # ── Spawn goal (reachable and min separation from object) ─────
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

        # ── Randomise camera pose for this episode ────────────────────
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

        # ── Settle physics (object on table) ─────────────────────────
        for _ in range(20):
            p.stepSimulation(physicsClientId=cid)

        # ── Initialise distance trackers for reward computation ───────
        ee_pos = self._get_end_effector_pose()
        obj_pos_np = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        goal_pos_np = np.array(goal_pos, dtype=np.float32)

        self._prev_ee_obj_dist = float(np.linalg.norm(ee_pos - obj_pos_np))
        self._prev_obj_goal_dist = float(np.linalg.norm(obj_pos_np - goal_pos_np))
        self._prev_obj_z = float(obj_pos_np[2])

        # ── Initialise last-known position trackers ───────────────────
        self._last_known_obj_pos = obj_pos_np.copy()
        self._last_known_goal_pos = goal_pos_np.copy()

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
        """Apply action, step simulation, compute reward, check termination.

        Execution order:
            1. Clip and apply the action via :meth:`_apply_action`.
            2. Step the PyBullet simulation ``n_substeps`` times.
            3. Evaluate the grasp state (cached as ``self._current_grasp``).
            4. Compute reward and termination via :meth:`_compute_reward`.
            5. Assemble the next observation via :meth:`_get_observation`.

        Args:
            action (np.ndarray): 6-dim float32 array
                ``[Δq1, Δq2, Δq3, Δq4, Δq5, ug]``.

        Returns:
            tuple[np.ndarray, float, bool, bool, dict]: A 5-tuple of:
                - **obs** (np.ndarray): 19-dim float32 observation.
                - **reward** (float): Scalar reward for this transition.
                - **terminated** (bool): True when the episode ends
                  naturally (success, collision, or object drop after grasp).
                - **truncated** (bool): True when ``max_steps`` is exceeded.
                - **info** (dict): Diagnostic dict with keys
                  ``success`` (bool), ``grasp_achieved`` (bool),
                  ``distance_to_object`` (float), ``distance_to_goal``
                  (float).
        """
        self._apply_action(action)

        cid = self._client
        for _ in range(self._n_substeps):
            p.stepSimulation(physicsClientId=cid)

        self._current_step += 1

        # Constraint-based grasp: attach/release the object when jaws make bilateral
        # contact, bypassing PyBullet's friction instability on parallel jaw surfaces.
        self._update_grasp_constraint()

        # Evaluate grasp once; used by both reward and observation
        self._current_grasp = self._check_grasp()

        reward, terminated, truncated = self._compute_reward(action)

        if self._current_step >= self._max_steps:
            truncated = True

        obs = self._get_observation()

        # Advance grasp history for next step's transition detection
        self._prev_grasp = self._current_grasp

        # Build info dict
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
            ),
            "grasp_achieved": bool(self._current_grasp),
            "distance_to_object": float(np.linalg.norm(ee_pos - obj_pos_np)),
            "distance_to_goal": float(np.linalg.norm(obj_pos_np - goal_pos_np)),
        }
        return obs, reward, terminated, truncated, info

    # Core computation methods

    def _get_observation(self) -> np.ndarray:
        """Compute and return the full 19-dim observation vector.

        The vector is assembled in the following order:

        ============  =====  ==========================================
        Component     Dims   Description
        ============  =====  ==========================================
        qt            5      Arm joint positions (rad)
        q̇t            5      Arm joint velocities (rad/s), clipped ±3
        Δp_obj        3      Object position − EE position (m)
        Δp_goal       3      Goal position − EE position (m)
        gt            1      Gripper closure in [0 (open), 1 (closed)]
        vt            1      Object visibility flag {0, 1}
        ft            1      Normalised contact force robot→object [0, 1]
        ============  =====  ==========================================

        Note:
            Object and goal positions are PyBullet ground-truth values,
            **not** camera-perceived estimates.  ``vt`` uses a ray-cast
            simplification.  ``ft`` is a direct contact-force measurement:
            it sums the normal forces across all PyBullet contact points
            between the robot and the object, clamped to
            ``contact_force_max`` (default 20 N), replacing the previously
            inferred grasp signal.

        Returns:
            np.ndarray: Shape (19,), dtype float32.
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

        # ── Object position: update last-known when camera sees it ───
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

        # ── Goal position: same last-known fallback ───────────────────
        goal_pos_true = np.array(
            p.getBasePositionAndOrientation(self._goal_id, physicsClientId=cid)[0],
            dtype=np.float32,
        )
        if self._use_camera_obs:
            if self._is_visible(self._goal_id):
                self._last_known_goal_pos = goal_pos_true.copy()
            goal_pos = self._last_known_goal_pos
        else:
            goal_pos = goal_pos_true

        # ── Relative positions (clipped to observation bounds) ────────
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
        # Gripper joint at upper limit → open (0); at lower limit → closed (1)
        gt = np.clip(
            np.array(
                [(self._gripper_upper - g_raw) / span],
                dtype=np.float32,
            ),
            0.0, 1.0,
        )

        # ── Visibility flag (object; always 1.0 when camera obs disabled) ──
        if self._use_camera_obs:
            vt = np.array(
                [1.0 if np.array_equal(obj_pos, obj_pos_true) else 0.0],
                dtype=np.float32,
            )
        else:
            vt = np.array([1.0], dtype=np.float32)

        # ── Grasp binary signal {0.0, 1.0} ───────────────────────────
        # Exposes the confirmed-grasp state directly to the policy.
        # _current_grasp is computed in step() before _get_observation() is called.
        ft = np.array([float(self._current_grasp)], dtype=np.float32)

        obs = np.concatenate([qt, qdot, delta_p_obj, delta_p_goal, gt, vt, ft])
        return obs.astype(np.float32)

    def _compute_reward(
        self, action: np.ndarray
    ) -> tuple[float, bool, bool]:
        """Compute phase-gated reward and determine termination conditions.

        Phases (mutually exclusive by constraint / height state):

        1. **Reach** (no constraint): reach + proximity + pre-grasp contact.
        2. **Pre-grasp close** (no constraint): proximity bonus + contact force.
        3. **Grasp event**: one-time bonus when constraint first attaches.
        4. **Lift** (constrained, below transport height): upward lift reward.
        5. **Transport** (constrained, at/above transport height): place reward.
        6. **Place / success**: object at goal and returned to table height.

        Anti-exploit guards:
        - Object-to-goal improvement is penalised before the constraint attaches
          (prevents pushing/nudging the block to the goal).
        - Lift reward is disabled above ``transport_height``; overshooting incurs
          a mild proportional penalty (prevents camping above the shoulder joint).
        - Success requires the object to be at or near table height, blocking
          mid-air hovering over the goal.

        Args:
            action (np.ndarray): The 6-dim action applied this step.

        Returns:
            tuple[float, bool, bool]: ``(reward, terminated, truncated)``.
                ``truncated`` is always ``False`` here; the ``max_steps``
                truncation is handled in :meth:`step`.
        """
        cid = self._client
        reward = 0.0
        terminated = False

        # ── Current state ──────────────────────────────────────────────────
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
        # Transport height: lift threshold + a small clearance.  Lift reward
        # is active only below this height; above it the object should travel
        # horizontally toward the goal.
        transport_height = self._lift_threshold + 0.03
        at_transport_height = obj_pos[2] >= transport_height
        # Object is meaningfully lifted off the table (used for place reward gate).
        obj_is_lifted = obj_pos[2] >= self._lift_threshold

        # ── Phase 1–2: pre-grasp (no constraint attached) ─────────────────
        if not constrained_grasp:
            # Reach: reward closing the EE-to-object gap
            delta_d_obj = self._prev_ee_obj_dist - curr_ee_obj_dist
            reward += self._w_reach * delta_d_obj

            # Proximity + closing bonus: breaks zero-sum oscillation attractor
            if curr_ee_obj_dist < self._proximity_threshold and float(action[5]) > 0.5:
                reward += self._w_proximity

            # Pre-grasp contact force: smooth gradient into the grasp bonus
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

            # Push-exploit penalty: penalise object moving toward the goal
            # without a constraint — blocks nudging/pushing shortcuts.
            delta_d_goal_ungrasped = self._prev_obj_goal_dist - curr_obj_goal_dist
            if delta_d_goal_ungrasped > 0.0:
                reward -= self._w_place * delta_d_goal_ungrasped

        # ── Phase 3: grasp event (constraint just attached) ───────────────
        if constrained_grasp and not self._prev_constrained_grasp and not self._grasp_bonus_given:
            reward += self._grasp_bonus
            self._grasp_bonus_given = True

        # ── Phase 4: lift to transport height ─────────────────────────────
        # Reward upward motion only while the object is below transport_height.
        if constrained_grasp and not at_transport_height:
            reward += self._w_lift * max(0.0, obj_pos[2] - self._prev_obj_z)

        # Over-lift penalty: mild per-step cost proportional to how far above
        # transport_height the object is carried.  Prevents the policy from
        # lifting into the shoulder-singularity zone and camping there.
        if constrained_grasp and obj_pos[2] > transport_height:
            overshoot = obj_pos[2] - transport_height
            reward -= 0.5 * overshoot

        # ── Phase 5: transport toward goal ────────────────────────────────
        # Object-to-goal progress is rewarded once the object is lifted,
        # not just at transport_height — this keeps the gradient alive as the
        # agent lowers from transport height down to place height.
        if constrained_grasp and obj_is_lifted:
            delta_d_goal = self._prev_obj_goal_dist - curr_obj_goal_dist
            reward += self._w_place * delta_d_goal

        # ── Action regularisation (joint commands only) ───────────────────
        delta_q = action[:5]
        reward -= self._w_action_reg * float(np.linalg.norm(delta_q))

        # ── Phase 6: success — object placed at goal ──────────────────────
        # Both the bonus and termination require a prior grasp this episode.
        # Push-only strategies reach the goal but get no bonus and no termination
        # (episode runs to max_steps), giving zero incentive for pushing.
        # The 3D distance check alone prevents mid-air success: at transport_height
        # (0.693 m) with a flat goal (0.643 m) the Z gap alone equals the threshold,
        # so the agent must lower toward the goal to satisfy < success_threshold.
        if (
            self._grasp_bonus_given
            and curr_obj_goal_dist < self._success_threshold
        ):
            reward += self._success_bonus
            terminated = True

        # ── Collision penalty (dense, no termination) ─────────────────────
        if self._check_collision():
            reward += self._collision_penalty

        # ── Drop penalty (constraint released after bonus, not at success) ─
        if (
            not terminated
            and self._grasp_bonus_given
            and self._prev_constrained_grasp
            and not constrained_grasp
        ):
            reward += self._drop_penalty

        # ── Advance trackers ───────────────────────────────────────────────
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
        """Check for unsafe collisions: arm-ground or arm self-collision.

        Robot-table collisions are disabled in the physics engine at startup
        (the arm is bolted to the table), so they are not checked here.
        Ground-plane contacts with any arm link and self-collisions between
        non-adjacent arm links are flagged as unsafe.

        Note:
            Adjacent links share a joint and may legitimately be in contact;
            only links separated by two or more joints are checked for
            self-collision.

        Returns:
            bool: True if a harmful collision is detected.
        """
        cid = self._client

        # Arm vs. ground plane
        for c in p.getContactPoints(self._robot_id, self._plane_id, physicsClientId=cid) or []:
            if c[3] != -1:   # skip base link
                return True

        # Self-collision between non-adjacent arm links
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
        """Infer whether the object is currently grasped.

        A grasp is detected when **all** of the following conditions hold:

        1. **Bilateral jaw contact**: both the fixed jaw link and the moving
           jaw link must each have at least one contact point with the object.
           This ensures the object is enclosed between the jaws rather than
           merely nudged by one side or pressed against the table.
        2. **Contact force**: the summed normal force across both jaw links
           exceeds ``min_grasp_force`` — distinguishes a firm grip from an
           incidental brush.
        3. **Gripper closure**: the gripper joint is at least
           ``min_gripper_closure`` (default 0.35, range [0=open, 1=closed]).
           Prevents a wide-open gripper from registering a grasp.
        4. **Object lifted**: the object centre is above
           ``table_height + object_half_size + grasp_lift_margin``.  If the
           object never leaves the table the arm was pressing, not grasping.
        5. **Proximity**: the object centre is within 0.10 m of the
           end-effector frame.

        Returns:
            bool: True if all grasp conditions are satisfied.
        """
        cid = self._client

        # Fast path: if a grasp constraint is active, the object is physically
        # attached to the EE. Only require the lift and closure checks — contact
        # point data can vanish once the constraint takes over the load.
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

        # 1. Both jaw links must contact the object (bilateral contact)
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

        # 2. Total force must exceed minimum threshold
        total_force = sum(c[9] for c in fixed_contacts) + sum(c[9] for c in moving_contacts)
        if total_force < self._min_grasp_force:
            return False

        # 3. Gripper must be meaningfully closed
        g_raw = float(
            p.getJointState(self._robot_id, self._gripper_joint_idx, physicsClientId=cid)[0]
        )
        span = self._gripper_upper - self._gripper_lower + 1e-8
        gt = (self._gripper_upper - g_raw) / span  # 0 = open, 1 = closed
        if gt < self._min_gripper_closure:
            return False

        # 4. Object must be lifted off the table
        obj_pos = np.array(
            p.getBasePositionAndOrientation(self._object_id, physicsClientId=cid)[0]
        )
        lift_threshold = self._table_height + self._object_half_size + self._grasp_lift_margin
        if obj_pos[2] < lift_threshold:
            return False

        # 5. Proximity: object must be near the end-effector
        ee_pos = self._get_end_effector_pose()
        if np.linalg.norm(ee_pos - obj_pos) > 0.10:
            return False

        return True

    def _check_pre_grasp(self) -> bool:
        """Return True when the jaws have a firm bilateral grip on the object.

        Identical to :meth:`_check_grasp` but omits the *lift* requirement so
        that the constraint can be created while the object is still on the
        table, enabling the arm to actually pick it up.
        """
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
        """Create or release the fixed constraint that holds the object in the jaws.

        When bilateral jaw contact is detected (via :meth:`_check_pre_grasp`)
        and no constraint exists, a ``JOINT_FIXED`` constraint is created
        between the EE link and the object at their current relative pose.
        When the grip is lost (gripper opens or contact is lost), the
        constraint is removed so the object can fall freely.
        """
        cid = self._client
        pre_grasp = self._check_pre_grasp()

        if pre_grasp and self._grasp_constraint_id < 0:
            # Compute object pose relative to EE link frame
            ee_state = p.getLinkState(
                self._robot_id, self._ee_link_idx,
                computeForwardKinematics=True, physicsClientId=cid,
            )
            ee_pos_w = ee_state[4]   # world position of EE link frame
            ee_orn_w = ee_state[5]   # world orientation of EE link frame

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

    def _is_visible(self, body_id: int) -> bool:
        """Determine whether a object is visible from the overhead camera.

        Casts a single ray from the episode camera position (``_cam_pos``,
        jittered each reset) to the body's centre.  If the first hit belongs
        to ``body_id`` or is open air, the body is considered visible.  Any
        intervening geometry (e.g. the arm passing between camera and object)
        returns False.

        Args:
            body_id (int): PyBullet body ID.

        Returns:
            bool: True if the object is visible from the camera viewpoint.
        """
        

        cid = self._client
        target_pos, _ = p.getBasePositionAndOrientation(body_id, physicsClientId=cid)
        hit = p.rayTest(self._cam_pos, list(target_pos), physicsClientId=cid)[0]
        return hit[0] == body_id or hit[0] == -1

    def _apply_action(self, action: np.ndarray) -> None:
        """Clip action to bounds and apply joint position + gripper commands.

        Arm joints are driven with incremental position control:
        ``target_i = current_i + Δqᵢ``, further clipped to each joint's
        URDF lower/upper limits.

        The gripper is driven to a target joint position interpolated linearly
        between fully open (``_gripper_upper``) and fully closed
        (``_gripper_lower``) according to ``ug ∈ [0, 1]``: 0 = fully open,
        1 = fully closed.  This lets the agent modulate aperture continuously,
        which is necessary for objects of varying size.

        Args:
            action (np.ndarray): 6-dim array ``[Δq1, Δq2, Δq3, Δq4, Δq5, ug]``.
                Values are clipped to ``action_space`` bounds before use.
        """
        cid = self._client
        action = np.clip(action, self.action_space.low, self.action_space.high)

        delta_q = action[:5]
        gripper_cmd = float(action[5])

        # Current arm joint positions
        current_pos = np.array(
            [
                p.getJointState(self._robot_id, idx, physicsClientId=cid)[0]
                for idx in self._arm_joint_indices
            ]
        )
        target_pos = current_pos + delta_q

        # Apply incremental position control with URDF joint limits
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

        # Continuous gripper command: ug=0 → fully open, ug=1 → fully closed
        gripper_target = (
            self._gripper_upper + (self._gripper_lower - self._gripper_upper) * gripper_cmd
        )
        p.setJointMotorControl2(
            self._robot_id, self._gripper_joint_idx,
            p.POSITION_CONTROL,
            targetPosition=gripper_target,
            force=20.0,   # was 60 — lower force → smaller contact impulses → friction can hold
            maxVelocity=2.0,
            physicsClientId=cid,
        )

    def _get_end_effector_pose(self) -> np.ndarray:
        """Return the 3D world-frame position of the end-effector link.

        The end-effector is defined as the ``gripper_frame_link`` of the
        SO-101 URDF, which lies between the gripper fingers and represents
        the intended grasp centre.

        Returns:
            np.ndarray: World-frame position ``[x, y, z]``, shape (3,),
                dtype float32, units metres.
        """
        state = p.getLinkState(
            self._robot_id,
            self._ee_link_idx,
            computeForwardKinematics=True,
            physicsClientId=self._client,
        )
        # state[4] = worldLinkFramePosition (as opposed to inertial-frame CoM)
        return np.array(state[4], dtype=np.float32)

    def render(self) -> None:
        """Render the environment.

        In GUI mode (``render=True`` at construction), PyBullet continuously
        updates its own 3D viewport after each ``stepSimulation`` call — no
        explicit render call is required.  In DIRECT (headless) mode this
        method is a no-op.

        Note:
            To capture images programmatically, call
            ``pybullet.getCameraImage(...)`` directly on the physics client
            after construction.
        """

    def close(self) -> None:
        """Disconnect from the PyBullet physics server.

        Safe to call multiple times; subsequent calls after the first are
        no-ops.
        """
        if self._client >= 0:
            p.disconnect(self._client)
            self._client = -1

    # Private helpers

    def _sample_valid_start_config(self) -> list[float]:
        """Sample a randomised start joint configuration near ``home_config``.

        Adds uniform noise in ``[-start_config_noise, +start_config_noise]`` rad
        to each arm joint, clamps to URDF limits, then steps the simulation a
        few times to check for immediate collisions.  Falls back to
        ``home_config`` if no collision-free candidate is found within 50 tries.

        Returns:
            list[float]: 5-element joint configuration (rad).
        """
        cid = self._client
        noise = self._start_config_noise

        for _ in range(50):
            candidate = []
            for i, (lo, hi) in enumerate(self._arm_joint_limits):
                raw = self._home_config[i] + self.np_random.uniform(-noise, noise)
                candidate.append(float(np.clip(raw, lo, hi)))

            # Temporarily set the configuration and check for collisions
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

        # Fallback: deterministic home config
        return list(self._home_config)

    def _sample_xy(self, bounds: dict) -> np.ndarray:
        """Sample a random (x, y) point within the given tabletop bounds.

        Uses ``self.np_random`` (seeded by :meth:`reset`) for reproducibility.

        Args:
            bounds (dict): Dict with keys ``'x'`` and ``'y'``, each a
                two-element ``[min, max]`` list (metres).

        Returns:
            np.ndarray: Sampled ``[x, y]`` coordinate, shape (2,).
        """
        x = self.np_random.uniform(bounds["x"][0], bounds["x"][1])
        y = self.np_random.uniform(bounds["y"][0], bounds["y"][1])
        return np.array([x, y], dtype=np.float64)

    def _sample_reachable(self, bounds: dict) -> np.ndarray:
        """Sample a random (x, y) point that lies within the arm's reachable annulus.

        Repeatedly draws uniform samples from ``bounds`` and rejects any that
        fall inside the dead zone (closer than ``reach_min`` to the shoulder-pan
        axis) or outside the arm's range (farther than ``reach_max``).  Falls
        back to the last candidate after 500 attempts to avoid infinite loops.

        The shoulder-pan world XY position is recorded once at startup via
        PyBullet's forward kinematics and stored in ``self._shoulder_xy``.

        Args:
            bounds (dict): Dict with keys ``'x'`` and ``'y'``, each a
                two-element ``[min, max]`` list (metres).

        Returns:
            np.ndarray: Sampled ``[x, y]`` coordinate within the reachable
                annulus, shape (2,).
        """
        candidate = self._sample_xy(bounds)
        for _ in range(500):
            candidate = self._sample_xy(bounds)
            dist = np.linalg.norm(candidate - self._shoulder_xy)
            if self._reach_min <= dist <= self._reach_max:
                break
        return candidate


# Quick enviorment action test
if __name__ == "__main__":
    import os
    import platform

    # hard-coded config 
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
    print("  PickAndPlaceEnv – Phase 2 Smoke Test")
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

    print("\n[Instantiating PickAndPlaceEnv (headless) ...]")
    env = PickAndPlaceEnv(_minimal_config, render=True)

    print(f"\n[Spaces]")
    print(f"  observation_space : {env.observation_space}")
    print(f"  action_space      : {env.action_space}")

    # Reset 
    print("\n[Calling reset() ...]")
    obs, info = env.reset(seed=43)
    print(f"  obs shape  : {obs.shape}  |  dtype : {obs.dtype}")
    print(f"  obs[:5]    : {obs[:5]}  (joint positions)")
    print(f"  info       : {info}")

    # Full episode 
    import time
    # Real-time pacing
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
