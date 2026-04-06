"""
Snapshot of the phase-gated _compute_reward() from environment.py.

This version introduced:
- constrained_grasp = self._grasp_constraint_id >= 0 as the phase gate
- transport_height = lift_threshold + 0.03  (lift reward capped here)
- Over-lift penalty proportional to overshoot above transport_height
- Push-exploit penalty: object-to-goal improvement penalised before constraint attaches
- Grasp bonus on constraint first-attach (not on _current_grasp 0→1 transition)
- Place reward gated on constrained_grasp AND at_transport_height
- Success requires object at/near table height (no mid-air hovering)
- Drop penalty based on _prev_constrained_grasp / constrained_grasp transition
- _prev_constrained_grasp tracker needed in __init__ and reset()
"""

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
        # Object-to-goal progress is rewarded only once the object is at
        # transport height and a constraint is holding it.
        if constrained_grasp and at_transport_height:
            delta_d_goal = self._prev_obj_goal_dist - curr_obj_goal_dist
            reward += self._w_place * delta_d_goal
            # Small per-step bonus for maintaining the grasp during transport
            reward += 0.002

        # ── Action regularisation (joint commands only) ───────────────────
        delta_q = action[:5]
        reward -= self._w_action_reg * float(np.linalg.norm(delta_q))

        # ── Phase 6: success — object placed at goal on the table ─────────
        # Height check prevents success from mid-air hovering directly above
        # the goal marker.  Object centre must be within ~2 cm of its resting
        # height (table_height + object_half_size).
        place_height_max = self._table_height + self._object_half_size + 0.02
        if curr_obj_goal_dist < self._success_threshold and obj_pos[2] <= place_height_max:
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
