"""Inverse-kinematics EE position control for the SO-101 pick-and-place env.

Uses PyBullet real-time simulation so physics runs continuously in the
background — no gaps between control steps.

Key bindings (click the PyBullet window to focus it):
  W / S      EE forward / backward  (+Y / −Y)
  A / D      EE left    / right      (−X / +X)
  R / F      EE up      / down       (+Z / −Z)
  Q / E      EE yaw CCW / CW         (world Z)
  Z / X      EE pitch up / down      (world X)
  G          close gripper (hold)
  H          open gripper  (hold)
  T          return arm to home config
  N          reset episode
  Esc        quit
"""

from __future__ import annotations

import time
import yaml
import numpy as np
import pybullet as p

from environment import PickAndPlaceEnv

# ---------------------------------------------------------------------------
# Key codes
# ---------------------------------------------------------------------------
KEY_W, KEY_S = ord("w"), ord("s")
KEY_A, KEY_D = ord("p"), ord("d")
KEY_R, KEY_F = ord("r"), ord("f")
KEY_Q, KEY_E = ord("q"), ord("e")
KEY_Z, KEY_X = ord("z"), ord("x")
KEY_G, KEY_H = ord("g"), ord("h")
KEY_T, KEY_N = ord("t"), ord("n")
KEY_ESC = 27


# ---------------------------------------------------------------------------
# IK helpers
# ---------------------------------------------------------------------------

def build_ik_index_map(robot_id: int, cid: int) -> dict[int, int]:
    """Map joint_index → index in IK result (skips fixed joints)."""
    ik_idx = 0
    mapping: dict[int, int] = {}
    for j in range(p.getNumJoints(robot_id, physicsClientId=cid)):
        info = p.getJointInfo(robot_id, j, physicsClientId=cid)
        if info[2] != p.JOINT_FIXED:
            mapping[j] = ik_idx
            ik_idx += 1
    return mapping


def solve_ik(
    env: PickAndPlaceEnv,
    target_pos: np.ndarray,
    target_orn: list[float],
    ik_map: dict[int, int],
    lower_limits: list[float],
    upper_limits: list[float],
    joint_ranges: list[float],
    rest_poses: list[float],
) -> np.ndarray:
    """Return arm joint targets from IK, clipped to URDF limits."""
    cid = env._client
    ik_result = p.calculateInverseKinematics(
        env._robot_id, env._ee_link_idx,
        list(target_pos), target_orn,
        lowerLimits=lower_limits,
        upperLimits=upper_limits,
        jointRanges=joint_ranges,
        restPoses=rest_poses,
        maxNumIterations=100,
        residualThreshold=1e-5,
        physicsClientId=cid,
    )
    targets = []
    for ji in env._arm_joint_indices:
        info = p.getJointInfo(env._robot_id, ji, physicsClientId=cid)
        lo, hi = float(info[8]), float(info[9])
        targets.append(float(np.clip(ik_result[ik_map[ji]], lo, hi)))
    return np.array(targets, dtype=np.float32)


def quat_multiply(q1: list[float], q2: list[float]) -> list[float]:
    """Hamilton product of two [x,y,z,w] quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ]


# ---------------------------------------------------------------------------
# Episode tracker (same as manual_control.py)
# ---------------------------------------------------------------------------

class EpisodeTracker:
    def __init__(self, env: PickAndPlaceEnv):
        cid = env._client
        obj_pos  = np.array(p.getBasePositionAndOrientation(env._object_id,  physicsClientId=cid)[0])
        goal_pos = np.array(p.getBasePositionAndOrientation(env._goal_id,    physicsClientId=cid)[0])
        ee_pos   = env._get_end_effector_pose()

        self.step               = 0
        self.ep_reward          = 0.0
        self.prev_ee_obj_dist   = float(np.linalg.norm(ee_pos - obj_pos))
        self.prev_obj_goal_dist = float(np.linalg.norm(obj_pos - goal_pos))
        self.prev_obj_z         = float(obj_pos[2])
        self.prev_grasp         = False
        self.current_grasp      = False
        self.grasp_bonus_given  = False

    def tick(self, env: PickAndPlaceEnv, action: np.ndarray) -> dict:
        cid = env._client
        self.step += 1
        self.current_grasp = env._check_grasp()

        ee_pos   = env._get_end_effector_pose()
        obj_pos  = np.array(p.getBasePositionAndOrientation(env._object_id,  physicsClientId=cid)[0])
        goal_pos = np.array(p.getBasePositionAndOrientation(env._goal_id,    physicsClientId=cid)[0])

        curr_ee_obj_dist   = float(np.linalg.norm(ee_pos - obj_pos))
        curr_obj_goal_dist = float(np.linalg.norm(obj_pos - goal_pos))
        obj_is_lifted      = obj_pos[2] > env._lift_threshold

        r_reach     = env._w_reach * (self.prev_ee_obj_dist - curr_ee_obj_dist)

        r_proximity = env._w_proximity \
            if (curr_ee_obj_dist < env._proximity_threshold and float(action[5]) > 0.5) else 0.0

        r_pregrasp = 0.0
        if curr_ee_obj_dist < env._pregrasp_dist_threshold:
            fc = p.getContactPoints(env._robot_id, env._object_id,
                                    linkIndexA=env._fixed_jaw_link_idx, physicsClientId=cid) or ()
            mc = p.getContactPoints(env._robot_id, env._object_id,
                                    linkIndexA=env._gripper_joint_idx, physicsClientId=cid) or ()
            jaw_force = sum(c[9] for c in fc + mc)
            r_pregrasp = env._w_pregrasp * min(jaw_force / max(env._min_grasp_force, 1e-6), 1.0)

        r_lift  = env._w_lift  * (obj_pos[2] - self.prev_obj_z) if self.current_grasp else 0.0
        r_place = env._w_place * (self.prev_obj_goal_dist - curr_obj_goal_dist) \
                  if (self.current_grasp and obj_is_lifted) else 0.0
        r_reg   = -env._w_action_reg * float(np.linalg.norm(action[:5]))

        r_grasp_bonus = 0.0
        if self.current_grasp and not self.prev_grasp and not self.grasp_bonus_given:
            r_grasp_bonus = env._grasp_bonus
            self.grasp_bonus_given = True

        terminated = False
        r_success  = 0.0
        if self.current_grasp and obj_is_lifted and curr_obj_goal_dist < env._success_threshold:
            r_success  = env._success_bonus
            terminated = True

        r_collision = env._collision_penalty if env._check_collision() else 0.0

        r_drop = env._drop_penalty \
            if (self.grasp_bonus_given and self.prev_grasp and not self.current_grasp) else 0.0

        total = (r_reach + r_proximity + r_pregrasp + r_lift + r_place
                 + r_reg + r_grasp_bonus + r_success + r_collision + r_drop)
        self.ep_reward += total

        self.prev_ee_obj_dist   = curr_ee_obj_dist
        self.prev_obj_goal_dist = curr_obj_goal_dist
        self.prev_obj_z         = float(obj_pos[2])
        self.prev_grasp         = self.current_grasp

        return dict(
            reach=r_reach, proximity=r_proximity, pregrasp=r_pregrasp,
            lift=r_lift, place=r_place, reg=r_reg,
            grasp_bonus=r_grasp_bonus, success=r_success,
            collision=r_collision, drop=r_drop, total=total,
            ee_obj_dist=curr_ee_obj_dist, obj_goal_dist=curr_obj_goal_dist,
            grasping=self.current_grasp, lifted=obj_is_lifted,
            terminated=terminated, truncated=(self.step >= env._max_steps),
            ee_pos=ee_pos,
        )


# ---------------------------------------------------------------------------
# Reset helper
# ---------------------------------------------------------------------------

def do_reset(env: PickAndPlaceEnv) -> EpisodeTracker:
    p.setRealTimeSimulation(0, physicsClientId=env._client)
    env.reset()
    tracker = EpisodeTracker(env)
    p.setRealTimeSimulation(1, physicsClientId=env._client)
    return tracker


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def print_header():
    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║        SO-101 Inverse-Kinematics EE Position Control         ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║  W/S        EE forward / backward  (+Y / −Y)                ║")
    print("║  A/D        EE left    / right      (−X / +X)               ║")
    print("║  R/F        EE up      / down       (+Z / −Z)               ║")
    print("║  Q/E        EE yaw CCW / CW                                 ║")
    print("║  Z/X        EE pitch up / down                              ║")
    print("║  G          close gripper (hold)                            ║")
    print("║  H          open gripper  (hold)                            ║")
    print("║  T          home position                                   ║")
    print("║  N          reset episode                                   ║")
    print("║  Esc        quit                                            ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")
    print("Click the PyBullet window to focus it.\n")


def print_step(step: int, bd: dict, target_pos: np.ndarray, ep_reward: float):
    flags = ("GRASPING " if bd["grasping"] else "") + ("LIFTED" if bd["lifted"] else "")
    ep = bd["ee_pos"]
    print(
        f"\rStep {step:5d} | EE [{ep[0]:+.3f},{ep[1]:+.3f},{ep[2]:+.3f}] "
        f"→ [{target_pos[0]:+.3f},{target_pos[1]:+.3f},{target_pos[2]:+.3f}] | "
        f"{flags:16s} | d_obj={bd['ee_obj_dist']:.3f}m  d_goal={bd['obj_goal_dist']:.3f}m || "
        f"reach={bd['reach']:+.4f}  prox={bd['proximity']:+.4f}  "
        f"pregrasp={bd['pregrasp']:+.4f}  lift={bd['lift']:+.4f}  "
        f"place={bd['place']:+.4f}  reg={bd['reg']:+.5f}  "
        f"grasp+={bd['grasp_bonus']:+.1f}  succ={bd['success']:+.1f}  "
        f"coll={bd['collision']:+.4f}  drop={bd['drop']:+.4f}  "
        f"| STEP={bd['total']:+.4f}  EP={ep_reward:+.2f}",
        end="", flush=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg["env"]
    env_cfg["render"] = True

    env = PickAndPlaceEnv(env_cfg, render=True)
    cid = env._client

    # ── Build IK support data ─────────────────────────────────────────────
    ik_map = build_ik_index_map(env._robot_id, cid)

    lower_limits, upper_limits, joint_ranges, rest_poses = [], [], [], []
    for j in range(p.getNumJoints(env._robot_id, physicsClientId=cid)):
        info = p.getJointInfo(env._robot_id, j, physicsClientId=cid)
        if info[2] == p.JOINT_FIXED:
            continue
        lo, hi = float(info[8]), float(info[9])
        lower_limits.append(lo)
        upper_limits.append(hi)
        joint_ranges.append(hi - lo if hi != lo else 2.0)
        rest_poses.append(0.0)

    home = env._home_config
    for k, ji in enumerate(env._arm_joint_indices):
        if ji in ik_map:
            rest_poses[ik_map[ji]] = home[k]

    # ── Initial state ─────────────────────────────────────────────────────
    tracker = do_reset(env)

    ee_state   = p.getLinkState(env._robot_id, env._ee_link_idx,
                                computeForwardKinematics=True, physicsClientId=cid)
    target_pos = np.array(ee_state[4], dtype=np.float64)
    target_orn = list(ee_state[5])

    pos_step   = 0.008   # m per loop tick
    angle_step = 0.03    # rad per loop tick
    gripper_cmd = 0.0

    POS_X_LIM = (-0.30, 0.30)
    POS_Y_LIM = ( 0.05, 0.45)
    POS_Z_LIM = ( 0.63, 0.80)

    ctrl_dt = env._sim_timestep * env._n_substeps

    print_header()

    try:
        while True:
            t0   = time.perf_counter()
            keys = p.getKeyboardEvents(physicsClientId=cid)

            # ── Quit ──────────────────────────────────────────────────
            if KEY_ESC in keys and keys[KEY_ESC] & p.KEY_WAS_TRIGGERED:
                break

            # ── Reset ─────────────────────────────────────────────────
            if KEY_N in keys and keys[KEY_N] & p.KEY_WAS_TRIGGERED:
                tracker = do_reset(env)
                gripper_cmd = 0.0
                ee_state   = p.getLinkState(env._robot_id, env._ee_link_idx,
                                            computeForwardKinematics=True, physicsClientId=cid)
                target_pos = np.array(ee_state[4], dtype=np.float64)
                target_orn = list(ee_state[5])
                print("\n--- Episode reset ---\n")

            # ── Home ──────────────────────────────────────────────────
            if KEY_T in keys and keys[KEY_T] & p.KEY_WAS_TRIGGERED:
                for k, ji in enumerate(env._arm_joint_indices):
                    p.resetJointState(env._robot_id, ji, targetValue=home[k],
                                      targetVelocity=0.0, physicsClientId=cid)
                    p.setJointMotorControl2(env._robot_id, ji, p.POSITION_CONTROL,
                                            targetPosition=home[k], force=150.0, physicsClientId=cid)
                ee_state   = p.getLinkState(env._robot_id, env._ee_link_idx,
                                            computeForwardKinematics=True, physicsClientId=cid)
                target_pos = np.array(ee_state[4], dtype=np.float64)
                target_orn = list(ee_state[5])
                print("\n--- Homed ---\n")

            # ── EE translation ────────────────────────────────────────
            if KEY_W in keys and keys[KEY_W] & p.KEY_IS_DOWN: target_pos[1] += pos_step
            if KEY_S in keys and keys[KEY_S] & p.KEY_IS_DOWN: target_pos[1] -= pos_step
            if KEY_A in keys and keys[KEY_A] & p.KEY_IS_DOWN: target_pos[0] -= pos_step
            if KEY_D in keys and keys[KEY_D] & p.KEY_IS_DOWN: target_pos[0] += pos_step
            if KEY_R in keys and keys[KEY_R] & p.KEY_IS_DOWN: target_pos[2] += pos_step
            if KEY_F in keys and keys[KEY_F] & p.KEY_IS_DOWN: target_pos[2] -= pos_step

            target_pos[0] = float(np.clip(target_pos[0], *POS_X_LIM))
            target_pos[1] = float(np.clip(target_pos[1], *POS_Y_LIM))
            target_pos[2] = float(np.clip(target_pos[2], *POS_Z_LIM))

            # ── EE orientation ────────────────────────────────────────
            if KEY_Q in keys and keys[KEY_Q] & p.KEY_IS_DOWN:
                target_orn = quat_multiply(p.getQuaternionFromEuler([0, 0,  angle_step]), target_orn)
            if KEY_E in keys and keys[KEY_E] & p.KEY_IS_DOWN:
                target_orn = quat_multiply(p.getQuaternionFromEuler([0, 0, -angle_step]), target_orn)
            if KEY_Z in keys and keys[KEY_Z] & p.KEY_IS_DOWN:
                target_orn = quat_multiply(p.getQuaternionFromEuler([ angle_step, 0, 0]), target_orn)
            if KEY_X in keys and keys[KEY_X] & p.KEY_IS_DOWN:
                target_orn = quat_multiply(p.getQuaternionFromEuler([-angle_step, 0, 0]), target_orn)

            q = np.array(target_orn)
            target_orn = (q / np.linalg.norm(q)).tolist()

            # ── Gripper ───────────────────────────────────────────────
            if KEY_G in keys and keys[KEY_G] & p.KEY_IS_DOWN:
                gripper_cmd = 1.0
            elif KEY_H in keys and keys[KEY_H] & p.KEY_IS_DOWN:
                gripper_cmd = 0.0

            # ── IK → delta_q → action → apply ────────────────────────
            ik_targets = solve_ik(env, target_pos, target_orn, ik_map,
                                  lower_limits, upper_limits, joint_ranges, rest_poses)
            current_q  = np.array([p.getJointState(env._robot_id, ji, physicsClientId=cid)[0]
                                    for ji in env._arm_joint_indices], dtype=np.float32)
            delta_q    = np.clip(ik_targets - current_q, -env._max_delta_q, env._max_delta_q)
            action     = np.append(delta_q, gripper_cmd).astype(np.float32)

            env._apply_action(action)
            bd = tracker.tick(env, action)
            print_step(tracker.step, bd, target_pos, tracker.ep_reward)

            # ── Episode end ───────────────────────────────────────────
            if bd["terminated"] or bd["truncated"]:
                result = "SUCCESS!" if bd["success"] else \
                         ("truncated" if bd["truncated"] else "failed")
                print(f"\n--- {result} | Steps: {tracker.step} | "
                      f"Total reward: {tracker.ep_reward:.2f} ---\n")
                tracker = do_reset(env)
                gripper_cmd = 0.0
                ee_state   = p.getLinkState(env._robot_id, env._ee_link_idx,
                                            computeForwardKinematics=True, physicsClientId=cid)
                target_pos = np.array(ee_state[4], dtype=np.float64)
                target_orn = list(ee_state[5])

            # ── Rate-limit ────────────────────────────────────────────
            elapsed = time.perf_counter() - t0
            rem = ctrl_dt - elapsed
            if rem > 0:
                time.sleep(rem)

    except KeyboardInterrupt:
        pass

    p.setRealTimeSimulation(0, physicsClientId=cid)
    env.close()
    print("\nBye!")


if __name__ == "__main__":
    main()
