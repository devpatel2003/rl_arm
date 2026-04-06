"""Xbox controller IK control for the SO-101 pick-and-place environment.

Uses PyBullet real-time simulation with pygame reading the Xbox controller.
Physics runs continuously in the background; this loop only sets joint targets.

Controller mapping (Linux joy_node / xpad defaults):
  Left  stick  Y        EE forward / backward  (+X / -X world)
  Left  stick  X        EE right   / left      (-Y / +Y world)
  Right stick  Y        EE up      / down       (+Z / -Z world)
  RT  (right trigger)   wrist_roll CW   (positive velocity)
  LT  (left  trigger)   wrist_roll CCW  (negative velocity)
  LB  (button 4)        close gripper
  RB  (button 5)        open  gripper
  Y  (button 3)         toggle mode  (vertical ↔ horizontal)
  A  (button 0)         return to home position
  B  (button 1)         reset episode
  Start / Menu button   quit

Modes:
  Mode 1 — vertical   : gripper pointing straight down (fixed orientation)
  Mode 2 — horizontal : gripper horizontal, yaw tracks toward target XY;
                        Z floor raised to avoid IK failure near singularities

Axis / button indices assume standard Xbox controller on Linux (xpad/hid-generic).
If sticks feel inverted or swapped, flip the sign or swap AX_LX ↔ AX_RX etc. below.
"""

from __future__ import annotations

import sys
import time
import yaml
import numpy as np
import pybullet as p

try:
    import pygame
except ImportError:
    sys.exit("pygame is required:  pip install pygame")

from environment import PickAndPlaceEnv

# ---------------------------------------------------------------------------
# Pygame axis / button indices (Xbox controller on Linux, xpad driver)
# ---------------------------------------------------------------------------
#   Axis 0 = left  stick X   (-1=left,  +1=right)
#   Axis 1 = left  stick Y   (-1=up,    +1=down)
#   Axis 2 = left  trigger   (-1=released, +1=fully pressed)
#   Axis 3 = right stick X   (-1=left,  +1=right)  [not used]
#   Axis 4 = right stick Y   (-1=up,    +1=down)
#   Axis 5 = right trigger   (-1=released, +1=fully pressed)
AX_LX  = 1 #0
AX_LY  = 0 #1
AX_LT  = 2
AX_RY  = 4
AX_RT  = 5

BTN_A     = 0
BTN_B     = 1
BTN_X     = 2
BTN_Y     = 3
BTN_LB    = 4
BTN_RB    = 5
BTN_BACK  = 6
BTN_START = 7

DEADZONE = 0.12

# Motion scales (per second)
POS_SPEED    = 0.15   # m/s  EE XY
Z_SPEED      = 0.12   # m/s  EE Z
ROLL_SPEED   = 2.0    # rad/s  wrist_roll via triggers
GRIPPER_RATE = 2.0    # full-range/s for gripper open/close via LB/RB

# Workspace limits (world frame)
POS_X_LIM      = (-0.30, 0.30)
POS_Y_LIM      = ( 0.05, 0.45)
POS_Z_LIM_M1   = ( 0.63, 0.85)   # Mode 1 (vertical)
POS_Z_LIM_M2   = ( 0.66, 0.85)   # Mode 2 (horizontal) — floor raised

MODE_VERTICAL   = 1
MODE_HORIZONTAL = 2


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


# ---------------------------------------------------------------------------
# Orientation helpers
# ---------------------------------------------------------------------------

def vertical_orientation() -> list[float]:
    """Quaternion for gripper pointing straight down (EE -Z ≈ world -Z).

    This is a 90° rotation around the world X axis so the gripper's
    forward axis points toward -Z.  Adjust if the EE frame differs.
    """
    return list(p.getQuaternionFromEuler([np.pi, 0.0, 0.0]))


def horizontal_orientation(target_pos: np.ndarray,
                           base_xy: np.ndarray) -> list[float]:
    """Quaternion for gripper horizontal, yaw pointing from base toward target XY."""
    dx = target_pos[0] - base_xy[0]
    dy = target_pos[1] - base_xy[1]
    yaw = float(np.arctan2(dy, dx))
    # Pitch 90° down from vertical → gripper horizontal; yaw tracks target
    return list(p.getQuaternionFromEuler([np.pi, np.pi / 2.0, yaw]))


# ---------------------------------------------------------------------------
# Reset helper
# ---------------------------------------------------------------------------

def do_reset(env: PickAndPlaceEnv) -> None:
    p.setRealTimeSimulation(0, physicsClientId=env._client)
    env.reset()
    p.setRealTimeSimulation(1, physicsClientId=env._client)


def go_home(env: PickAndPlaceEnv, cid: int) -> tuple[np.ndarray, list[float]]:
    """Snap joints to home config and return updated EE pos/orn."""
    home = env._home_config
    for k, ji in enumerate(env._arm_joint_indices):
        p.resetJointState(env._robot_id, ji, targetValue=home[k],
                          targetVelocity=0.0, physicsClientId=cid)
        p.setJointMotorControl2(env._robot_id, ji, p.POSITION_CONTROL,
                                targetPosition=home[k], force=150.0,
                                physicsClientId=cid)
    ee_state = p.getLinkState(env._robot_id, env._ee_link_idx,
                              computeForwardKinematics=True, physicsClientId=cid)
    return np.array(ee_state[4], dtype=np.float64), list(ee_state[5])


# ---------------------------------------------------------------------------
# Controller helpers
# ---------------------------------------------------------------------------

def deadzone(v: float, dz: float = DEADZONE) -> float:
    if abs(v) < dz:
        return 0.0
    return np.sign(v) * (abs(v) - dz) / (1.0 - dz)


def trigger_value(js: pygame.joystick.JoystickType, axis: int) -> float:
    """Normalize trigger from [-1, +1] → [0, 1]. Returns 0 if axis absent."""
    if js.get_numaxes() <= axis:
        return 0.0
    return float(np.clip((js.get_axis(axis) + 1.0) * 0.5, 0.0, 1.0))


def was_pressed(events: list, button: int) -> bool:
    """True if button-down event fired this tick."""
    return any(
        e.type == pygame.JOYBUTTONDOWN and e.button == button
        for e in events
    )


def is_held(js: pygame.joystick.JoystickType, button: int) -> bool:
    if js.get_numbuttons() <= button:
        return False
    return bool(js.get_button(button))


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

MODE_NAMES = {MODE_VERTICAL: "VERTICAL ", MODE_HORIZONTAL: "HORIZONTAL"}


def print_header(js_name: str):
    print(f"\n╔══════════════════════════════════════════════════════════════╗")
    print(f"║   SO-101 Xbox IK Control  —  {js_name[:32]:<32s}  ║")
    print(f"╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Left  stick Y   EE forward / backward  (+X / -X)           ║")
    print(f"║  Left  stick X   EE right   / left      (-Y / +Y)           ║")
    print(f"║  Right stick Y   EE up / down            (+Z / -Z)          ║")
    print(f"║  RT              wrist_roll CW                               ║")
    print(f"║  LT              wrist_roll CCW                              ║")
    print(f"║  LB              close gripper                               ║")
    print(f"║  RB              open  gripper                               ║")
    print(f"║  Y               toggle mode  (vertical ↔ horizontal)       ║")
    print(f"║  A               return to home position                     ║")
    print(f"║  B               reset episode                               ║")
    print(f"║  Start           quit                                        ║")
    print(f"╚══════════════════════════════════════════════════════════════╝\n")




# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ── Init pygame + controller ──────────────────────────────────────────
    pygame.init()
    pygame.joystick.init()

    if pygame.joystick.get_count() < 1:
        sys.exit("No joystick detected. Plug in the Xbox controller and try again.")

    js = pygame.joystick.Joystick(0)
    js.init()
    print(f"[OK] Controller: {js.get_name()}  "
          f"axes={js.get_numaxes()}  buttons={js.get_numbuttons()}")

    # ── Load env ──────────────────────────────────────────────────────────
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg["env"]
    env_cfg["render"] = True

    env = PickAndPlaceEnv(env_cfg, render=True)
    cid = env._client

    # Robot base XY for yaw-tracking in horizontal mode
    base_xy = np.array(env._robot_base_pos[:2], dtype=np.float64)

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

    # Wrist_roll joint limits (arm joint index 4)
    wrist_roll_ji = env._arm_joint_indices[4]
    wr_info = p.getJointInfo(env._robot_id, wrist_roll_ji, physicsClientId=cid)
    wrist_roll_lo = float(wr_info[8])
    wrist_roll_hi = float(wr_info[9])

    # ── Initial state ─────────────────────────────────────────────────────
    do_reset(env)
    target_pos, target_orn = go_home(env, cid)
    ep_step = 0

    gripper_cmd       = 0.0
    mode              = MODE_VERTICAL
    ctrl_dt           = env._sim_timestep * env._n_substeps
    wrist_roll_target = float(p.getJointState(env._robot_id, wrist_roll_ji,
                                              physicsClientId=cid)[0])

    print_header(js.get_name())
    print(f"  Starting in {'VERTICAL' if mode == MODE_VERTICAL else 'HORIZONTAL'} mode.  "
          f"Press Y to switch.\n")

    try:
        while True:
            t0 = time.perf_counter()

            # ── Pump pygame events ────────────────────────────────────
            events = pygame.event.get()
            for e in events:
                if e.type == pygame.QUIT:
                    raise KeyboardInterrupt

            # ── Quit ──────────────────────────────────────────────────
            if was_pressed(events, BTN_START):
                break

            # ── Reset episode: B ──────────────────────────────────────
            if was_pressed(events, BTN_B):
                do_reset(env)
                ep_step = 0
                gripper_cmd = 0.0
                target_pos, target_orn = go_home(env, cid)
                wrist_roll_target = float(p.getJointState(env._robot_id, wrist_roll_ji,
                                                          physicsClientId=cid)[0])
                print("\n--- Episode reset ---\n")

            # ── Home: A ───────────────────────────────────────────────
            if was_pressed(events, BTN_A):
                target_pos, target_orn = go_home(env, cid)
                wrist_roll_target = float(p.getJointState(env._robot_id, wrist_roll_ji,
                                                          physicsClientId=cid)[0])
                print("\n--- Homed ---\n")

            # ── Mode toggle: Y ────────────────────────────────────────
            if was_pressed(events, BTN_Y):
                mode = MODE_HORIZONTAL if mode == MODE_VERTICAL else MODE_VERTICAL
                print(f"\n  Mode → {'VERTICAL' if mode == MODE_VERTICAL else 'HORIZONTAL'}\n")

            # ── Read sticks ───────────────────────────────────────────
            lx = deadzone(float(js.get_axis(AX_LX))) if js.get_numaxes() > AX_LX else 0.0
            ly = deadzone(float(js.get_axis(AX_LY))) if js.get_numaxes() > AX_LY else 0.0
            ry = deadzone(float(js.get_axis(AX_RY))) if js.get_numaxes() > AX_RY else 0.0

            lt = trigger_value(js, AX_LT)
            rt = trigger_value(js, AX_RT)

            # ── Update EE target position ─────────────────────────────
            # Left stick Y up   (ly < 0) → +X (forward)
            # Left stick X right (lx > 0) → -Y (right)
            # Right stick Y up  (ry < 0) → +Z (up)
            target_pos[0] += -ly * POS_SPEED * ctrl_dt
            target_pos[1] += -lx * POS_SPEED * ctrl_dt
            target_pos[2] += -ry * Z_SPEED   * ctrl_dt

            # Apply workspace limits (Z limit depends on mode)
            z_lim = POS_Z_LIM_M1 if mode == MODE_VERTICAL else POS_Z_LIM_M2
            target_pos[0] = float(np.clip(target_pos[0], *POS_X_LIM))
            target_pos[1] = float(np.clip(target_pos[1], *POS_Y_LIM))
            target_pos[2] = float(np.clip(target_pos[2], *z_lim))

            # ── Target orientation based on mode ──────────────────────
            if mode == MODE_VERTICAL:
                target_orn = vertical_orientation()
            else:
                target_orn = horizontal_orientation(target_pos, base_xy)

            # ── Wrist roll: RT = CW (+), LT = CCW (-) ─────────────────
            wrist_roll_target = float(np.clip(
                wrist_roll_target + (rt - lt) * ROLL_SPEED * ctrl_dt,
                wrist_roll_lo, wrist_roll_hi,
            ))

            # ── Gripper: LB closes, RB opens ─────────────────────────
            if is_held(js, BTN_LB):
                gripper_cmd = float(np.clip(gripper_cmd + GRIPPER_RATE * ctrl_dt, 0.0, 1.0))
            if is_held(js, BTN_RB):
                gripper_cmd = float(np.clip(gripper_cmd - GRIPPER_RATE * ctrl_dt, 0.0, 1.0))

            # ── IK → delta_q → apply ──────────────────────────────────
            ik_targets = solve_ik(env, target_pos, target_orn, ik_map,
                                  lower_limits, upper_limits, joint_ranges, rest_poses)
            current_q  = np.array([p.getJointState(env._robot_id, ji, physicsClientId=cid)[0]
                                    for ji in env._arm_joint_indices], dtype=np.float32)
            delta_q    = np.clip(ik_targets - current_q, -env._max_delta_q, env._max_delta_q)

            # Override wrist_roll (joint 4) with absolute target (prevents constraint-induced drift)
            current_wr = float(p.getJointState(env._robot_id, wrist_roll_ji, physicsClientId=cid)[0])
            delta_q[4] = float(np.clip(wrist_roll_target - current_wr, -env._max_delta_q, env._max_delta_q))

            action = np.append(delta_q, gripper_cmd).astype(np.float32)

            env._apply_action(action)
            env._update_grasp_constraint()
            env._current_grasp = env._check_grasp()
            env._current_step  = ep_step
            env._compute_reward(action)   # triggers debug_reward print; updates distance trackers
            ep_step += 1

            # ── Success detection ─────────────────────────────────────
            obj_pos_w  = np.array(p.getBasePositionAndOrientation(
                             env._object_id, physicsClientId=cid)[0])
            goal_pos_w = np.array(p.getBasePositionAndOrientation(
                             env._goal_id, physicsClientId=cid)[0])
            d_goal = float(np.linalg.norm(obj_pos_w - goal_pos_w))
            if d_goal < env._success_threshold:
                print(f"\n--- SUCCESS! Steps: {ep_step} ---\n")
                do_reset(env)
                ep_step = 0
                gripper_cmd = 0.0
                target_pos, target_orn = go_home(env, cid)

            # ── Rate-limit ────────────────────────────────────────────
            elapsed = time.perf_counter() - t0
            rem = ctrl_dt - elapsed
            if rem > 0:
                time.sleep(rem)

    except KeyboardInterrupt:
        pass

    p.setRealTimeSimulation(0, physicsClientId=cid)
    env.close()
    pygame.joystick.quit()
    pygame.quit()
    print("\nBye!")


if __name__ == "__main__":
    main()
