"""Manual joint-space control for the SO-101 pick-and-place environment.

Uses PyBullet real-time simulation so physics runs continuously in the
background — no gaps between control steps.

Key bindings (click the PyBullet window to focus it):
  1-5      select active joint (shoulder_pan → wrist_roll)
  D / →    increase selected joint angle
  A / ←    decrease selected joint angle
  G        close gripper (hold)
  H        open gripper  (hold)
  R        reset episode
  Q / Esc  quit
"""

from __future__ import annotations

import time
import yaml
import numpy as np
import pybullet as p

from environment import PickAndPlaceEnv

# ---------------------------------------------------------------------------
# PyBullet key codes
# ---------------------------------------------------------------------------
KEY_LEFT  = 65295
KEY_RIGHT = 65296
KEY_A, KEY_D = ord("a"), ord("d")
KEY_G, KEY_H = ord("g"), ord("h")
KEY_R, KEY_Q = ord("r"), ord("q")
KEY_ESC = 27
KEY_1, KEY_2, KEY_3, KEY_4, KEY_5 = ord("1"), ord("2"), ord("3"), ord("4"), ord("5")

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


# ---------------------------------------------------------------------------
# Episode state tracker
# Mirrors what env.step() tracks internally, but driven by our own loop.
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
        """Read PyBullet state, compute reward breakdown, advance trackers."""
        cid = env._client
        self.step += 1
        self.current_grasp = env._check_grasp()

        ee_pos   = env._get_end_effector_pose()
        obj_pos  = np.array(p.getBasePositionAndOrientation(env._object_id,  physicsClientId=cid)[0])
        goal_pos = np.array(p.getBasePositionAndOrientation(env._goal_id,    physicsClientId=cid)[0])

        curr_ee_obj_dist   = float(np.linalg.norm(ee_pos - obj_pos))
        curr_obj_goal_dist = float(np.linalg.norm(obj_pos - goal_pos))
        obj_is_lifted      = obj_pos[2] > env._lift_threshold

        # 1. Reaching
        r_reach = env._w_reach * (self.prev_ee_obj_dist - curr_ee_obj_dist)

        # 1b. Proximity + closing
        r_proximity = 0.0
        if curr_ee_obj_dist < env._proximity_threshold and float(action[5]) > 0.5:
            r_proximity = env._w_proximity

        # Jaw contact force — always measured, used by pregrasp reward + display
        fc_all = p.getContactPoints(env._robot_id, env._object_id,
                                    linkIndexA=env._fixed_jaw_link_idx, physicsClientId=cid) or ()
        mc_all = p.getContactPoints(env._robot_id, env._object_id,
                                    linkIndexA=env._gripper_joint_idx, physicsClientId=cid) or ()
        jaw_force_n    = float(sum(c[9] for c in fc_all + mc_all))           # raw Newtons
        jaw_force_norm = float(min(jaw_force_n / env._contact_force_max, 1.0))  # ft observation [0,1]

        # 1c. Pre-grasp contact
        r_pregrasp = 0.0
        if curr_ee_obj_dist < env._pregrasp_dist_threshold:
            r_pregrasp = env._w_pregrasp * min(jaw_force_n / max(env._min_grasp_force, 1e-6), 1.0)

        # 2a. Lift
        r_lift = env._w_lift * (obj_pos[2] - self.prev_obj_z) if self.current_grasp else 0.0

        # 2b. Place
        r_place = env._w_place * (self.prev_obj_goal_dist - curr_obj_goal_dist) \
                  if (self.current_grasp and obj_is_lifted) else 0.0

        # 3. Action regularisation
        r_reg = -env._w_action_reg * float(np.linalg.norm(action[:5]))

        # 4. First grasp bonus
        r_grasp_bonus = 0.0
        if self.current_grasp and not self.prev_grasp and not self.grasp_bonus_given:
            r_grasp_bonus = env._grasp_bonus
            self.grasp_bonus_given = True

        # 5. Success
        r_success = 0.0
        terminated = False
        if self.current_grasp and obj_is_lifted and curr_obj_goal_dist < env._success_threshold:
            r_success = env._success_bonus
            terminated = True

        # 6. Collision
        r_collision = env._collision_penalty if env._check_collision() else 0.0

        # 7. Drop
        r_drop = 0.0
        if self.grasp_bonus_given and self.prev_grasp and not self.current_grasp:
            r_drop = env._drop_penalty

        total = (r_reach + r_proximity + r_pregrasp + r_lift + r_place
                 + r_reg + r_grasp_bonus + r_success + r_collision + r_drop)
        self.ep_reward += total

        # Advance trackers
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
            jaw_force_n=jaw_force_n, jaw_force_norm=jaw_force_norm,
            terminated=terminated,
            truncated=(self.step >= env._max_steps),
        )


# ---------------------------------------------------------------------------
# Reset helper — disable real-time sim during reset, re-enable after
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
    print("║           SO-101 Manual Joint-Space Control                  ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║  1-5        select joint (pan/lift/elbow/wrist_f/wrist_r)   ║")
    print("║  D / →      increase joint angle                            ║")
    print("║  A / ←      decrease joint angle                            ║")
    print("║  G          close gripper (hold)                            ║")
    print("║  H          open gripper  (hold)                            ║")
    print("║  R          reset episode                                   ║")
    print("║  Q / Esc    quit                                            ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")
    print("Click the PyBullet window to focus it.\n")


def print_step(step: int, joint_name: str, bd: dict, ep_reward: float):
    flags = ("GRASPING " if bd["grasping"] else "") + ("LIFTED" if bd["lifted"] else "")
    print(
        f"\rStep {step:5d} | {joint_name:13s} | {flags:16s} | "
        f"d_obj={bd['ee_obj_dist']:.3f}m  d_goal={bd['obj_goal_dist']:.3f}m | "
        f"jaw={bd['jaw_force_n']:5.2f}N  ft={bd['jaw_force_norm']:.3f} || "
        f"reach={bd['reach']:+.4f}  "
        f"prox={bd['proximity']:+.4f}  "
        f"pregrasp={bd['pregrasp']:+.4f}  "
        f"lift={bd['lift']:+.4f}  "
        f"place={bd['place']:+.4f}  "
        f"reg={bd['reg']:+.5f}  "
        f"grasp+={bd['grasp_bonus']:+.1f}  "
        f"succ={bd['success']:+.1f}  "
        f"coll={bd['collision']:+.4f}  "
        f"drop={bd['drop']:+.4f}  "
        f"| STEP={bd['total']:+.4f}  EP={ep_reward:+.2f}",
        end="", flush=True,
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    env_cfg = cfg["env"]
    env_cfg["render"] = True

    env     = PickAndPlaceEnv(env_cfg, render=True)
    tracker = do_reset(env)

    active_joint = 0
    gripper_cmd  = 0.0

    print_header()

    # Control rate: match the env's action frequency
    ctrl_dt = env._sim_timestep * env._n_substeps   # 1/60 s ≈ 16.7 ms

    try:
        while True:
            t0   = time.perf_counter()
            keys = p.getKeyboardEvents(physicsClientId=env._client)

            # ── Quit ──────────────────────────────────────────────────
            if (KEY_ESC in keys and keys[KEY_ESC] & p.KEY_WAS_TRIGGERED) or \
               (KEY_Q   in keys and keys[KEY_Q]   & p.KEY_WAS_TRIGGERED):
                break

            # ── Joint selection ───────────────────────────────────────
            for key, idx in [(KEY_1,0),(KEY_2,1),(KEY_3,2),(KEY_4,3),(KEY_5,4)]:
                if key in keys and keys[key] & p.KEY_WAS_TRIGGERED:
                    active_joint = idx
                    print(f"\n  Active joint → {JOINT_NAMES[active_joint]}")

            # ── Reset ─────────────────────────────────────────────────
            if KEY_R in keys and keys[KEY_R] & p.KEY_WAS_TRIGGERED:
                tracker = do_reset(env)
                gripper_cmd = 0.0
                print("\n--- Episode reset ---\n")

            # ── Gripper ───────────────────────────────────────────────
            if KEY_G in keys and keys[KEY_G] & p.KEY_IS_DOWN:
                gripper_cmd = 1.0
            elif KEY_H in keys and keys[KEY_H] & p.KEY_IS_DOWN:
                gripper_cmd = 0.0

            # ── Joint delta ───────────────────────────────────────────
            delta_q = np.zeros(5, dtype=np.float32)
            go_pos  = (KEY_D     in keys and keys[KEY_D]     & p.KEY_IS_DOWN) or \
                      (KEY_RIGHT in keys and keys[KEY_RIGHT] & p.KEY_IS_DOWN)
            go_neg  = (KEY_A     in keys and keys[KEY_A]     & p.KEY_IS_DOWN) or \
                      (KEY_LEFT  in keys and keys[KEY_LEFT]  & p.KEY_IS_DOWN)

            if go_pos:
                delta_q[active_joint] =  env._max_delta_q
            elif go_neg:
                delta_q[active_joint] = -env._max_delta_q

            action = np.append(delta_q, gripper_cmd).astype(np.float32)

            # ── Apply command + read reward ───────────────────────────
            env._apply_action(action)
            bd = tracker.tick(env, action)
            print_step(tracker.step, JOINT_NAMES[active_joint], bd, tracker.ep_reward)

            # ── Episode end ───────────────────────────────────────────
            if bd["terminated"] or bd["truncated"]:
                result = "SUCCESS!" if bd["success"] else \
                         ("truncated" if bd["truncated"] else "failed")
                print(f"\n--- {result} | Steps: {tracker.step} | "
                      f"Total reward: {tracker.ep_reward:.2f} ---\n")
                tracker = do_reset(env)
                gripper_cmd = 0.0

            # ── Rate-limit to ctrl_dt ─────────────────────────────────
            elapsed = time.perf_counter() - t0
            rem     = ctrl_dt - elapsed
            if rem > 0:
                time.sleep(rem)

    except KeyboardInterrupt:
        pass

    p.setRealTimeSimulation(0, physicsClientId=env._client)
    env.close()
    print("\nBye!")


if __name__ == "__main__":
    main()
