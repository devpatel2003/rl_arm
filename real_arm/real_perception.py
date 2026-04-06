"""RealSense D435i camera + ArUco 4×4_50 perception for real-robot deployment.

Detects three ArUco markers and returns object / goal positions expressed in
the robot-base coordinate frame so they can be dropped directly into the
training-compatible observation vector.

Coordinate frame convention (matches simulation)
-------------------------------------------------
    origin : URDF world-link centre  (physical robot base mount)
    +Y     : forward  (direction the arm faces / workspace)
    +X     : right    (when facing the robot from the front)
    +Z     : up

Transform chain
---------------
    camera  →  base-marker frame  →  robot-base frame
                    (ArUco)             (T_robot_marker)

    T_robot_camera = T_robot_marker  @  inv(T_camera_marker)

    p_robot = T_robot_camera @ [p_cam; 1]

``T_robot_marker`` encodes the rigid offset from the ArUco base marker to the
robot-base origin.  Build it with :func:`build_T_robot_marker` from the values
measured during calibration (see ``deploy_config.yaml`` for instructions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import cv2.aruco as aruco
import numpy as np
import pyrealsense2 as rs  # type: ignore[import]

# ── Marker dictionary ─────────────────────────────────────────────────────────
_ARUCO_DICT_ID = aruco.DICT_4X4_50


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class PerceptionResult:
    """Positions and visibility flags for one camera frame."""

    obj_pos: Optional[np.ndarray]   # shape (3,) float32, robot-base frame; None if never seen
    goal_pos: Optional[np.ndarray]  # shape (3,) float32, robot-base frame; None if never seen
    obj_visible: bool               # True  → position updated this frame
    goal_visible: bool              # True  → position updated this frame
    base_visible: bool              # True  → coordinate frame is fresh
    debug_frame: Optional[np.ndarray] = field(default=None, repr=False)  # BGR overlay


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_T_robot_marker(
    marker_pos_in_robot: list[float] | np.ndarray,
    marker_rpy_in_robot: list[float] | np.ndarray,
) -> np.ndarray:
    """Build the 4×4 rigid transform from marker frame to robot-base frame.

    Parameters
    ----------
    marker_pos_in_robot : array-like, shape (3,)
        Position of the ArUco marker centre expressed in the robot-base frame
        [x_right, y_forward, z_up], in metres.
        Measure physically: "the marker centre is X m to the right, Y m
        forward, Z m above the robot URDF origin."

    marker_rpy_in_robot : array-like, shape (3,)
        Roll/pitch/yaw (radians) describing how the marker frame is rotated
        relative to the robot-base frame.  Use [0, 0, 0] when the marker is
        placed flat on a horizontal surface with its printed X-edge aligned
        with the robot's +X direction.  Add a yaw offset if the marker is
        rotated in-plane.

        ArUco Z-axis always points toward the camera (= +Z up when the camera
        is overhead), so a flat marker on a horizontal table requires no roll
        or pitch correction.

    Returns
    -------
    np.ndarray, shape (4, 4)
        Homogeneous transform  T_robot_marker  such that
        ``p_robot = T_robot_marker @ [p_marker; 1]``.
    """
    rpy = np.asarray(marker_rpy_in_robot, dtype=np.float64)
    # Build rotation from RPY (extrinsic XYZ = intrinsic ZYX)
    R, _ = cv2.Rodrigues(np.array([0.0, 0.0, rpy[2]]))  # yaw first
    Ry, _ = cv2.Rodrigues(np.array([0.0, rpy[1], 0.0]))
    Rx, _ = cv2.Rodrigues(np.array([rpy[0], 0.0, 0.0]))
    R_total = R @ Ry @ Rx

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_total
    T[:3, 3] = np.asarray(marker_pos_in_robot, dtype=np.float64)
    return T


def _rvec_tvec_to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Pack an ArUco (rvec, tvec) pair into a 4×4 homogeneous matrix."""
    R, _ = cv2.Rodrigues(rvec.flatten())
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


def _marker_obj_pts(marker_size_m: float) -> np.ndarray:
    """3-D corner coordinates of a square marker in the marker's own frame."""
    h = marker_size_m / 2.0
    return np.array(
        [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
        dtype=np.float32,
    )


# ── Camera ────────────────────────────────────────────────────────────────────

class RealSenseCamera:
    """Thin wrapper around the RealSense D435i colour stream.

    Parameters
    ----------
    width, height : int
        Capture resolution (default 640×480).
    fps : int
        Frame rate (default 30).
    """

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self._pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self._pipe.start(cfg)

        intr = (
            profile.get_stream(rs.stream.color)
            .as_video_stream_profile()
            .get_intrinsics()
        )
        self.K: np.ndarray = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.dist: np.ndarray = np.array(intr.coeffs, dtype=np.float64)

    def grab(self) -> np.ndarray:
        """Block until the next colour frame and return it as a BGR uint8 array."""
        frames = self._pipe.wait_for_frames()
        return np.asanyarray(frames.get_color_frame().get_data())

    def stop(self) -> None:
        """Stop the RealSense pipeline."""
        self._pipe.stop()


# ── Main perception class ─────────────────────────────────────────────────────

class ArucoPerception:
    """Detect ArUco markers and return world-frame positions each frame.

    The coordinate frame is anchored to the fixed base marker (``base_id``).
    Object and goal positions fall back to their last-seen values when the
    respective marker is temporarily occluded.

    Parameters
    ----------
    camera : RealSenseCamera
    base_id, obj_id, goal_id : int
        ArUco marker IDs for the base reference, object, and goal respectively.
    T_robot_marker : np.ndarray, shape (4, 4)
        Rigid transform from base-marker frame to robot-base frame.
        Build with :func:`build_T_robot_marker`.
    marker_size_m : float
        Physical side length of all markers in metres.
    debug_vis : bool
        If True, annotate the camera frame with axes and IDs and attach it to
        the returned :class:`PerceptionResult`.
    """

    def __init__(
        self,
        camera: RealSenseCamera,
        base_id: int,
        obj_id: int,
        goal_id: int,
        T_robot_marker: np.ndarray,
        marker_size_m: float = 0.05,
        debug_vis: bool = False,
    ) -> None:
        self._cam = camera
        self._base_id = base_id
        self._obj_id = obj_id
        self._goal_id = goal_id
        self._T_robot_marker = np.asarray(T_robot_marker, dtype=np.float64)  # (4,4)
        self._marker_size = marker_size_m
        self._debug = debug_vis
        self._obj_pts = _marker_obj_pts(marker_size_m)

        adict = aruco.getPredefinedDictionary(_ARUCO_DICT_ID)
        params = aruco.DetectorParameters()
        self._detector = aruco.ArucoDetector(adict, params)

        # Cached transform (updated whenever the base marker is visible)
        self._T_robot_camera: Optional[np.ndarray] = None  # (4, 4) or None

        # Last-known robot-frame positions (persist when marker is occluded)
        self._last_obj: Optional[np.ndarray] = None
        self._last_goal: Optional[np.ndarray] = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _cam_to_robot(self, p_cam: np.ndarray) -> np.ndarray:
        """Transform a 3-D point from camera frame to robot-base frame."""
        assert self._T_robot_camera is not None, (
            "Base marker not yet detected — cannot transform to robot frame."
        )
        p_h = np.append(p_cam.flatten(), 1.0)
        return (self._T_robot_camera @ p_h)[:3].astype(np.float32)

    def _estimate_pose(
        self, corners_i: np.ndarray
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Run solvePnP for a single detected marker.

        Returns (rvec, tvec) on success, or None if solvePnP fails.
        """
        img_pts = corners_i[0].astype(np.float32)  # shape (4, 2)
        ok, rvec, tvec = cv2.solvePnP(
            self._obj_pts, img_pts, self._cam.K, self._cam.dist
        )
        return (rvec, tvec) if ok else None

    # ── Public API ────────────────────────────────────────────────────────────

    def get(self) -> PerceptionResult:
        """Capture one camera frame, detect markers, and return positions.

        Always updates the base-marker transform when the base marker is
        visible.  Object and goal positions fall back to their last known
        values when occluded.

        Returns
        -------
        PerceptionResult
        """
        frame = self._cam.grab()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)

        debug_frame = frame.copy() if self._debug else None

        # ── Detect all markers present in this frame ──────────────────────
        detected: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if ids is not None:
            for i, mid in enumerate(ids.flatten()):
                pose = self._estimate_pose(corners[i])
                if pose is not None:
                    detected[int(mid)] = pose
                    if debug_frame is not None:
                        rvec, tvec = pose
                        cv2.drawFrameAxes(
                            debug_frame, self._cam.K, self._cam.dist,
                            rvec, tvec, self._marker_size * 0.5,
                        )
                        centre = corners[i][0].mean(axis=0).astype(int)
                        cv2.putText(
                            debug_frame, f"id={int(mid)}",
                            tuple(centre), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 1,
                        )

        # ── Update base-marker transform ──────────────────────────────────
        base_visible = self._base_id in detected
        if base_visible:
            rvec_b, tvec_b = detected[self._base_id]
            T_cam_marker = _rvec_tvec_to_T(rvec_b, tvec_b)
            # T_robot_camera = T_robot_marker @ inv(T_cam_marker)
            # because: p_robot = T_robot_marker @ p_marker
            #                   = T_robot_marker @ inv(T_cam_marker) @ p_cam
            self._T_robot_camera = self._T_robot_marker @ np.linalg.inv(T_cam_marker)

        # ── Transform object and goal to robot frame ──────────────────────
        obj_visible = False
        goal_visible = False

        if self._T_robot_camera is not None:
            if self._obj_id in detected:
                _, tvec_o = detected[self._obj_id]
                self._last_obj = self._cam_to_robot(tvec_o)
                obj_visible = True

            if self._goal_id in detected:
                _, tvec_g = detected[self._goal_id]
                self._last_goal = self._cam_to_robot(tvec_g)
                goal_visible = True

        return PerceptionResult(
            obj_pos=self._last_obj,
            goal_pos=self._last_goal,
            obj_visible=obj_visible,
            goal_visible=goal_visible,
            base_visible=base_visible,
            debug_frame=debug_frame,
        )

    @property
    def has_transform(self) -> bool:
        """True once the base marker has been detected at least once."""
        return self._T_robot_camera is not None
