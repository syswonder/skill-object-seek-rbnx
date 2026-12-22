"""Gemini RGB-D perception for object_seek.

This module now uses **only the Gemini camera primitive**:

    robonix/primitive/camera/rgb          sensor_msgs/Image  (color)
    robonix/primitive/camera/depth        sensor_msgs/Image  (16UC1 mm or 32FC1 m,
                                                            HW-aligned to color)
    robonix/primitive/camera/camera_info  sensor_msgs/CameraInfo

There is no lidar and no head-camera calibration: color pixels + registered
depth + CameraInfo is enough to get a relative bearing/range. The optional
`T_cam_to_base` config can map the camera optical frame into base_link when a
mount measurement is available; without it the skill still does relative
approach (bearing/range in the camera's forward frame).

Pure helpers at the top are unit-tested without ROS.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Callable

import numpy as np

from ..seek import Detection, Pose2D, TargetState

log = logging.getLogger("object_seek.perception")

# Default optical frame -> base_link (x forward, y left, z up) for a camera
# looking forward with no mount offset: x_b = z_c, y_b = -x_c, z_b = -y_c.
OPTICAL_TO_BASE = np.array([
    [0.0, 0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)

ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
GRIPPER_JOINT_NAME = "gripper"


# ---------------------------------------------------------------- pure math

def depth_to_metres(raw: np.ndarray, encoding: str,
                    scale_m: float = 0.0) -> np.ndarray:
    """Convert a raw depth image to metres.

    `scale_m > 0` wins; otherwise 16-bit depths are treated as millimetres and
    32-bit floats as metres.
    """
    encoding = (encoding or "").upper()
    if scale_m and scale_m > 0:
        return np.asarray(raw, dtype=np.float32) * float(scale_m)
    if encoding in ("16UC1", "MONO16"):
        return np.asarray(raw, dtype=np.float32) * 0.001
    if encoding in ("16SC1",):
        return np.asarray(raw, dtype=np.float32) * 0.001
    return np.asarray(raw, dtype=np.float32)


def select_depth_point(depth_m: np.ndarray, bbox, K,
                       *, percentile: float = 20.0,
                       min_pixels: int = 50,
                       min_depth_m: float = 0.1,
                       max_depth_m: float = 8.0,
                       band_m: float = 0.15) -> dict | None:
    """Nearest-surface point inside a bbox.

    The depth image must be registered to the color image (the Gemini primitive
    does this with `depth_registration: true`), so bbox pixels index depth
    directly. Returns {u, v, z, X, Y, Z, pixels} in the camera optical frame.
    """
    depth_m = np.asarray(depth_m, dtype=np.float32)
    if depth_m.ndim != 2 or depth_m.size == 0:
        return None
    height, width = depth_m.shape
    if not bbox or len(bbox) < 4:
        return None
    x0, y0, x1, y1 = [int(round(float(v))) for v in bbox[:4]]
    if x1 <= x0 or y1 <= y0:
        return None
    x0, x1 = max(0, x0), min(width - 1, x1)
    y0, y1 = max(0, y0), min(height - 1, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = depth_m[y0:y1 + 1, x0:x1 + 1]
    valid = np.isfinite(roi) & (roi > min_depth_m) & (roi < max_depth_m)
    if int(valid.sum()) < max(1, int(min_pixels)):
        return None
    values = roi[valid]
    z_near = float(np.percentile(values, percentile))
    band = max(0.02, float(band_m))
    close = valid & (np.abs(roi - z_near) <= band)
    if int(close.sum()) < 1:
        close = valid
    ys, xs = np.nonzero(close)
    depths = roi[close]
    u = float(np.median(xs)) + x0
    v = float(np.median(ys)) + y0
    z = float(np.median(depths))
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 0 or fy <= 0:
        return None
    X = (u - cx) * z / fx
    Y = (v - cy) * z / fy
    return {"u": u, "v": v, "z": z, "X": X, "Y": Y, "Z": z,
            "pixels": int(close.sum()), "z_near": z_near}


def camera_to_base(point_cam, T_cam_to_base=None) -> np.ndarray:
    """Camera optical point -> base_link.

    `T_cam_to_base` is optional and means p_base = T @ [X, Y, Z, 1]. Without it
    the camera is assumed forward-facing with no translation: the returned
    point is a direction/position in base_link axes but the camera's own origin
    (good for bearing/range, not for map poses).
    """
    point = np.asarray(point_cam, dtype=np.float64).reshape(3)
    if T_cam_to_base is not None:
        T = np.asarray(T_cam_to_base, dtype=np.float64).reshape(4, 4)
        return (T @ np.r_[point, 1.0])[:3]
    return OPTICAL_TO_BASE @ point


def bearing_range(point_base) -> tuple[float, float]:
    """Left-positive bearing (deg) and horizontal range (m) in base_link."""
    x, y = float(point_base[0]), float(point_base[1])
    bearing = math.degrees(math.atan2(y, x))
    return bearing, math.hypot(x, y)


def ground_range(distance_3d: float, camera_height_m: float,
                 target_height_m: float = 0.0) -> float:
    """Project a 3D target distance onto the ground plane.

    The camera sits `camera_height_m` above the floor and the target point
    `target_height_m`; the vertical drop is fixed, so the ground distance is
    sqrt(d^2 - drop^2). Disabled (returns d) when the height is unknown.
    """
    distance = float(distance_3d)
    height = float(camera_height_m)
    if not math.isfinite(height) or height <= 0.0:
        return distance
    drop = max(0.0, height - float(target_height_m))
    if distance <= drop:
        return distance
    return math.sqrt(distance * distance - drop * drop)


def map_pose_from_base(point_base, robot_pose) -> Pose2D | None:
    """base_link point + (x, y, yaw) robot pose -> map-frame object pose."""
    if robot_pose is None:
        return None
    rx, ry, ryaw = [float(v) for v in robot_pose]
    cos_y, sin_y = math.cos(ryaw), math.sin(ryaw)
    bx, by = float(point_base[0]), float(point_base[1])
    mx = rx + cos_y * bx - sin_y * by
    my = ry + sin_y * bx + cos_y * by
    yaw = ryaw + math.atan2(by, bx)
    return Pose2D(mx, my, math.atan2(math.sin(yaw), math.cos(yaw)))


# ---------------------------------------------------------------- ROS client

def resolve_ros_topic(skill, contract_id: str,
                      timeout_s: float = 10.0,
                      provider_id: str = "") -> tuple[str, str]:
    """Resolve a ROS2 primitive topic via atlas; raise when unavailable.

    `provider_id` disambiguates contracts offered by more than one provider
    (the chassis re-publishes /odom while FAST-LIO also declares it).
    """
    from robonix_api import ATLAS
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        try:
            view = ATLAS.find_unique_capability(contract_id=contract_id,
                                                transport="ros2",
                                                provider_id=provider_id)
            channel = skill.connect_capability(view, contract_id, "ros2")
            endpoint = str(channel.endpoint or "")
            qos = getattr(getattr(channel, "params", None), "qos_profile", "") or ""
            try:
                channel.close()
            except Exception:  # noqa: BLE001
                pass
            if endpoint:
                return endpoint, qos or "best_effort"
            last = "atlas 给的端点为空"
        except Exception as error:  # noqa: BLE001
            last = f"{type(error).__name__}: {error}"
        time.sleep(1.0)
    raise RuntimeError(f"atlas 上解析不到 {contract_id}: {last}")


class CameraRgbd:
    """Latest Gemini color/depth/camera_info with a small spin thread."""

    def __init__(self, config, pose_provider: Callable[[], tuple | None],
                 node_name: str = "object_seek_camera"):
        self.config = config
        self.pose_provider = pose_provider
        self.node_name = node_name
        self.T = config.T_cam_to_base
        self._node = None
        self._thread = None
        self._lock = threading.Lock()
        self._color = None
        self._color_at = 0.0
        self._depth = None
        self._depth_at = 0.0
        self._info = None
        self._info_at = 0.0
        self._K = self._fallback_K()
        # High-rate rotation feedback: subscribe to the chassis odom and publish
        # the same /cmd_vel the nav2 path uses. Both topics are optional; when
        # they are absent the skill falls back to the MCP rotate.
        self._odom_pose = None
        self._odom_at = 0.0
        self._twist_pub = None
        self._arm_joints = None
        self._arm_joint_pub = None

    # ------------------------------------------------------------ lifecycle

    def start(self, color_topic: str, depth_topic: str, info_topic: str,
              odom_topic: str = "", cmd_topic: str = "",
              arm_joint_states_topic: str = "",
              arm_joint_command_topic: str = "") -> None:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                               ReliabilityPolicy, qos_profile_sensor_data)
        from sensor_msgs.msg import CameraInfo, Image

        if not rclpy.ok():
            rclpy.init()
        qos = qos_profile_sensor_data
        if str(self.config.qos).lower() == "reliable":
            qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.VOLATILE,
                             history=HistoryPolicy.KEEP_LAST, depth=5)
        node = Node(self.node_name)
        node.create_subscription(Image, color_topic, self._on_color, qos)
        node.create_subscription(Image, depth_topic, self._on_depth, qos)
        if info_topic:
            node.create_subscription(CameraInfo, info_topic, self._on_info, qos)
        elif self._K is None:
            log.warning("没有 camera_info 也没有 fallback 内参——localize 会返回空")
        if odom_topic:
            from nav_msgs.msg import Odometry
            node.create_subscription(Odometry, odom_topic, self._on_odom,
                                     qos_profile_sensor_data)
        if cmd_topic:
            from geometry_msgs.msg import Twist
            self._twist_pub = node.create_publisher(Twist, cmd_topic, 10)
        if arm_joint_states_topic:
            from sensor_msgs.msg import JointState
            node.create_subscription(JointState, arm_joint_states_topic,
                                     self._on_arm_joints,
                                     qos_profile_sensor_data)
        if arm_joint_command_topic:
            from sensor_msgs.msg import JointState
            self._arm_joint_pub = node.create_publisher(
                JointState, arm_joint_command_topic, 10)
        self._node = node
        self._thread = threading.Thread(target=self._spin, daemon=True,
                                        name="object-seek-camera")
        self._thread.start()
        log.info("Gemini camera: rgb=%s depth=%s info=%s odom=%s cmd=%s "
                 "arm_joints=%s arm_cmd=%s",
                 color_topic, depth_topic, info_topic, odom_topic, cmd_topic,
                 arm_joint_states_topic, arm_joint_command_topic)

    def _spin(self) -> None:
        import rclpy
        try:
            rclpy.spin(self._node)
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        import rclpy
        self._twist_pub = None
        self._arm_joint_pub = None
        with self._lock:
            self._odom_pose = None
            self._arm_joints = None
        try:
            rclpy.try_shutdown()
        except Exception:  # noqa: BLE001
            pass
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:  # noqa: BLE001
                pass
            self._node = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # ------------------------------------------------------------ callbacks

    def _on_color(self, msg) -> None:
        with self._lock:
            self._color = msg
            self._color_at = time.monotonic()

    def _on_depth(self, msg) -> None:
        with self._lock:
            self._depth = msg
            self._depth_at = time.monotonic()

    def _on_info(self, msg) -> None:
        try:
            values = list(msg.k)
            if len(values) == 9 and values[0] > 0 and values[4] > 0:
                self._K = np.asarray(values, dtype=np.float64).reshape(3, 3)
                self._info = msg
                self._info_at = time.monotonic()
        except Exception:  # noqa: BLE001
            pass

    def _on_odom(self, msg) -> None:
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p = msg.pose.pose.position
        with self._lock:
            self._odom_pose = (float(p.x), float(p.y), yaw)
            self._odom_at = time.monotonic()

    def _on_arm_joints(self, msg) -> None:
        try:
            values = dict(zip(msg.name, msg.position))
            if not all(name in values for name in ARM_JOINT_NAMES):
                return
            joints = [float(values[name]) for name in ARM_JOINT_NAMES]
            if GRIPPER_JOINT_NAME in values:
                gripper = float(values[GRIPPER_JOINT_NAME])
            elif len(msg.position) >= 7:
                gripper = float(msg.position[6])
            else:
                return
            with self._lock:
                self._arm_joints = (joints, gripper, time.monotonic())
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------ gripper

    def has_gripper(self) -> bool:
        return self._node is not None and self._arm_joint_pub is not None

    def gripper_state(self, max_age_s: float = 1.0):
        with self._lock:
            state = self._arm_joints
        if state is None or not self._fresh(state[2], max_age_s):
            return None
        return list(state[0]), float(state[1])

    def publish_arm_gripper(self, joints_rad, opening_m: float) -> bool:
        pub = self._arm_joint_pub
        node = self._node
        if pub is None or node is None:
            return False
        from sensor_msgs.msg import JointState
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = list(ARM_JOINT_NAMES) + [GRIPPER_JOINT_NAME]
        msg.position = [float(value) for value in joints_rad] + [float(opening_m)]
        pub.publish(msg)
        return True

    # ------------------------------------------------------------ twist/odom

    def has_twist(self) -> bool:
        return self._node is not None and self._twist_pub is not None

    def odom_pose(self, max_age_s: float = 1.0) -> tuple[float, float, float] | None:
        with self._lock:
            pose = self._odom_pose
            at = self._odom_at
        if pose is None or not self._fresh(at, max_age_s):
            return None
        return pose

    def odom_yaw(self, max_age_s: float = 1.0) -> float | None:
        pose = self.odom_pose(max_age_s)
        return None if pose is None else float(pose[2])

    def publish_twist(self, angular_z: float, linear_x: float = 0.0) -> None:
        pub = self._twist_pub
        if pub is None:
            return
        from geometry_msgs.msg import Twist
        msg = Twist()
        msg.linear.x = float(linear_x)
        msg.angular.z = float(angular_z)
        pub.publish(msg)

    def _fallback_K(self) -> np.ndarray | None:
        cfg = self.config
        if cfg.fx and cfg.fy and cfg.cx is not None and cfg.cy is not None:
            return np.array([[cfg.fx, 0, cfg.cx], [0, cfg.fy, cfg.cy],
                             [0, 0, 1]], dtype=np.float64)
        # Without CameraInfo and without a fallback, localize() returns None.
        return None

    # ------------------------------------------------------------ queries

    @staticmethod
    def _fresh(stamp: float, max_age: float) -> bool:
        return stamp > 0.0 and (time.monotonic() - stamp) <= max_age

    def latest_depth_m(self):
        depth_m, _, _ = self._depth_metres()
        return depth_m

    def _color_bgr(self, msg) -> np.ndarray | None:
        import cv2
        encoding = str(msg.encoding or "").lower()
        if encoding in ("jpeg", "jpg"):
            raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            return cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if encoding in ("rgba8", "bgra8", "rgba", "bgra"):
            channels = 4
        elif encoding in ("mono8", "8uc1"):
            channels = 1
        else:
            channels = 3
        width, height = int(msg.width), int(msg.height)
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        row = int(msg.step) if msg.step else width * channels
        image = raw.reshape(height, row)[:, :width * channels]
        image = np.ascontiguousarray(image).reshape(height, width, channels)
        if channels == 4:
            image = image[:, :, :3]
            if encoding.startswith("rgba"):
                image = image[:, :, ::-1]
        elif channels == 3 and encoding in ("rgb8", "rgb"):
            image = image[:, :, ::-1]
        elif channels == 1:
            image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        return np.ascontiguousarray(image)

    def latest_jpeg(self) -> bytes | None:
        import cv2
        with self._lock:
            msg = self._color
            stamp = self._color_at
        if msg is None or not self._fresh(stamp, self.config.max_age_s):
            return None
        encoding = str(msg.encoding or "").lower()
        if encoding in ("jpeg", "jpg"):
            return bytes(msg.data)
        try:
            image = self._color_bgr(msg)
            if image is None:
                return None
            ok, encoded = cv2.imencode(".jpg", image)
            return encoded.tobytes() if ok else None
        except Exception as error:  # noqa: BLE001
            log.warning("编码 Gemini 彩色帧失败：%s: %s", type(error).__name__, error)
            return None

    def latest_frame(self):
        """Return fresh, time-aligned (bgr, depth_m), or (None, None)."""
        with self._lock:
            color = self._color
            color_at = self._color_at
            depth = self._depth
            depth_at = self._depth_at
        if color is None or depth is None:
            return None, None
        if (not self._fresh(color_at, self.config.max_age_s)
                or not self._fresh(depth_at, self.config.max_age_s)):
            return None, None
        max_skew = min(0.2, max(0.05, float(self.config.max_age_s)))
        if abs(color_at - depth_at) > max_skew:
            return None, None
        try:
            image = self._color_bgr(color)
            depth_m = self._depth_message_to_metres(depth)
        except Exception as error:  # noqa: BLE001
            log.warning("读取同帧彩色/深度失败：%s: %s", type(error).__name__, error)
            return None, None
        if image is None or depth_m is None:
            return None, None
        return image, depth_m

    def _depth_message_to_metres(self, msg) -> np.ndarray:
        encoding = str(msg.encoding or "").upper()
        itemsize = 2 if encoding in ("16UC1", "16SC1", "MONO16") else 4
        width, height = int(msg.width), int(msg.height)
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        row_bytes = int(msg.step) if msg.step else width * itemsize
        raw = raw.reshape(height, row_bytes)[:, :width * itemsize]
        dtype = np.uint16 if encoding in ("16UC1", "MONO16") else (
            np.int16 if encoding == "16SC1" else np.float32)
        raw = np.ascontiguousarray(raw).view(dtype).reshape(height, width)
        return depth_to_metres(raw, encoding, self.config.depth_scale_m)

    def _depth_metres(self):
        with self._lock:
            msg = self._depth
            stamp = self._depth_at
            color = self._color
            color_stamp = self._color_at
        if msg is None or not self._fresh(stamp, self.config.max_age_s):
            return None, None, None
        depth_m = self._depth_message_to_metres(msg)
        color_shape = None
        if color is not None and self._fresh(color_stamp, self.config.max_age_s):
            color_shape = (int(color.height), int(color.width))
        return depth_m, color_shape, msg

    def localize(self, detection: Detection, depth_m=None) -> TargetState | None:
        """Bbox -> relative bearing/range, using registered or fused depth."""
        self.last_error = ""
        if detection.bbox is None:
            self.last_error = "bbox 为空"
            return None
        if depth_m is None:
            depth_m, color_shape, msg = self._depth_metres()
            if depth_m is None:
                self.last_error = "深度帧缺失或过期"
                return None
        else:
            depth_m = np.asarray(depth_m, dtype=np.float32)
            color_shape = None
        # Align the color bbox to the depth image. With depth_registration=true
        # they are the same size; the scale is a safety net for other profiles.
        depth_h, depth_w = depth_m.shape
        ref_h, ref_w = color_shape if color_shape else (depth_h, depth_w)
        sx = depth_w / float(ref_w) if ref_w else 1.0
        sy = depth_h / float(ref_h) if ref_h else 1.0
        bbox = [detection.bbox[0] * sx, detection.bbox[1] * sy,
                detection.bbox[2] * sx, detection.bbox[3] * sy]
        K = self._K
        if K is None:
            self.last_error = "camera_info 未到"
            return None
        if sx != 1.0 or sy != 1.0:
            K = K.copy()
            K[0, 0] *= sx
            K[0, 2] *= sx
            K[1, 1] *= sy
            K[1, 2] *= sy
        point = select_depth_point(
            depth_m, bbox, K,
            percentile=self.config.depth_percentile,
            min_pixels=self.config.min_pixels,
            min_depth_m=self.config.min_depth_m,
            max_depth_m=self.config.max_depth_m,
            band_m=self.config.depth_band_m)
        if point is None:
            self.last_error = "bbox 内无有效深度点"
            return None
        point_cam = np.array([point["X"], point["Y"], point["Z"]], dtype=float)
        point_base = camera_to_base(point_cam, self.T)
        bearing, distance = bearing_range(point_base)
        robot = self.pose_provider()
        # The depth reading is a 3D (slant) distance. With a known camera
        # height, project it onto the ground plane so stand-off is in ground
        # metres; otherwise keep the old camera-plane range.
        height = float(getattr(self.config, "camera_height_m", 0.0) or 0.0)
        target_h = float(getattr(self.config, "target_height_m", 0.0) or 0.0)
        ground = distance
        if height > 0.0:
            ground = ground_range(float(np.linalg.norm(point_cam)), height, target_h)
        if robot is not None and height > 0.0:
            rx, ry, ryaw = [float(v) for v in robot]
            heading = ryaw + math.radians(bearing)
            map_pose = Pose2D(rx + ground * math.cos(heading),
                              ry + ground * math.sin(heading),
                              math.atan2(math.sin(heading), math.cos(heading)))
        else:
            map_pose = map_pose_from_base(point_base, robot)
        return TargetState(detection=detection, bearing_deg=bearing,
                           range_m=ground, map_pose=map_pose)
