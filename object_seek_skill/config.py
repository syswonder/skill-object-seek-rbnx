"""Config parsing for object_seek.

Everything here is pure Python: no ROS, no atlas. The atlas bridge imports this
module at CMD_INIT, before any endpoint is resolved.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger("object_seek")


def _text(cfg: dict, key: str, default: str = "") -> str:
    value = cfg.get(key, default)
    return default if value is None else str(value).strip()


def _number(cfg: dict, key: str, default: float, *, positive: bool = False) -> float:
    try:
        value = float(cfg.get(key, default))
    except (TypeError, ValueError):
        log.warning("%s 不是数字，按默认 %s", key, default)
        return float(default)
    if positive and value <= 0.0:
        log.warning("%s=%s 不是正数，按默认 %s", key, value, default)
        return float(default)
    return value


def _integer(cfg: dict, key: str, default: int, *, at_least: int = 0) -> int:
    try:
        value = int(cfg.get(key, default))
    except (TypeError, ValueError):
        log.warning("%s 不是整数，按默认 %s", key, default)
        return int(default)
    if value < at_least:
        log.warning("%s=%s 小于 %s，按 %s", key, value, at_least, at_least)
        return int(at_least)
    return value


def _section(cfg: dict, key: str) -> dict:
    value = cfg.get(key) or {}
    if not isinstance(value, dict):
        log.warning("%s 不是字典，按空处理", key)
        return {}
    return value


def _string_list(raw: dict, key: str) -> list[str]:
    value = raw.get(key)
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        log.warning("%s 不是列表，忽略", key)
        return []
    out = []
    for item in value:
        text = str(item).strip() if item is not None else ""
        if text:
            out.append(text)
    return out


@dataclass
class DetectorConfig:
    """HTTP(YOLOE) detector only."""

    http_url: str = ""
    http_timeout_s: float = 15.0
    conf: float = 0.25
    max_detections: int = 8
    # The request must name exactly one of these categories.  Empty accepts any
    # single non-empty target, but the deployment should pin the vocabulary.
    targets: list = field(default_factory=list)

    @classmethod
    def from_cfg(cls, raw: dict) -> "DetectorConfig":
        return cls(
            http_url=_text(raw, "http_url"),
            http_timeout_s=_number(raw, "http_timeout_s", 15.0, positive=True),
            conf=_number(raw, "conf", 0.25),
            max_detections=_integer(raw, "max_detections", 8, at_least=1),
            targets=_string_list(raw, "targets"),
        )


def _optional_number(raw: dict, key: str):
    value = raw.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        log.warning("%s 不是数字，忽略", key)
        return None


def _matrix4(value):
    """Accept a 4x4 nested list; return it or None."""
    if value is None:
        return None
    try:
        rows = [[float(v) for v in row] for row in value]
    except (TypeError, ValueError):
        log.warning("T_cam_to_base 不是 4x4 数字矩阵，忽略")
        return None
    if len(rows) != 4 or any(len(row) != 4 for row in rows):
        log.warning("T_cam_to_base 不是 4x4，忽略")
        return None
    return rows


@dataclass
class PerceptionConfig:
    """Gemini RGB-D only: color + registered depth + CameraInfo."""

    camera_contract: str = "robonix/primitive/camera/rgb"
    depth_contract: str = "robonix/primitive/camera/depth"
    camera_info_contract: str = "robonix/primitive/camera/intrinsics"
    camera_topic: str = ""
    depth_topic: str = ""
    info_topic: str = ""
    qos: str = "best_effort"

    # 0 = auto by encoding (16UC1 -> mm, 32FC1 -> m)
    depth_scale_m: float = 0.0
    min_depth_m: float = 0.1
    max_depth_m: float = 8.0
    depth_percentile: float = 20.0
    depth_band_m: float = 0.15
    min_pixels: int = 50
    max_age_s: float = 0.5

    # Camera height above the floor and target height above the floor. >0
    # converts the depth reading to a ground-plane distance:
    #   ground = sqrt(depth_3d^2 - (camera_height - target_height)^2)
    # 0 disables the conversion (relative/diagnostic use only).
    camera_height_m: float = 0.0
    target_height_m: float = 0.10

    # Fallback intrinsics when the camera_info topic is missing.
    fx: float = 0.0
    fy: float = 0.0
    cx: float | None = None
    cy: float | None = None

    # Optional camera mount: p_base = T_cam_to_base @ [X, Y, Z, 1].
    # Without it, relative bearing/range uses the default optical->base axes.
    T_cam_to_base: list | None = None

    @classmethod
    def from_cfg(cls, raw: dict) -> "PerceptionConfig":
        percentile = _number(raw, "depth_percentile", 20.0)
        min_depth = _number(raw, "min_depth_m", 0.1, positive=True)
        max_depth = _number(raw, "max_depth_m", 8.0, positive=True)
        if max_depth <= min_depth:
            log.warning("max_depth_m(%s) <= min_depth_m(%s)，按默认 0.1/8.0",
                        max_depth, min_depth)
            min_depth, max_depth = 0.1, 8.0
        return cls(
            camera_contract=_text(raw, "camera_contract",
                                  "robonix/primitive/camera/rgb"),
            depth_contract=_text(raw, "depth_contract",
                                 "robonix/primitive/camera/depth"),
            camera_info_contract=_text(raw, "camera_info_contract",
                                       "robonix/primitive/camera/intrinsics"),
            camera_topic=_text(raw, "camera_topic"),
            depth_topic=_text(raw, "depth_topic"),
            info_topic=_text(raw, "info_topic"),
            qos=_text(raw, "qos", "best_effort"),
            depth_scale_m=max(0.0, _number(raw, "depth_scale_m", 0.0)),
            min_depth_m=min_depth,
            max_depth_m=max_depth,
            depth_percentile=min(100.0, max(0.0, percentile)),
            depth_band_m=_number(raw, "depth_band_m", 0.15, positive=True),
            min_pixels=_integer(raw, "min_pixels", 50, at_least=1),
            max_age_s=_number(raw, "max_age_s", 0.5, positive=True),
            camera_height_m=max(0.0, _number(raw, "camera_height_m", 0.0)),
            target_height_m=max(0.0, _number(raw, "target_height_m", 0.10)),
            fx=_number(raw, "fx", 0.0),
            fy=_number(raw, "fy", 0.0),
            cx=_optional_number(raw, "cx"),
            cy=_optional_number(raw, "cy"),
            T_cam_to_base=_matrix4(raw.get("T_cam_to_base")),
        )


@dataclass
class SeekConfig:
    """Pure state-machine and tracking parameters. No I/O here."""

    stand_off_m: float = 0.85
    stand_off_tol_m: float = 0.15

    # One initial 360° sweep, then stop looking if nothing was found.
    scan_step_deg: float = 45.0
    scan_settle_s: float = 0.5
    align_tolerance_deg: float = 8.0

    # Tracking is stop-pivot-go: drive straight with zero yaw, and only pivot
    # when the target bearing exceeds pivot_threshold_deg (or when already
    # inside the stand-off band but not facing the target). The S10 chassis
    # ignores yaw commands below ~0.35 rad/s, so a pivot commands at least
    # min_turn_rate_rps instead of a proportional-only correction.
    heading_tol_deg: float = 10.0
    pivot_threshold_deg: float = 12.0
    min_turn_rate_rps: float = 0.55
    approach_speed_mps: float = 0.18
    backoff_speed_mps: float = 0.10
    max_yaw_rate_rps: float = 1.0
    yaw_gain: float = 1.5
    track_rate_hz: float = 15.0
    detect_rate_hz: float = 3.0
    lost_grace_s: float = 1.5
    arrival_frames: int = 3

    # Constant-velocity KF on the target position in odom.
    kf_process_noise: float = 0.20
    kf_measurement_noise: float = 0.20
    kf_gate_m: float = 1.20

    motion_timeout_s: float = 20.0

    # High-rate in-place turns use the chassis ROS twist_in + odom instead of
    # the primitive's MCP move(rotate_deg), whose closed loop runs at 0.60 rad/s
    # and makes the S10's step-turn slide.
    fast_rotate_enabled: bool = True
    fast_rotate_rad_s: float = 1.20
    fast_rotate_min_rad_s: float = 0.35
    fast_rotate_tolerance_deg: float = 3.0
    fast_rotate_publish_hz: float = 20.0
    fast_rotate_odom_max_age_s: float = 1.0

    @property
    def stand_off_min(self) -> float:
        return max(0.0, self.stand_off_m - self.stand_off_tol_m)

    @property
    def stand_off_max(self) -> float:
        return self.stand_off_m + self.stand_off_tol_m

    @classmethod
    def from_cfg(cls, raw: dict) -> "SeekConfig":
        return cls(
            stand_off_m=_number(raw, "stand_off_m", 0.85, positive=True),
            stand_off_tol_m=_number(raw, "stand_off_tol_m", 0.15, positive=True),
            scan_step_deg=_number(raw, "scan_step_deg", 45.0, positive=True),
            scan_settle_s=_number(raw, "scan_settle_s", 0.5, positive=True),
            align_tolerance_deg=_number(raw, "align_tolerance_deg", 8.0, positive=True),
            heading_tol_deg=_number(raw, "heading_tol_deg", 10.0, positive=True),
            pivot_threshold_deg=_number(raw, "pivot_threshold_deg", 12.0, positive=True),
            min_turn_rate_rps=_number(raw, "min_turn_rate_rps", 0.55, positive=True),
            approach_speed_mps=_number(raw, "approach_speed_mps", 0.18, positive=True),
            backoff_speed_mps=_number(raw, "backoff_speed_mps", 0.10, positive=True),
            max_yaw_rate_rps=_number(raw, "max_yaw_rate_rps", 1.0, positive=True),
            yaw_gain=_number(raw, "yaw_gain", 1.5, positive=True),
            track_rate_hz=_number(raw, "track_rate_hz", 15.0, positive=True),
            detect_rate_hz=_number(raw, "detect_rate_hz", 3.0, positive=True),
            lost_grace_s=_number(raw, "lost_grace_s", 1.5, positive=True),
            arrival_frames=_integer(raw, "arrival_frames", 3, at_least=1),
            kf_process_noise=_number(raw, "kf_process_noise", 0.20, positive=True),
            kf_measurement_noise=_number(raw, "kf_measurement_noise", 0.20, positive=True),
            kf_gate_m=_number(raw, "kf_gate_m", 1.20, positive=True),
            motion_timeout_s=_number(raw, "motion_timeout_s", 20.0, positive=True),
            fast_rotate_enabled=bool(raw.get("fast_rotate_enabled", True)),
            fast_rotate_rad_s=_number(raw, "fast_rotate_rad_s", 1.20, positive=True),
            fast_rotate_min_rad_s=_number(raw, "fast_rotate_min_rad_s", 0.35, positive=True),
            fast_rotate_tolerance_deg=_number(raw, "fast_rotate_tolerance_deg", 3.0, positive=True),
            fast_rotate_publish_hz=_number(raw, "fast_rotate_publish_hz", 20.0, positive=True),
            fast_rotate_odom_max_age_s=_number(raw, "fast_rotate_odom_max_age_s", 1.0, positive=True),
        )


@dataclass
class NavigationConfig:
    """Delegate the approach to the navigation service (Nav2).

    Nav2 stops within its goal tolerance, which is too coarse for the 0.2 m
    front clearance the arm needs. So Nav2 drives to a cruise goal that is
    `cruise_margin_m` farther out; the skill then creeps straight on odom to
    the final clearance.
    """

    enabled: bool = True
    frame: str = "odom"
    poll_hz: float = 5.0
    # All clearances are measured from the dog's front edge; the footprint
    # half-length (soma.yaml) converts them to the odom/base_link distance.
    final_stand_off_m: float = 0.25
    cruise_margin_m: float = 0.35
    front_offset_m: float = 0.305
    creep_speed_mps: float = 0.15
    creep_timeout_s: float = 6.0
    creep_max_m: float = 0.60

    @classmethod
    def from_cfg(cls, raw: dict) -> "NavigationConfig":
        return cls(
            enabled=bool(raw.get("enabled", True)),
            frame=_text(raw, "frame", "odom"),
            poll_hz=_number(raw, "poll_hz", 5.0, positive=True),
            final_stand_off_m=_number(raw, "final_stand_off_m", 0.25, positive=True),
            cruise_margin_m=max(0.0, _number(raw, "cruise_margin_m", 0.35)),
            front_offset_m=max(0.0, _number(raw, "front_offset_m", 0.305)),
            creep_speed_mps=_number(raw, "creep_speed_mps", 0.15, positive=True),
            creep_timeout_s=_number(raw, "creep_timeout_s", 6.0, positive=True),
            creep_max_m=_number(raw, "creep_max_m", 0.60, positive=True),
        )


@dataclass
class ArmConfig:
    """Camera is mounted on the arm: pose used before every capture."""

    enabled: bool = True
    # 6 joint angles in degrees; default is the initial/home pose (all zero).
    photo_joints_deg: list = field(default_factory=lambda: [0.0] * 6)
    speed_percent: int = 30
    timeout_s: float = 60.0

    @classmethod
    def from_cfg(cls, raw: dict) -> "ArmConfig":
        joints = raw.get("photo_joints_deg", [0.0] * 6)
        try:
            values = [float(v) for v in joints]
        except (TypeError, ValueError):
            log.warning("arm.photo_joints_deg 不是 6 个数，按初始姿态全零")
            values = [0.0] * 6
        if len(values) != 6:
            log.warning("arm.photo_joints_deg 不是 6 个数（收到 %d），按初始姿态全零",
                        len(values))
            values = [0.0] * 6
        speed = _integer(raw, "speed_percent", 30)
        speed = min(100, max(1, speed))
        enabled = bool(raw.get("enabled", True))
        return cls(enabled=enabled, photo_joints_deg=values,
                   speed_percent=speed,
                   timeout_s=_number(raw, "timeout_s", 60.0, positive=True))


@dataclass
class GripperConfig:
    """Observation-time gripper sweep: close the jaws while capturing frames."""

    enabled: bool = True
    open_m: float = 0.102
    close_m: float = 0.005
    frames: int = 8
    sweep_s: float = 3.5
    open_timeout_s: float = 6.0
    open_tol_m: float = 0.008

    @classmethod
    def from_cfg(cls, raw: dict) -> "GripperConfig":
        open_m = _number(raw, "open_m", 0.102, positive=True)
        close_m = max(0.0, _number(raw, "close_m", 0.005))
        if close_m >= open_m:
            log.warning("gripper.close_m(%s) >= open_m(%s)，按默认 0.005/0.102",
                        close_m, open_m)
            open_m, close_m = 0.102, 0.005
        return cls(
            enabled=bool(raw.get("enabled", True)),
            open_m=open_m,
            close_m=close_m,
            frames=_integer(raw, "frames", 8, at_least=2),
            sweep_s=_number(raw, "sweep_s", 3.5, positive=True),
            open_timeout_s=_number(raw, "open_timeout_s", 6.0, positive=True),
            open_tol_m=_number(raw, "open_tol_m", 0.008, positive=True),
        )


@dataclass
class Config:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    motion: SeekConfig = field(default_factory=SeekConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    arm: ArmConfig = field(default_factory=ArmConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    chassis_provider_id: str = ""
    out_dir: str = ""
    timeout_s: float = 120.0

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Config":
        cfg = cfg or {}
        detector = DetectorConfig.from_cfg(_section(cfg, "detector"))
        perception = PerceptionConfig.from_cfg(_section(cfg, "perception"))
        motion = SeekConfig.from_cfg(_section(cfg, "motion"))
        navigation = NavigationConfig.from_cfg(_section(cfg, "navigation"))
        arm = ArmConfig.from_cfg(_section(cfg, "arm"))
        gripper = GripperConfig.from_cfg(_section(cfg, "gripper"))
        chassis = _section(cfg, "chassis")
        if not detector.http_url:
            log.warning("detector.http_url 为空——检测会一直返回空")
        return cls(
            detector=detector,
            perception=perception,
            motion=motion,
            navigation=navigation,
            arm=arm,
            gripper=gripper,
            chassis_provider_id=_text(chassis, "provider_id"),
            out_dir=_text(cfg, "out_dir"),
            timeout_s=_number(cfg, "timeout_s", 120.0, positive=True),
        )
