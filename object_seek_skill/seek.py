"""Pure find-and-approach state machine.

No ROS, no atlas, no network. The atlas bridge supplies concrete detector and
motion implementations; the tests use fakes.

Loop shape:

    SCAN   rotate in place until the first target detection; stop the sweep
           there and use that detection; if nothing after a full 360°, stop
           immediately (not_found)
    ALIGN  turn the dog's heading to the selected target
    TRACK  detect at a slower rate, run a constant-velocity KF on the target,
           drive straight while the bearing is small, and pivot in place with
           a sustained yaw command when the heading drifts too far
    ARRIVE stop inside the stand-off band and ask the chassis to sit

The target is a single category per request. The map position is in the chassis
odom frame; the skill does not require the map/nav2 services.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .config import NavigationConfig, SeekConfig

# Statuses returned in Find.srv.
READY = "ready"
NOT_FOUND = "not_found"
BLOCKED = "blocked"
LOST = "lost"
TIMEOUT = "timeout"
ERROR = "error"
INACTIVE = "inactive"

# Floating-point / servo jitter guard for the stand-off band and bearing.
_EPS = 1e-6


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass
class Detection:
    """One target candidate from the HTTP(YOLOE) detector."""

    label: str
    score: float = 0.0
    bbox: tuple[float, float, float, float] | None = None
    bearing_deg: float | None = None
    range_m: float | None = None
    map_pose: Pose2D | None = None
    z: float = 0.0


@dataclass
class TargetState:
    """A detection after the Gemini depth layer has localized it."""

    detection: Detection
    bearing_deg: float
    range_m: float
    map_pose: Pose2D | None = None


@dataclass
class SeekResult:
    status: str
    message: str
    detection: Detection | None = None
    target: TargetState | None = None
    goal: Pose2D | None = None
    elapsed_s: float = 0.0
    detail: dict = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.status == READY


class Perception(Protocol):
    def detect(self, target: str) -> list[Detection]:
        """Return current candidates for target (possibly empty)."""

    def localize(self, detection: Detection) -> TargetState | None:
        """Turn a candidate into bearing/range (and map pose when available)."""


class Motion(Protocol):
    def rotate(self, degrees: float, timeout_s: float) -> bool:
        """Rotate in place; positive is left/CCW."""

    def drive(self, linear_mps: float, angular_rps: float) -> bool:
        """Publish one continuous velocity command (linear forward, yaw CCW)."""

    def stop(self) -> None: ...

    def sit(self) -> bool: ...

    def pose(self) -> Pose2D | None: ...


class Navigator(Protocol):
    """The navigation service: one goal in, run_id out, then poll/cancel."""

    def navigate(self, goal: Pose2D, frame: str = "odom") -> str | None: ...

    def status(self, run_id: str) -> tuple[str, str]: ...

    def cancel(self, run_id: str) -> bool: ...


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _target_map(state: TargetState, robot: Pose2D | None) -> Pose2D | None:
    """Target pose in odom: prefer the localize result, else robot + polar."""
    if state.map_pose is not None:
        return state.map_pose
    if robot is None:
        return None
    bearing = math.radians(float(state.bearing_deg))
    yaw = robot.yaw + bearing
    return Pose2D(robot.x + float(state.range_m) * math.cos(yaw),
                  robot.y + float(state.range_m) * math.sin(yaw),
                  _wrap(yaw))


# 扫到目标之后，等一帧新鲜 odom 位姿的上限（秒）。实测：刚激活那几秒 /odom 的接收
# 延迟 0.5–1.1 s、还有约 0.5 s 的空档，扫到目标时查一次常常查不到。以前只查一次就把
# 整轮 find 判成 error、一步不走（2026-12-11 13:54：2.05 m 外检出胡萝卜，"目标没有
# map/odom 位姿"，随后抓取仍被调用，原地抓空）。
POSE_WAIT_S = 5.0


def _await_pose(motion, deadline: float, clock: Callable[[], float],
                sleeper: Callable[[float], None], log: logging.Logger,
                timeout_s: float = POSE_WAIT_S) -> Pose2D | None:
    """等一帧能用的 odom 位姿再算目标位置；超时仍没有才返回 None。"""
    end = min(deadline, clock() + max(0.0, float(timeout_s)))
    waiting = False
    while True:
        robot = motion.pose()
        if robot is not None:
            return robot
        if clock() >= end:
            return None
        if not waiting:
            log.info("扫到目标，但还没有 odom 位姿，先等（最多 %.1f s）",
                     float(timeout_s))
            waiting = True
        sleeper(0.1)


def _bearing_range(target: Pose2D, robot: Pose2D) -> tuple[float, float]:
    dx = target.x - robot.x
    dy = target.y - robot.y
    return _wrap(math.atan2(dy, dx) - robot.yaw), math.hypot(dx, dy)


def choose_detection(detections: list[Detection],
                     target: str) -> Detection | None:
    """Prefer a label match, then the highest score."""
    if not detections:
        return None
    wanted = (target or "").strip().lower()

    def rank(det: Detection) -> tuple[int, float]:
        label = (det.label or "").lower()
        match = 1 if wanted and (wanted == label or wanted in label or label in wanted) else 0
        return match, float(det.score or 0.0)

    return max(detections, key=rank)


class KalmanFilter2D:
    """Constant-velocity KF for a target position in odom.

    The target is usually static; the process noise is small. The gate rejects
    a detection that jumps far from the prediction (YOLOE false positive).
    """

    def __init__(self, process_noise: float = 0.20,
                 measurement_noise: float = 0.20,
                 gate_m: float = 1.20):
        self.q = max(1e-6, float(process_noise))
        self.r = max(1e-6, float(measurement_noise))
        self.gate_m = max(0.0, float(gate_m))
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64)
        self.Q = np.eye(4, dtype=np.float64) * self.q
        self.R = np.eye(2, dtype=np.float64) * self.r
        self.H = np.array([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.initialized = False

    def reset(self, x: float, y: float) -> None:
        self.x = np.array([float(x), float(y), 0.0, 0.0], dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64)
        self.initialized = True

    def predict(self, dt: float) -> None:
        if not self.initialized:
            return
        dt = max(1e-3, min(1.0, float(dt)))
        F = np.array([[1.0, 0.0, dt, 0.0],
                      [0.0, 1.0, 0.0, dt],
                      [0.0, 0.0, 1.0, 0.0],
                      [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

    def update(self, x: float, y: float) -> bool:
        if not self.initialized:
            self.reset(x, y)
            return True
        z = np.array([float(x), float(y)], dtype=np.float64)
        innovation = z - self.H @ self.x
        if self.gate_m > 0.0 and math.hypot(float(innovation[0]),
                                            float(innovation[1])) > self.gate_m:
            return False
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = (np.eye(4, dtype=np.float64) - K @ self.H) @ self.P
        return True

    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])


def _scan(target: str, detector: Perception, motion: Motion,
          config: SeekConfig, deadline: float, clock: Callable[[], float],
          sleeper: Callable[[float], None], detail: dict,
          frame_saver: Callable[[int, float], None] | None,
          log: logging.Logger) -> tuple[TargetState | None, SeekResult | None]:
    """Rotate until the first target detection; return it, or stop."""
    best: TargetState | None = None
    steps = max(1, int(round(360.0 / max(1.0, config.scan_step_deg))))
    detail["scan"] = []
    detect = getattr(detector, "detect_observation", detector.detect)
    for index in range(steps):
        if clock() >= deadline:
            motion.stop()
            return None, SeekResult(TIMEOUT, "360°扫描超时", None, None,
                                    None, clock() - deadline + float(0.0),
                                    detail)
        if frame_saver is not None:
            try:
                frame_saver(index, float(config.scan_step_deg) * index)
            except Exception as error:  # noqa: BLE001
                log.warning("保存扫描帧失败：%s: %s", type(error).__name__, error)
        detections = detect(target)
        service_error = getattr(detector, "last_error", None)
        if service_error:
            motion.stop()
            log.error("检测服务不可用，停止扫描：%s", service_error)
            return None, SeekResult(ERROR, f"检测服务不可用：{service_error}",
                                    None, None, None, 0.0, detail)
        record = {"step": index, "detections": len(detections)}
        for detection in detections:
            state = detector.localize(detection)
            if state is None:
                continue
            if best is None or float(state.detection.score) > float(best.detection.score):
                best = state
                record["best"] = {
                    "label": state.detection.label,
                    "score": round(float(state.detection.score), 4),
                    "bbox": list(state.detection.bbox) if state.detection.bbox else None,
                    "range_m": round(float(state.range_m), 3),
                    "bearing_deg": round(float(state.bearing_deg), 2),
                }
        detail["scan"].append(record)
        log.info("scan step=%d/%d detections=%d best=%s", index + 1, steps,
                 len(detections), "none" if best is None
                 else f"{best.detection.label} {best.detection.score:.3f}")
        if best is not None:
            detail["scan"][-1]["first_detection"] = True
            log.info("scan first detection at step=%d/%d; stop sweep",
                     index + 1, steps)
            return best, None
        if index < steps - 1:
            if not motion.rotate(config.scan_step_deg, config.motion_timeout_s):
                motion.stop()
                return None, SeekResult(BLOCKED, "scan_rotate: 原地扫视被挡住",
                                        best.detection if best is not None else None,
                                        best, None, 0.0, detail)
            sleeper(config.scan_settle_s)
            detail["commands"] += 1
    if best is None:
        motion.stop()
        return None, SeekResult(NOT_FOUND, "360°扫描未找到目标", None, None, None,
                               0.0, detail)
    return best, None


def _align(kf: KalmanFilter2D, motion: Motion,
           config: SeekConfig, deadline: float, clock: Callable[[], float],
           sleeper: Callable[[float], None], detail: dict,
           log: logging.Logger, tolerance_rad: float | None = None) -> SeekResult | None:
    """Turn until the KF target is inside the tolerance.

    The S10 barely follows yaw commands below ~0.35 rad/s while pivoting, so a
    proportional-only correction stalls with the heading error pinned around
    the tolerance. Floor the command at `min_turn_rate_rps` so the pivot
    actually moves; the loop is continuous (no detector call) so the chassis
    sees a sustained command instead of short bursts.
    """
    tolerance = (float(tolerance_rad) if tolerance_rad is not None
                 else math.radians(float(config.align_tolerance_deg)))
    max_yaw = float(config.max_yaw_rate_rps)
    min_turn = float(config.min_turn_rate_rps)
    period = 1.0 / max(1.0, float(config.track_rate_hz))
    align_deadline = min(deadline, clock() + float(config.motion_timeout_s))
    failures = 0
    commands = 0
    detail["align"] = {"commands": 0}
    while clock() < align_deadline:
        robot = motion.pose()
        if robot is None:
            motion.stop()
            return SeekResult(ERROR, "align: 没有机器人 odom 位姿", None, None,
                              None, 0.0, detail)
        tx, ty = kf.position()
        bearing, _range = _bearing_range(Pose2D(tx, ty, 0.0), robot)
        if abs(bearing) <= tolerance:
            detail["align"]["commands"] = commands
            return None
        magnitude = max(min_turn, abs(float(config.yaw_gain) * bearing))
        angular = _clamp(math.copysign(magnitude, bearing), -max_yaw, max_yaw)
        if not motion.drive(0.0, angular):
            failures += 1
            if failures >= 2:
                motion.stop()
                return SeekResult(BLOCKED, "align: 转向指令被挡住", None, None,
                                  None, 0.0, detail)
        commands += 1
        detail["commands"] += 1
        log.info("align bearing=%+.1f° angular=%+.2f", math.degrees(bearing), angular)
        sleeper(period)
    motion.stop()
    return SeekResult(TIMEOUT, "align: 对准目标超时", None, None, None, 0.0, detail)


def _sit(motion: Motion, log: logging.Logger) -> tuple[bool, str]:
    """Ask the chassis to sit; False when it could not confirm the posture."""
    sit = getattr(motion, "sit", None)
    if sit is None:
        return True, ""
    try:
        ok = bool(sit())
    except Exception as error:  # noqa: BLE001
        ok = False
        log.warning("sit 异常：%s: %s", type(error).__name__, error)
    return ok, "" if ok else "sit_failed: 到站位但底盘不能趴下"


def _track(target: str, best: TargetState, kf: KalmanFilter2D, detector: Perception,
           motion: Motion, config: SeekConfig, deadline: float,
           clock: Callable[[], float], sleeper: Callable[[float], None],
           detail: dict, log: logging.Logger) -> SeekResult:
    """Detect, track the target in odom, drive straight, pivot on heading drift.

    The S10 ignores small yaw commands while the wheels roll (nav2's guard
    zeroes anything below 0.35 rad/s for the same reason), so steering every
    control cycle only makes the dog pace in place. Instead: drive straight
    with zero yaw; when the bearing exceeds `pivot_threshold_deg` (or we are
    inside the stand-off band but not facing the target), stop and pivot with
    at least `min_turn_rate_rps` until the bearing is back inside
    `heading_tol_deg`; then drive straight again.
    """
    period = 1.0 / max(1.0, float(config.track_rate_hz))
    detect_period = 1.0 / max(1.0, float(config.detect_rate_hz))
    heading_tol = math.radians(float(config.heading_tol_deg))
    pivot_threshold = math.radians(float(config.pivot_threshold_deg))
    last_detection = best.detection
    last_state = best
    lost_since: float | None = None
    last_detect = clock()
    last_predict = clock()
    stable = 0
    failures = 0
    commands = 0
    detail["track"] = []
    while clock() < deadline:
        now = clock()
        dt = now - last_predict
        last_predict = now
        if now - last_detect >= detect_period:
            last_detect = now
            detections = detector.detect(target)
            service_error = getattr(detector, "last_error", None)
            if service_error:
                motion.stop()
                log.error("检测服务不可用，停止跟踪：%s", service_error)
                return SeekResult(ERROR, f"检测服务不可用：{service_error}",
                                  last_detection, last_state, None, 0.0, detail)
            detection = choose_detection(detections, target)
            if detection is None:
                if lost_since is None:
                    lost_since = now
                if now - lost_since > float(config.lost_grace_s):
                    motion.stop()
                    return SeekResult(LOST, "目标丢失超过 %.1f s" % config.lost_grace_s,
                                      last_detection, last_state, None,
                                      now - deadline + float(0.0), detail)
            else:
                state = detector.localize(detection)
                if state is not None:
                    measurement = _target_map(state, motion.pose())
                    accepted = False
                    if measurement is not None:
                        accepted = kf.update(measurement.x, measurement.y)
                        if accepted:
                            lost_since = None
                        else:
                            log.warning("KF 拒绝跳变测量：%s", measurement)
                    last_detection = detection
                    last_state = state
                    detail["track"].append({
                        "range_m": round(float(state.range_m), 3),
                        "bearing_deg": round(float(state.bearing_deg), 2),
                        "score": round(float(detection.score), 4),
                        "accepted": accepted,
                    })
                    log.info("track detect range=%.2f bearing=%+.1f score=%.2f",
                             state.range_m, state.bearing_deg, detection.score)
        kf.predict(dt)
        robot = motion.pose()
        if robot is None:
            motion.stop()
            return SeekResult(ERROR, "track: 没有机器人 odom 位姿", last_detection,
                              last_state, None, 0.0, detail)
        tx, ty = kf.position()
        bearing, target_range = _bearing_range(Pose2D(tx, ty, 0.0), robot)
        aligned = abs(bearing) <= heading_tol + _EPS
        in_band = (config.stand_off_min - _EPS <= target_range
                   <= config.stand_off_max + _EPS)
        if not aligned and (abs(bearing) > pivot_threshold or in_band):
            log.info("track pivot: bearing=%+.1f° range=%.2f",
                     math.degrees(bearing), target_range)
            failure = _align(kf, motion, config, deadline, clock, sleeper,
                             detail, log, tolerance_rad=heading_tol)
            if failure is not None:
                failure.detection = last_detection
                failure.target = last_state
                return failure
            last_predict = clock()
            robot = motion.pose()
            if robot is None:
                motion.stop()
                return SeekResult(ERROR, "track: 没有机器人 odom 位姿", last_detection,
                                  last_state, None, 0.0, detail)
            tx, ty = kf.position()
            bearing, target_range = _bearing_range(Pose2D(tx, ty, 0.0), robot)
            aligned = abs(bearing) <= heading_tol + _EPS
        inside = (config.stand_off_min - _EPS <= target_range <= config.stand_off_max + _EPS
                  and aligned)
        if inside:
            stable += 1
        else:
            stable = 0
        if stable >= int(config.arrival_frames):
            motion.stop()
            sat, why = _sit(motion, log)
            if not sat:
                return SeekResult(ERROR, why, last_detection, last_state, robot,
                                  now - deadline + float(0.0), detail)
            detail["arrival"] = {
                "range_m": round(target_range, 3),
                "bearing_deg": round(math.degrees(bearing), 2),
                "commands": commands,
            }
            return SeekResult(READY, "已到 %.2f m 站位，狗已趴下" % target_range,
                              last_detection, last_state, robot,
                              now - deadline + float(0.0), detail)
        if target_range > config.stand_off_max:
            linear = float(config.approach_speed_mps)
        elif target_range < config.stand_off_min:
            linear = -float(config.backoff_speed_mps)
        else:
            linear = 0.0
        if not motion.drive(linear, 0.0):
            failures += 1
            if failures >= 2:
                motion.stop()
                return SeekResult(BLOCKED, "track: 速度指令被挡住", last_detection,
                                  last_state, None, 0.0, detail)
        commands += 1
        detail["commands"] += 1
        log.info("track range=%.2f bearing=%+.1f° linear=%+.2f",
                 target_range, math.degrees(bearing), linear)
        sleeper(period)
    motion.stop()
    return SeekResult(TIMEOUT, "track: 接近目标超时", last_detection, last_state,
                      None, 0.0, detail)


def _creep_to_final(target: Pose2D, target_base: float, motion: Motion,
                    nav_config: NavigationConfig, deadline: float,
                    clock: Callable[[], float],
                    sleeper: Callable[[float], None],
                    log: logging.Logger) -> tuple[bool, float]:
    """Straight odom creep from the Nav2 stop to the final front clearance.

    Nav2's goal tolerance is too coarse for a 0.2 m clearance, so the last
    `cruise_margin_m` is driven here with continuous zero-yaw commands (the
    chassis follows straight motion reliably; the carrot is already out of
    the near camera view, so odom is the feedback).
    """
    speed = float(getattr(nav_config, "creep_speed_mps", 0.15))
    timeout = max(1.0, float(getattr(nav_config, "creep_timeout_s", 6.0)))
    max_m = max(0.0, float(getattr(nav_config, "creep_max_m", 0.60)))
    end = min(deadline, clock() + timeout)
    robot = motion.pose()
    if robot is None:
        return False, 0.0
    start = math.hypot(target.x - robot.x, target.y - robot.y)
    if start <= target_base + 0.02:
        return True, 0.0
    moved = 0.0
    try:
        while clock() < end:
            robot = motion.pose()
            if robot is None:
                return False, moved
            distance = math.hypot(target.x - robot.x, target.y - robot.y)
            moved = max(moved, start - distance)
            if distance <= target_base + 0.02:
                return True, moved
            if moved >= max_m:
                log.warning("final creep 到达上限 %.2f m，仍差 %.2f m",
                            max_m, distance - target_base)
                return False, moved
            if not motion.drive(speed, 0.0):
                return False, moved
            sleeper(0.05)
        return False, moved
    finally:
        motion.stop()


def _navigate_to_target(target: TargetState, target_pose: Pose2D,
                        navigator: Navigator, motion: Motion,
                        nav_config: NavigationConfig,
                        deadline: float, clock: Callable[[], float],
                        sleeper: Callable[[float], None], detail: dict,
                        log: logging.Logger) -> SeekResult:
    """Drive near with the navigation service, then creep to the final stand-off.

    The cruise goal sits `cruise_margin_m` outside the final front clearance
    and faces the target; Nav2 owns /cmd_vel on the way. After it reports
    SUCCEEDED the skill creeps straight on odom to the final clearance, which
    is what the arm needs for grasping.
    """
    final = float(getattr(nav_config, "final_stand_off_m", 0.25))
    front = float(getattr(nav_config, "front_offset_m", 0.0))
    cruise_margin = max(0.05, float(getattr(nav_config, "cruise_margin_m", 0.35)))
    target_base = final + front
    goal_base = target_base + cruise_margin
    if float(target.range_m) <= target_base + 0.05:
        motion.stop()
        ok, why = _sit(motion, log)
        if not ok:
            return SeekResult(ERROR, why, target.detection, target, None, 0.0,
                              detail)
        clearance = max(0.0, float(target.range_m) - front)
        return SeekResult(READY, "目标已在前缘 %.2f m 内，狗已趴下" % clearance,
                          target.detection, target, None, 0.0, detail)

    direction = float(target_pose.yaw)
    goal = Pose2D(target_pose.x - goal_base * math.cos(direction),
                  target_pose.y - goal_base * math.sin(direction),
                  direction)
    detail["goal"] = {"x": round(goal.x, 3), "y": round(goal.y, 3),
                      "yaw": round(goal.yaw, 3)}
    frame = str(getattr(nav_config, "frame", "") or "odom")
    log.info("navigate goal=(%.2f, %.2f) yaw=%.1f° base=%.2f m（目标前缘 %.2f m）"
             " frame=%s", goal.x, goal.y, math.degrees(goal.yaw),
             goal_base, goal_base - front, frame)
    run_id = navigator.navigate(goal, frame)
    if not run_id:
        motion.stop()
        return SeekResult(ERROR, "navigation: 目标没有被接受", target.detection,
                          target, goal, 0.0, detail)

    period = 1.0 / max(1.0, float(getattr(nav_config, "poll_hz", 5.0)))
    unknown = 0
    while clock() < deadline:
        state, message = navigator.status(run_id)
        if state == "SUCCEEDED":
            motion.stop()
            ok, moved = _creep_to_final(target_pose, target_base, motion,
                                        nav_config, deadline, clock, sleeper, log)
            robot = motion.pose()
            clearance = None
            if robot is not None:
                distance = math.hypot(target_pose.x - robot.x,
                                      target_pose.y - robot.y)
                clearance = max(0.0, distance - front)
            detail["creep"] = {
                "moved_m": round(moved, 3),
                "front_clearance_m": (None if clearance is None
                                      else round(clearance, 3)),
            }
            sat, why = _sit(motion, log)
            if not sat:
                return SeekResult(ERROR, why, target.detection, target, goal,
                                  0.0, detail)
            if not ok:
                return SeekResult(ERROR, "final creep 未完成（moved %.2f m，"
                                  "前缘约 %s）" % (moved, "?" if clearance is None
                                                  else "%.2f m" % clearance),
                                  target.detection, target, goal, 0.0, detail)
            message = ("导航到前缘 %.2f m，狗已趴下" % clearance
                       if clearance is not None else "导航到站位，狗已趴下")
            return SeekResult(READY, message, target.detection, target, goal,
                              0.0, detail)
        if state in ("FAILED", "CANCELED"):
            motion.stop()
            return SeekResult(ERROR, ("navigation: %s %s" % (state, message)).strip(),
                              target.detection, target, goal, 0.0, detail)
        if state == "UNKNOWN":
            unknown += 1
            if unknown >= 3:
                motion.stop()
                return SeekResult(ERROR, "navigation: 运行丢失 %s（%s）"
                                  % (run_id, message), target.detection, target,
                                  goal, 0.0, detail)
        sleeper(period)

    navigator.cancel(run_id)
    motion.stop()
    return SeekResult(TIMEOUT, "navigation: 导航超时", target.detection, target,
                      goal, 0.0, detail)


def run_seek(target: str, detector: Perception, motion: Motion,
             config: SeekConfig, timeout_s: float, *,
             clock: Callable[[], float] = time.monotonic,
             sleeper: Callable[[float], None] = time.sleep,
             before_look: Callable[[], bool] | None = None,
             frame_saver: Callable[[int, float], None] | None = None,
             log: logging.Logger | None = None,
             navigator: Navigator | None = None,
             navigation: NavigationConfig | None = None) -> SeekResult:
    """Scan until the first detection, then navigate to the stand-off and sit.

    With a navigator the approach is delegated to the navigation service; the
    direct ALIGN/TRACK path remains for the standalone harness and tests.
    """
    start = clock()
    deadline = start + max(0.0, float(timeout_s))
    target = (target or "").strip()
    if not target:
        return SeekResult(ERROR, "没给 target：要搜什么必须由调用方说", elapsed_s=0.0)
    log = log or logging.getLogger("object_seek")
    detail = {"scan": [], "track": [], "commands": 0, "status_history": []}

    if before_look is not None and not before_look():
        return SeekResult(ERROR, "arm_pose: 无法把臂摆到拍照姿态",
                          elapsed_s=clock() - start, detail=detail)

    best, failure = _scan(target, detector, motion, config, deadline, clock,
                          sleeper, detail, frame_saver, log)
    if failure is not None:
        failure.elapsed_s = clock() - start
        detail["status_history"].append(failure.status)
        return failure

    robot = (motion.pose() if best.map_pose is not None
             else _await_pose(motion, deadline, clock, sleeper, log))
    target_pose = _target_map(best, robot)
    if target_pose is None:
        motion.stop()
        detail["status_history"].append(ERROR)
        return SeekResult(ERROR, "localize: 目标没有 map/odom 位姿", best.detection,
                          best, None, clock() - start, detail)
    if navigator is not None:
        result = _navigate_to_target(best, target_pose, navigator, motion,
                                     navigation or NavigationConfig(), deadline,
                                     clock, sleeper, detail, log)
        result.elapsed_s = clock() - start
        detail["status_history"].append(result.status)
        return result
    kf = KalmanFilter2D(process_noise=config.kf_process_noise,
                        measurement_noise=config.kf_measurement_noise,
                        gate_m=config.kf_gate_m)
    kf.reset(target_pose.x, target_pose.y)
    log.info("selected %s score=%.3f at (%.2f, %.2f) odom",
             best.detection.label, best.detection.score, target_pose.x, target_pose.y)

    failure = _align(kf, motion, config, deadline, clock, sleeper, detail, log)
    if failure is not None:
        failure.elapsed_s = clock() - start
        detail["status_history"].append(failure.status)
        return failure

    result = _track(target, best, kf, detector, motion, config, deadline, clock,
                    sleeper, detail, log)
    result.elapsed_s = clock() - start
    detail["status_history"].append(result.status)
    return result
