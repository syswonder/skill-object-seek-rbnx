"""Chassis motion via the existing primitive MCP capabilities.

The seek loop uses bounded `move` bursts (odom-closed-loop, speed limits) rather
than publishing /cmd_vel directly, so it cannot bypass the chassis primitive's
own checks.
"""
from __future__ import annotations

import json
import logging
import math
import time

from . import mcp

log = logging.getLogger("object_seek.chassis")

CONTRACTS = {
    "move": "robonix/primitive/chassis/move",
    "posture": "robonix/primitive/chassis/posture",
}

# ROS 2 contracts used by the high-rate turn. The primitive exposes the same
# /cmd_vel path nav2 drives; its MCP move(rotate_deg) closed loop runs at only
# 0.60 rad/s and makes the S10's step-turn slide.
TWIST_CONTRACT = "robonix/primitive/chassis/twist_in"
ODOM_CONTRACT = "robonix/primitive/chassis/odom"


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _move_status(reply: dict) -> tuple[bool, str]:
    raw = reply.get("status", reply)
    if isinstance(raw, dict):
        raw = raw.get("data", raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return raw == "done", raw
        raw = parsed if isinstance(parsed, dict) else {"error": str(parsed)}
    if isinstance(raw, dict):
        if raw.get("status") == "done":
            return True, "done"
        if raw.get("success") is True:
            return True, str(raw.get("message") or "done")
        return False, str(raw.get("error") or raw.get("detail") or raw)
    return False, str(reply)


class ChassisClient:
    def __init__(self, move_endpoint: str, posture_endpoint: str | None,
                 timeout_s: float = 20.0):
        self.move_endpoint = move_endpoint
        self.posture_endpoint = posture_endpoint
        self.timeout_s = float(timeout_s)

    @classmethod
    def open(cls, skill, timeout_s: float = 10.0) -> "ChassisClient | None":
        move = mcp.resolve(skill, CONTRACTS["move"], timeout_s=timeout_s)
        if not move:
            log.warning("底盘 %s 不可用；object_seek 无法移动", CONTRACTS["move"])
            return None
        posture = mcp.resolve(skill, CONTRACTS["posture"], timeout_s=timeout_s)
        if not posture:
            log.warning("底盘 %s 不可用（不影响 move）", CONTRACTS["posture"])
        return cls(move, posture)

    def move(self, *, forward_m: float = 0.0, rotate_deg: float = 0.0,
             timeout_s: float | None = None) -> tuple[bool, str]:
        command = {"forward_m": float(forward_m), "rotate_deg": float(rotate_deg)}
        reply = mcp.call(self.move_endpoint, "move", {"command": command},
                         timeout_s=timeout_s or self.timeout_s,
                         client_name="object_seek")
        return _move_status(reply)

    def rotate(self, degrees: float, timeout_s: float | None = None) -> bool:
        ok, detail = self.move(rotate_deg=float(degrees), timeout_s=timeout_s)
        if not ok:
            log.warning("rotate %.1f° 失败：%s", degrees, detail)
        return ok

    def forward(self, meters: float, timeout_s: float | None = None) -> bool:
        ok, detail = self.move(forward_m=float(meters), timeout_s=timeout_s)
        if not ok:
            log.warning("forward %.2f m 失败：%s", meters, detail)
        return ok

    def get_posture(self, timeout_s: float = 8.0) -> str:
        if not self.posture_endpoint:
            return ""
        reply = mcp.call(self.posture_endpoint, "get_posture", {},
                         timeout_s=timeout_s, client_name="object_seek")
        if isinstance(reply, dict):
            return str(reply.get("posture") or "")
        return ""

    def set_posture(self, name: str, timeout_s: float = 30.0) -> tuple[bool, str]:
        if not self.posture_endpoint:
            return False, "posture capability unavailable"
        reply = mcp.call(self.posture_endpoint, "posture",
                         {"posture_name": str(name)}, timeout_s=timeout_s,
                         client_name="object_seek")
        if "success" in reply:
            return bool(reply.get("success")), str(reply.get("message") or reply)
        return False, f"posture 返回体异常：{json.dumps(reply, ensure_ascii=False)[:200]}"


class HighSpeedRotate:
    """Turn with the chassis ROS twist_in + odom, keep MCP for straight moves.

    The primitive's `move(rotate_deg)` closes on odom at `ang_speed_rps=0.60`.
    On this chassis the step-turn slides at that speed; nav2 and the field
    tests use `/cmd_vel` at 1.2 rad/s instead. This wrapper publishes the same
    twist stream on the shared camera node (already spinning) and stops on the
    measured odom yaw, so a step's angle does not accumulate open-loop error.
    """

    def __init__(self, mcp_chassis: "ChassisClient | None", perception,
                 motion_cfg):
        self._mcp = mcp_chassis
        self._perception = perception
        self.cfg = motion_cfg

    def _fallback_rotate(self, degrees: float, timeout_s: float | None) -> bool:
        if self._mcp is None:
            return False
        return self._mcp.rotate(float(degrees), timeout_s)

    def _wait_yaw(self, max_age_s: float, wait_s: float = 2.0):
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            yaw = self._perception.odom_yaw(max_age_s)
            if yaw is not None:
                return yaw
            time.sleep(0.05)
        return None

    def rotate(self, degrees: float, timeout_s: float | None = None) -> bool:
        cfg = self.cfg
        timeout = float(timeout_s or getattr(cfg, "motion_timeout_s", 20.0))
        if (not getattr(cfg, "fast_rotate_enabled", True)
                or self._perception is None
                or not self._perception.has_twist()):
            return self._fallback_rotate(degrees, timeout_s)

        max_age = float(getattr(cfg, "fast_rotate_odom_max_age_s", 1.0))
        start = self._wait_yaw(max_age)
        if start is None:
            log.warning("高速旋转没有 odom，回退 chassis/move 0.60 rad/s")
            return self._fallback_rotate(degrees, timeout_s)

        target = _wrap(start + math.radians(float(degrees)))
        tolerance = math.radians(float(getattr(cfg, "fast_rotate_tolerance_deg", 3.0)))
        max_speed = float(getattr(cfg, "fast_rotate_rad_s", 1.2))
        min_speed = float(getattr(cfg, "fast_rotate_min_rad_s", 0.35))
        period = 1.0 / max(1.0, float(getattr(cfg, "fast_rotate_publish_hz", 20.0)))
        deadline = time.monotonic() + max(1.0, timeout)
        log.info("高速旋转 %.1f°：odom 闭环，%.1f rad/s，容差 %.1f°",
                 degrees, max_speed, math.degrees(tolerance))
        try:
            while time.monotonic() < deadline:
                yaw = self._perception.odom_yaw(max_age)
                if yaw is None:
                    log.warning("旋转中 odom 过期，停车并失败")
                    return False
                remaining = _wrap(target - yaw)
                if abs(remaining) <= tolerance:
                    return True
                speed = min(max_speed, max(min_speed, abs(remaining) * 1.5))
                self._perception.publish_twist(math.copysign(speed, remaining))
                time.sleep(period)
            log.warning("高速旋转 %.1f° 超时（%.1f s）", degrees, timeout)
            return False
        finally:
            for _ in range(4):
                self._perception.publish_twist(0.0)
                time.sleep(0.02)

    def drive(self, linear_mps: float, angular_rps: float) -> bool:
        if self._perception is None or not self._perception.has_twist():
            return False
        self._perception.publish_twist(float(angular_rps), float(linear_mps))
        return True

    def forward(self, meters: float, timeout_s: float | None = None) -> bool:
        if self._mcp is None:
            return False
        return self._mcp.forward(float(meters), timeout_s)

    def stop(self) -> None:
        if self._perception is not None:
            self._perception.publish_twist(0.0)

    def get_posture(self, timeout_s: float = 8.0) -> str:
        return self._mcp.get_posture(timeout_s) if self._mcp is not None else ""

    def set_posture(self, name: str, timeout_s: float = 30.0) -> tuple[bool, str]:
        if self._mcp is None:
            return False, "chassis MCP unavailable"
        return self._mcp.set_posture(name, timeout_s)
