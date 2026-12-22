"""Navigation service client: fire a Nav2 goal, then wait on the robot pose.

We deliberately do not depend on the navigation status tool: polling the robot
pose (mapping `get_pose`) keeps this client to one MCP contract.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Callable

from . import mcp

log = logging.getLogger("object_seek.nav")

CONTRACT = "robonix/service/navigation/navigate"


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class NavClient:
    def __init__(self, endpoint: str, config, timeout_s: float = 15.0):
        self.endpoint = endpoint
        self.config = config
        self.timeout_s = float(timeout_s)

    @classmethod
    def open(cls, skill, config, timeout_s: float = 10.0) -> "NavClient | None":
        endpoint = mcp.resolve(skill, CONTRACT, timeout_s=timeout_s)
        if not endpoint:
            log.warning("导航服务 %s 不可用；只能原地扫视", CONTRACT)
            return None
        return cls(endpoint, config)

    def _goal_args(self, pose, frame_id: str = "map") -> dict:
        # Navigation treats goal.pose.position.z as yaw (radians); orientation
        # is identity. This matches pilot_soul.md and _navigate_impl.
        return {"goal": {
            "header": {"frame_id": str(frame_id),
                       "stamp": {"sec": 0, "nanosec": 0}},
            "pose": {
                "position": {"x": float(pose.x), "y": float(pose.y),
                             "z": float(pose.yaw)},
                "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            },
        }}

    def send(self, pose, frame_id: str = "map",
             timeout_s: float | None = None) -> tuple[bool, str]:
        reply = mcp.call(self.endpoint, "navigate", self._goal_args(pose, frame_id),
                         timeout_s=timeout_s or self.timeout_s,
                         client_name="object_seek")
        accepted = reply.get("accepted")
        if accepted is None:
            accepted = reply.get("success", False)
        detail = str(reply.get("detail") or reply.get("message") or reply)
        return bool(accepted), detail

    def wait_until(self, pose, pose_provider: Callable[[], tuple | None],
                   *, timeout_s: float | None = None,
                   clock: Callable[[], float] = time.monotonic,
                   sleeper: Callable[[float], None] = time.sleep) -> bool:
        cfg = self.config
        deadline = clock() + float(timeout_s if timeout_s is not None
                                   else cfg.wait_timeout_s)
        while clock() < deadline:
            current = pose_provider()
            if current is not None:
                x, y, yaw = current
                distance = math.hypot(pose.x - x, pose.y - y)
                yaw_error = abs(_wrap_angle(pose.yaw - yaw))
                if (distance <= cfg.goal_tolerance_m
                        and yaw_error <= cfg.goal_tolerance_yaw_rad):
                    return True
            sleeper(cfg.poll_s)
        log.warning("导航到 (%.2f, %.2f) 超时（%.1f s）", pose.x, pose.y,
                    float(timeout_s if timeout_s is not None else cfg.wait_timeout_s))
        return False

    def go(self, pose, pose_provider: Callable[[], tuple | None], *,
           frame_id: str = "map", timeout_s: float | None = None,
           clock: Callable[[], float] = time.monotonic,
           sleeper: Callable[[float], None] = time.sleep) -> bool:
        ok, detail = self.send(pose, frame_id=frame_id)
        if not ok:
            log.warning("导航目标被拒绝：%s", detail)
            return False
        return self.wait_until(pose, pose_provider, timeout_s=timeout_s,
                               clock=clock, sleeper=sleeper)
