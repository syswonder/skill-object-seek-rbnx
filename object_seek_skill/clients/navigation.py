"""Client for the navigation service (robonix/service/navigation/navigate).

The service owns the tuned Nav2 stack: planner, controller, velocity guard,
rotation shim. The skill only supplies a goal pose; it deliberately does not
publish /cmd_vel while navigation is active.
"""
from __future__ import annotations

import logging
import math

from ..seek import Pose2D
from . import mcp

log = logging.getLogger("object_seek.navigation")

NAVIGATE_CONTRACT = "robonix/service/navigation/navigate"


class NavigationClient:
    """Thin MCP wrapper: navigate -> run_id, then status/cancel by run_id."""

    def __init__(self, endpoint: str, timeout_s: float = 10.0):
        self.endpoint = mcp.clean_endpoint(endpoint)
        self.timeout_s = float(timeout_s)

    @classmethod
    def open(cls, skill, timeout_s: float = 10.0) -> "NavigationClient | None":
        endpoint = mcp.resolve(skill, NAVIGATE_CONTRACT, timeout_s=timeout_s)
        if not endpoint:
            log.warning("导航能力 %s 不可用", NAVIGATE_CONTRACT)
            return None
        return cls(endpoint)

    def navigate(self, goal: Pose2D, frame: str = "odom") -> str | None:
        """Send one goal; returns the run_id, or None when it was rejected."""
        yaw = float(goal.yaw)
        request = {"goal": {
            "header": {"stamp": {"sec": 0, "nanosec": 0},
                       "frame_id": str(frame)},
            "pose": {
                # The wrapper reads yaw from position.z by convention.
                "position": {"x": float(goal.x), "y": float(goal.y), "z": yaw},
                "orientation": {"x": 0.0, "y": 0.0,
                                "z": math.sin(yaw / 2.0),
                                "w": math.cos(yaw / 2.0)},
            },
        }}
        reply = mcp.call(self.endpoint, "navigate", request,
                         timeout_s=self.timeout_s, client_name="object_seek")
        if not reply.get("accepted"):
            log.warning("导航目标被拒绝：%s", reply.get("detail") or reply)
            return None
        run_id = str(reply.get("run_id") or "")
        return run_id or None

    def status(self, run_id: str) -> tuple[str, str]:
        """Return (state, detail). Unknown/lost runs report state UNKNOWN."""
        reply = mcp.call(self.endpoint, "status", {"run_id": str(run_id)},
                         timeout_s=self.timeout_s, client_name="object_seek")
        if not reply.get("known"):
            return "UNKNOWN", str(reply.get("detail") or reply)
        return str(reply.get("state") or ""), str(reply.get("detail") or "")

    def cancel(self, run_id: str) -> bool:
        reply = mcp.call(self.endpoint, "cancel", {"run_id": str(run_id)},
                         timeout_s=self.timeout_s, client_name="object_seek")
        return bool(reply.get("accepted"))
