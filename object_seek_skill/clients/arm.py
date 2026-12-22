"""Piper arm pose control for the arm-mounted Gemini camera.

The skill only needs one operation: drive the six joints to the configured
photo pose and wait for the motion to finish. It uses piper_ctl's MCP
`execute_joint_trajectory`, so no ROS joint-command plumbing is needed here.

Note: the chassis primitive's arm-home guard may move the arm home before a
chassis motion. The seek loop re-applies this photo pose after every motion,
so the camera is at the configured pose when a frame is captured. Keeping the
photo pose equal to the guard's home pose avoids the extra arm motion.
"""
from __future__ import annotations

import json
import logging

from . import mcp

log = logging.getLogger("object_seek.arm")

CONTRACT = "robonix/primitive/arm/execute_joint_trajectory"
JOINT_STATES_CONTRACT = "robonix/primitive/arm/joint_states"
JOINT_COMMAND_CONTRACT = "robonix/primitive/arm/joint_command"


def _status(reply) -> tuple[bool, str]:
    """Parse the piper_ctl trajectory response without assuming one shape."""
    if not isinstance(reply, dict):
        return False, str(reply)
    if "success" in reply:
        return bool(reply["success"]), str(reply.get("message") or reply.get("detail")
                                          or reply)
    raw = reply.get("status", reply.get("result", reply))
    if isinstance(raw, dict):
        if "success" in raw:
            return bool(raw["success"]), str(raw.get("message") or raw)
        raw = raw.get("status", raw)
    if isinstance(raw, str):
        text = raw.strip()
        try:
            parsed = json.loads(text)
        except ValueError:
            return text.lower() in ("done", "ok", "success", "completed"), text
        return _status(parsed) if isinstance(parsed, dict) else (False, text)
    if isinstance(raw, dict):
        if str(raw.get("status", "")).lower() in ("done", "ok", "success", "completed"):
            return True, str(raw)
        return False, str(raw.get("error") or raw)
    return False, str(reply)


class ArmClient:
    def __init__(self, endpoint: str, default_timeout_s: float = 60.0):
        self.endpoint = mcp.clean_endpoint(endpoint)
        self.default_timeout_s = float(default_timeout_s)

    @classmethod
    def open(cls, skill) -> "ArmClient | None":
        endpoint = mcp.resolve(skill, CONTRACT, timeout_s=10.0)
        if not endpoint:
            log.warning("臂能力 %s 不可用；无法设置拍照姿态", CONTRACT)
            return None
        return cls(endpoint)

    def move_to(self, joints_deg, speed_percent: int = 30,
                timeout_s: float | None = None) -> bool:
        try:
            joints = [float(v) for v in joints_deg]
        except (TypeError, ValueError):
            log.error("拍照姿态不是数字：%r", joints_deg)
            return False
        if len(joints) != 6:
            log.error("拍照姿态不是 6 个关节角：%d", len(joints))
            return False
        reply = mcp.call(self.endpoint, "execute_joint_trajectory", {
            "waypoints": [{"name": "object_seek_photo", "joints_deg": joints}],
            "speed_percent": int(speed_percent),
        }, timeout_s=timeout_s or self.default_timeout_s,
            client_name="object_seek")
        ok, detail = _status(reply)
        if ok:
            log.info("拍照姿态已就位：%s", [round(v, 1) for v in joints])
        else:
            log.warning("拍照姿态失败：%s", detail)
        return ok
