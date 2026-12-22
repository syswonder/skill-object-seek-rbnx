"""Combined motion: continuous twist for tracking, MCP posture for sitting."""
from __future__ import annotations

import logging
from typing import Callable

from ..seek import Pose2D

log = logging.getLogger("object_seek.motion")


class CombinedMotion:
    def __init__(self, chassis, pose_provider: Callable[[], tuple | None]):
        self.chassis = chassis
        self._pose_tuple = pose_provider

    def rotate(self, degrees: float, timeout_s: float) -> bool:
        if self.chassis is None:
            return False
        return self.chassis.rotate(degrees, timeout_s)

    def drive(self, linear_mps: float, angular_rps: float) -> bool:
        if self.chassis is None or not hasattr(self.chassis, "drive"):
            return False
        return bool(self.chassis.drive(float(linear_mps), float(angular_rps)))

    def forward(self, meters: float, timeout_s: float) -> bool:
        if self.chassis is None:
            return False
        return self.chassis.forward(meters, timeout_s)

    def stop(self) -> None:
        # MCP move bursts stop by themselves; the twist path needs an explicit
        # zero so the chassis does not keep the last velocity command.
        if self.chassis is not None and hasattr(self.chassis, "stop"):
            try:
                self.chassis.stop()
            except Exception:  # noqa: BLE001
                pass

    def sit(self) -> bool:
        if self.chassis is None or not hasattr(self.chassis, "set_posture"):
            return False
        ok, detail = self.chassis.set_posture("sit")
        if not ok:
            log.warning("sit 失败：%s", detail)
        return bool(ok)

    def pose(self) -> Pose2D | None:
        value = self._pose_tuple()
        if value is None:
            return None
        try:
            x, y, yaw = value
        except (TypeError, ValueError):
            return None
        return Pose2D(float(x), float(y), float(yaw))
