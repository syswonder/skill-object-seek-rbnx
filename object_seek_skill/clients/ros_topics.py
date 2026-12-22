"""Resolve ROS 2 primitive topics via atlas (no sensor logic here)."""
from __future__ import annotations

import time


def resolve_ros_topic(skill, contract_id: str,
                      timeout_s: float = 10.0) -> tuple[str, str]:
    """Resolve a ROS2 primitive topic via atlas; raise when unavailable."""
    from robonix_api import ATLAS
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        try:
            view = ATLAS.find_unique_capability(contract_id=contract_id,
                                                transport="ros2")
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
