# SPDX-License-Identifier: MulanPSL-2.0
"""object_seek: one-shot find, approach to the grasp stand-off, sit.

Lifecycle mirrors depth_grasp:

    CMD_INIT       parse config only (no atlas/ROS)
    CMD_ACTIVATE   resolve chassis/camera/arm; start RGB-D + HTTP detector
    CMD_DEACTIVATE tear down

The skill finds and approaches; it never grasps. At READY the dog is sitting
0.25 m in front of the target, and the pilot can call
depth_grasp.pick_pick(object_name).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from robonix_api import ATLAS, Err, Ok, Skill

from search_mcp import Find_Request, Find_Response

from .clients import arm as arm_mod
from .clients import chassis as chassis_mod
from .clients import detectors, fusion as fusion_mod, motion as motion_mod
from .clients import navigation as navigation_mod
from .config import Config
from .seek import (
    ERROR, INACTIVE, Pose2D, READY, SeekResult, run_seek,
)

log = logging.getLogger("object_seek")

NAMESPACE = "robonix/skill/search"
D_FIND = NAMESPACE + "/find"


skill = Skill(id=os.environ.get("ROBONIX_CAPABILITY_ID", "object_seek"),
              namespace=NAMESPACE)


@dataclass
class Runtime:
    config: Config | None = None
    chassis: object = None
    arm: object = None
    detector: object = None
    perception: object = None
    motion: object = None
    navigator: object = None
    pose_provider: object = None
    lock: object = field(default_factory=threading.Lock)


_state = Runtime()


def _pose_dict(pose: Pose2D | None) -> dict | None:
    if pose is None:
        return None
    return {"x": round(pose.x, 3), "y": round(pose.y, 3),
            "yaw": round(pose.yaw, 3)}


def _detail(result: SeekResult) -> dict:
    detail = dict(result.detail or {})
    detail.update({
        "status": result.status,
        "elapsed_s": round(result.elapsed_s, 3),
        "goal": _pose_dict(result.goal),
    })
    if result.target is not None:
        detail["target"] = {
            "bearing_deg": round(float(result.target.bearing_deg), 2),
            "range_m": round(float(result.target.range_m), 3),
            "map_pose": _pose_dict(result.target.map_pose),
        }
    if result.detection is not None:
        detail["detection"] = {
            "label": result.detection.label,
            "score": round(float(result.detection.score), 4),
            "bbox": list(result.detection.bbox) if result.detection.bbox else None,
        }
    return detail


def _error(message: str, status: str = ERROR) -> Find_Response:
    return Find_Response(
        success=False, status=status, message=message, label="",
        x=0.0, y=0.0, z=0.0, yaw=0.0,
        goal_x=0.0, goal_y=0.0, goal_yaw=0.0, bearing_deg=0.0,
        range_m=0.0, confidence=0.0, detail_json="{}",
    )


def _raise_on_failure(response: Find_Response) -> Find_Response:
    """失败一律以**调用错误**返回，而不是成功响应里带 success=false。

    executor 判一个节点成不成，看的是这次能力调用有没有失败（MCP 的 is_error），
    不看响应体里的 success 字段（见 robonix executor 的 dispatch/mcp.rs）。2026-12-11
    13:54 就是这样：find 报"localize: 目标没有 map/odom 位姿"，调用本身仍是成功，
    sequence 照常派发下一步，pick 原地趴下抓空。抬高成异常后 FastMCP 会带 isError，
    executor 记 Failed，sequence 才会停下来等 pilot 重新规划。
    """
    if not response.success:
        raise RuntimeError(f"{response.status}: {response.message}")
    return response


def _response(result: SeekResult) -> Find_Response:
    detection = result.detection
    state = result.target
    pose = None
    if state is not None and state.map_pose is not None:
        pose = state.map_pose
    elif detection is not None:
        pose = detection.map_pose
    goal = result.goal
    return Find_Response(
        success=bool(result.status == READY),
        status=str(result.status),
        message=str(result.message),
        label=str(detection.label) if detection is not None else "",
        x=float(pose.x) if pose is not None else 0.0,
        y=float(pose.y) if pose is not None else 0.0,
        z=float(detection.z) if detection is not None else 0.0,
        yaw=float(pose.yaw) if pose is not None else 0.0,
        goal_x=float(goal.x) if goal is not None else 0.0,
        goal_y=float(goal.y) if goal is not None else 0.0,
        goal_yaw=float(goal.yaw) if goal is not None else 0.0,
        bearing_deg=float(state.bearing_deg) if state is not None else 0.0,
        range_m=float(state.range_m) if state is not None else 0.0,
        confidence=float(detection.score) if detection is not None else 0.0,
        detail_json=json.dumps(_detail(result), ensure_ascii=False, default=str),
    )


def _make_frame_saver(out_dir: str, perception):
    root = os.path.expandvars(os.path.expanduser(out_dir))

    def save(index: int, yaw_deg: float) -> None:
        os.makedirs(root, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = os.path.join(root, f"scan_{index:02d}_yaw{yaw_deg:.0f}_{stamp}")
        jpeg = perception.latest_jpeg() if perception is not None else None
        if jpeg:
            with open(base + ".jpg", "wb") as handle:
                handle.write(jpeg)
        depth = perception.latest_depth_m() if perception is not None else None
        if depth is not None:
            np.save(base + "_depth.npy", depth)
        log.info("scan frame saved: %s", base)

    return save


# ---------------------------------------------------------------- lifecycle

@skill.on_init
def on_init(cfg):
    try:
        _state.config = Config.from_cfg(cfg or {})
    except Exception as error:  # noqa: BLE001
        return Err(f"配置解析失败：{error}")
    log.info("object_seek 配置：detector=http timeout=%.0fs 词表=%s",
             _state.config.timeout_s, _state.config.detector.targets)
    return Ok()


@skill.on_activate
def on_activate():
    if _state.motion is not None:
        return Ok()
    config = _state.config
    if config is None:
        return Err("还没收到 CMD_INIT 的配置")
    try:
        with _state.lock:
            chassis = chassis_mod.ChassisClient.open(skill)

            # Gemini RGB-D only: color + registered depth + CameraInfo.
            from .clients.perception import CameraRgbd, resolve_ros_topic
            camera_topic = config.perception.camera_topic
            if not camera_topic:
                camera_topic, _ = resolve_ros_topic(
                    skill, config.perception.camera_contract)
            depth_topic = config.perception.depth_topic
            if not depth_topic:
                depth_topic, _ = resolve_ros_topic(
                    skill, config.perception.depth_contract)
            info_topic = config.perception.info_topic
            if not info_topic:
                info_topic, _ = resolve_ros_topic(
                    skill, config.perception.camera_info_contract)

            # Continuous tracking uses the chassis twist_in + odom. Pin the
            # chassis provider because FAST-LIO also declares /odom.
            chassis_provider_id = config.chassis_provider_id
            if not chassis_provider_id:
                try:
                    chassis_provider_id = ATLAS.find_unique_capability(
                        contract_id=chassis_mod.CONTRACTS["move"],
                        transport="mcp").provider_id
                except Exception as error:  # noqa: BLE001
                    log.warning("无法确定底盘 provider id（%s）", error)
            cmd_topic = odom_topic = ""
            if config.motion.fast_rotate_enabled:
                try:
                    cmd_topic, _ = resolve_ros_topic(
                        skill, chassis_mod.TWIST_CONTRACT, timeout_s=5.0,
                        provider_id=chassis_provider_id)
                    odom_topic, _ = resolve_ros_topic(
                        skill, chassis_mod.ODOM_CONTRACT, timeout_s=5.0,
                        provider_id=chassis_provider_id)
                except Exception as error:  # noqa: BLE001
                    log.warning("twist/odom 话题解析失败（%s）；无法连续跟踪", error)
                    cmd_topic = odom_topic = ""

            pose_source = {"fn": lambda: None}

            def pose_provider():
                return pose_source["fn"]()

            arm_joint_states_topic = arm_joint_command_topic = ""
            if config.gripper.enabled:
                try:
                    arm_joint_states_topic, _ = resolve_ros_topic(
                        skill, arm_mod.JOINT_STATES_CONTRACT, timeout_s=3.0)
                    arm_joint_command_topic, _ = resolve_ros_topic(
                        skill, arm_mod.JOINT_COMMAND_CONTRACT, timeout_s=3.0)
                except Exception as error:  # noqa: BLE001
                    log.warning("夹爪融合快拍不可用（%s）；拍照观察回退单帧", error)
                    arm_joint_states_topic = arm_joint_command_topic = ""

            perception = CameraRgbd(config.perception, pose_provider)
            perception.start(camera_topic, depth_topic, info_topic,
                             odom_topic=odom_topic, cmd_topic=cmd_topic,
                             arm_joint_states_topic=arm_joint_states_topic,
                             arm_joint_command_topic=arm_joint_command_topic)
            pose_source["fn"] = perception.odom_pose

            fast_chassis = chassis
            if cmd_topic and odom_topic:
                fast_chassis = chassis_mod.HighSpeedRotate(
                    chassis, perception, config.motion)
            motion = motion_mod.CombinedMotion(fast_chassis, pose_provider)

            fused_capture = None
            if config.gripper.enabled and arm_joint_states_topic and arm_joint_command_topic:
                fused_capture = fusion_mod.FusedSweep(
                    perception, config.gripper,
                    min_depth_m=config.perception.min_depth_m,
                    max_depth_m=config.perception.max_depth_m)

            detector = detectors.build_detector(
                config, perception, fused_capture=fused_capture)
            if detector is None:
                perception.close()
                raise RuntimeError("没有可用的 HTTP 检测后端")

            arm = arm_mod.ArmClient.open(skill) if config.arm.enabled else None
            if config.arm.enabled and arm is None:
                log.warning("拍照姿态已启用，但臂能力不可用；相机将停在当前姿态")

            navigator = None
            if config.navigation.enabled:
                navigator = navigation_mod.NavigationClient.open(skill)
                if navigator is None:
                    log.warning("导航服务不可用；find 会在找目标前报错")
            _state.chassis = fast_chassis
            _state.arm = arm
            _state.motion = motion
            _state.perception = perception
            _state.detector = detector
            _state.navigator = navigator
            _state.pose_provider = pose_provider
        log.info("object_seek 已激活（chassis=%s detector=http twist=%s "
                 "navigator=%s 词表=%s）",
                 chassis is not None, bool(cmd_topic and odom_topic),
                 navigator is not None, config.detector.targets)
        return Ok()
    except Exception as error:  # noqa: BLE001
        log.exception("激活失败")
        _teardown()
        return Err(f"激活失败：{error}")


@skill.on_deactivate
def on_deactivate():
    _teardown()
    return Ok()


def _teardown() -> None:
    with _state.lock:
        if _state.perception is not None:
            try:
                _state.perception.close()
            except Exception:  # noqa: BLE001
                pass
        _state.chassis = None
        _state.arm = None
        _state.detector = None
        _state.perception = None
        _state.motion = None
        _state.navigator = None
        _state.pose_provider = None


# ---------------------------------------------------------------- tool

@skill.mcp(D_FIND)
def find(request: Find_Request) -> Find_Response:
    """视觉找物-接近技能：用户要“在某区域/附近找某物体/找X”时优先用它，不要自己用相机快照+底盘转动人工找。target 必须用英文词表：red carrot toy（胡萝卜/红萝卜）、yellow potato toy（土豆）；技能显示 inactive 是懒激活，可直接调用。调用后原地 360° 扫描，首次看到即用导航走到目标正前方 0.25 m 停车趴下；返回 READY 后由 depth_grasp.pick_pick 抓取。

    - `target`：必填，且只能是一个词表里的英文品类（`red carrot toy` / `yellow potato toy`），不能写中文、逗号列表或多品类。
    - `timeout_s`：整次预算（秒）；0=默认。

    调用时机：pilot 先用 navigation 把狗带到用户说的目标区域（例如茶水间），到达后调用本技能；`scene.scene_find` 只查已登记物体，返回空后必须接着用本技能用相机找。站位固定为狗前缘到目标 0.25 m（部署配置 `navigation.final_stand_off_m`），不接受距离参数。一次调用：原地扫描 → 第一次看到目标就停 → 导航到目标前方的巡航点 → 用 odom 直线蹭到前缘净距 → 停车趴下。转满一圈没看到直接返回 `not_found`，不再换点扫。需要抓取时，在 READY 后直接调用 `depth_grasp.pick_pick`；需要带到别的区域放下时，再导航到目标区域并调用 `depth_grasp.pick_put_down`。
    """
    config = _state.config
    if config is None or _state.detector is None or _state.motion is None:
        return _raise_on_failure(_error("技能还没激活（第一次调用前 executor 才会激活它）",
                                        INACTIVE))
    target = (request.target or "").strip()
    if not target:
        return _raise_on_failure(_error("没给 target：每次请求必须给且仅给一个品类"))
    separators = (",", ";", "|", "，", "、", "\n")
    if any(sep in target for sep in separators) or target.startswith("["):
        return _raise_on_failure(_error("一次只能给一个品类；target 不能是列表或多品类"))
    allowed = list(config.detector.targets or [])
    if allowed:
        lower = {item.lower() for item in allowed}
        if target.lower() not in lower:
            return _raise_on_failure(_error(f"target 不在词表：{target!r}；可选：{allowed}"))

    probe = getattr(_state.detector, "probe", None)
    if probe is not None:
        ok, why = probe()
        if not ok:
            log.error("检测服务不可用：%s", why)
            return _raise_on_failure(_error(f"检测服务不可用：{why}", ERROR))

    timeout_s = float(request.timeout_s) if request.timeout_s > 0 else config.timeout_s
    motion_config = config.motion
    nav_config = config.navigation

    navigator = _state.navigator
    if config.navigation.enabled and navigator is None:
        # The service may have come up after activation; retry once per call.
        navigator = navigation_mod.NavigationClient.open(skill)
        _state.navigator = navigator
    if config.navigation.enabled and navigator is None:
        return _raise_on_failure(_error("导航服务不可用：robonix/service/navigation/navigate 没解析到"))

    arm = _state.arm

    def before_look() -> bool:
        if arm is None:
            return True
        return arm.move_to(config.arm.photo_joints_deg,
                           config.arm.speed_percent,
                           config.arm.timeout_s)

    frame_saver = None
    if config.out_dir:
        frame_saver = _make_frame_saver(config.out_dir, _state.perception)

    with _state.lock:
        clearance = (nav_config.final_stand_off_m if config.navigation.enabled
                     else config.motion.stand_off_m)
        log.info("开始找「%s」：转到第一次看到即停，前缘=%.2f m，预算 %.0f s，"
                 "导航=%s，拍照姿态 %s", target, clearance, timeout_s,
                 navigator is not None, [round(v, 1) for v in config.arm.photo_joints_deg])
        result = run_seek(target, _state.detector, _state.motion, motion_config,
                          timeout_s, before_look=before_look,
                          frame_saver=frame_saver, log=log,
                          navigator=navigator if config.navigation.enabled else None,
                          navigation=nav_config)
    log.info("搜索结束：%s（%.1f s）", result.status, result.elapsed_s)
    return _raise_on_failure(_response(result))


def main() -> int:
    # SIGUSR1 时把所有线程的调用栈打到 stderr，便于排查卡死（kill -USR1 <pid>）。
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    skill.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
