"""Gripper-sweep multi-frame fusion for object_seek observations.

和抓取技能（skill-pick-depth-grasp + grasp_geometry/locate_batch）一致：
夹爪开合扫动时同一位姿拍多帧；彩色帧不融合，分别送检测；只对深度逐像素取中值，
把只在少数帧里挡住目标的指头补回来。
"""
from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("object_seek.fusion")

LOOP_S = 0.02
CLOSE_HOLD_S = 0.4
REOPEN_TICKS = 10
FUSE_MIN_GAP_PCT = 1.5


@dataclass
class FusedObservation:
    jpegs: list[bytes]
    depth_m: np.ndarray
    frames: int


def fuse_depth_frames(depths: list[np.ndarray], min_depth_m: float,
                      max_depth_m: float) -> np.ndarray:
    """同一相机位姿的多帧深度：按无效掩码去重 + 逐像素有效深度中值。

    与 grasp_geometry/locate_batch 的 _fuse_batch_depths 同一套规则：夹爪指头在深度图里
    是无效缺口，指头没动的重复帧按无效掩码变化 <1.5% 丢掉，再逐像素取中值补洞。
    """
    if not depths:
        raise ValueError("no depth frames")
    frames = [np.asarray(depth, dtype=np.float32) for depth in depths]
    shape = frames[0].shape
    if any(frame.shape != shape for frame in frames):
        raise ValueError("depth frame shape mismatch")
    kept: list[np.ndarray] = []
    prev_invalid = None
    for depth in frames:
        valid = (np.isfinite(depth) & (depth > float(min_depth_m))
                 & (depth < float(max_depth_m)))
        invalid = ~valid
        if prev_invalid is not None:
            gap = float(np.logical_xor(invalid, prev_invalid).mean()) * 100.0
            if gap < FUSE_MIN_GAP_PCT:
                continue
        kept.append(depth)
        prev_invalid = invalid
    stack = np.stack(kept, axis=0)
    valid = np.isfinite(stack) & (stack > float(min_depth_m)) & (stack < float(max_depth_m))
    fused = np.zeros(shape, dtype=np.float32)
    have = valid.any(axis=0)
    if have.any():
        masked = np.where(valid, stack, np.nan)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(masked, axis=0)
        fused[have] = median[have].astype(np.float32)
    return fused


def encode_jpeg(image: np.ndarray, quality: int = 95) -> bytes | None:
    import cv2
    ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return encoded.tobytes() if ok else None


class FusedSweep:
    """在同一相机位姿做一次夹爪开合快拍 → 融合彩色/深度。"""

    def __init__(self, perception, config, *, min_depth_m: float,
                 max_depth_m: float, clock=time.monotonic, sleep=time.sleep):
        self.perception = perception
        self.config = config
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self._clock = clock
        self._sleep = sleep
        self._warned = False

    def available(self) -> bool:
        checker = getattr(self.perception, "has_gripper", None)
        return bool(self.config.enabled and checker is not None and checker())

    def _warn_once(self, error: Exception) -> None:
        if not self._warned:
            log.warning("夹爪融合快拍失败，回退单帧：%s: %s",
                        type(error).__name__, error)
            self._warned = True

    def _gripper_state(self) -> tuple[list[float], float]:
        state = self.perception.gripper_state(max_age_s=1.0)
        if state is None:
            state = self._wait_gripper_state()
        if state is None:
            raise RuntimeError("没有新鲜的臂/夹爪反馈")
        joints, opening = state
        return list(joints), float(opening)

    def _wait_gripper_state(self, timeout_s: float = 1.0):
        deadline = self._clock() + max(0.0, float(timeout_s))
        while True:
            state = self.perception.gripper_state(max_age_s=2.0)
            if state is not None:
                return state
            if self._clock() >= deadline:
                return None
            self._sleep(LOOP_S)

    def _ensure_open(self, joints: list[float]) -> None:
        cfg = self.config
        opening = float(self._gripper_state()[1])
        if opening >= cfg.open_m - cfg.open_tol_m:
            return
        deadline = self._clock() + max(0.2, float(cfg.open_timeout_s))
        while self._clock() < deadline:
            self.perception.publish_arm_gripper(joints, cfg.open_m)
            self._sleep(LOOP_S)
            state = self.perception.gripper_state(max_age_s=2.0)
            if state is not None and float(state[1]) >= cfg.open_m - cfg.open_tol_m:
                return
        raise RuntimeError("夹爪没能张到满开位")

    def capture(self) -> FusedObservation | None:
        if not self.available():
            return None
        try:
            return self._capture()
        except Exception as error:  # noqa: BLE001 - 融合失败回退单帧
            self._warn_once(error)
            return None

    def _capture(self) -> FusedObservation:
        cfg = self.config
        joints, _opening = self._gripper_state()
        self._ensure_open(joints)
        state = self._gripper_state()
        start_m = max(cfg.close_m, min(cfg.open_m, float(state[1])))

        frames: list[tuple[np.ndarray, np.ndarray]] = []

        def snap() -> None:
            image, depth = self.perception.latest_frame()
            if image is None or depth is None:
                raise RuntimeError("取不到同帧彩色/深度")
            frames.append((np.asarray(image).copy(), np.asarray(depth).copy()))

        try:
            snap()
            total = max(2, int(cfg.frames))
            capture_at = [index / float(total - 1) for index in range(1, total - 1)]
            started = self._clock()
            while True:
                frac = min(1.0, (self._clock() - started) / cfg.sweep_s)
                target = start_m + (cfg.close_m - start_m) * frac
                self.perception.publish_arm_gripper(joints, target)
                self._sleep(LOOP_S)
                if capture_at and frac >= capture_at[0] - 1e-9:
                    capture_at.pop(0)
                    snap()
                if frac >= 1.0:
                    break
            hold_end = self._clock() + CLOSE_HOLD_S
            while self._clock() < hold_end:
                self.perception.publish_arm_gripper(joints, cfg.close_m)
                self._sleep(LOOP_S)
            snap()
        finally:
            # 无论成败都把夹爪放开，下一步扫描从张开位开始。
            for _ in range(REOPEN_TICKS):
                try:
                    self.perception.publish_arm_gripper(joints, cfg.open_m)
                except Exception:  # noqa: BLE001 - 收尾失败不改变结论
                    break
                self._sleep(LOOP_S)

        if len(frames) < 2:
            raise RuntimeError("融合帧不足")
        depth = fuse_depth_frames([frame[1] for frame in frames],
                                  self.min_depth_m, self.max_depth_m)
        jpegs = []
        for image, _depth in frames:
            jpeg = encode_jpeg(image)
            if jpeg is None:
                raise RuntimeError("彩色帧编码失败")
            jpegs.append(jpeg)
        return FusedObservation(jpegs=jpegs, depth_m=depth, frames=len(frames))
