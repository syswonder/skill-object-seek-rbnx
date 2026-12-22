"""Gripper-sweep multi-frame fusion tests: pure numpy + fakes, no ROS."""
from __future__ import annotations

import unittest

import numpy as np

from object_seek_skill.clients.detectors import HttpDetector
from object_seek_skill.clients.fusion import (
    FusedObservation, FusedSweep, fuse_depth_frames,
)
from object_seek_skill.config import Config, GripperConfig
from object_seek_skill.seek import Detection, TargetState


class StepClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, dt):
        self.now += max(0.001, float(dt))


class FakeSweepPerception:
    def __init__(self, width=32, height=24):
        self.opening = 0.0
        self.joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.published = []
        self.width = width
        self.height = height
        self.captures = 0

    def has_gripper(self):
        return True

    def gripper_state(self, max_age_s=1.0):
        return self.joints, self.opening

    def publish_arm_gripper(self, joints, opening_m):
        self.opening = float(opening_m)
        self.published.append((tuple(joints), self.opening))
        return True

    def latest_frame(self):
        image = np.full((self.height, self.width, 3), 240, dtype=np.uint8)
        depth = np.full((self.height, self.width), 2.0, dtype=np.float32)
        travel = max(1e-6, 0.102 - 0.005)
        col = int(round((0.102 - self.opening) / travel * (self.width - 3)))
        col = max(0, min(self.width - 2, col))
        image[:, col:col + 2] = 0
        depth[:, col:col + 2] = 0.0
        self.captures += 1
        return image, depth


class FakeFusedCapture:
    def __init__(self, observation):
        self.observation = observation
        self.calls = 0

    def capture(self):
        self.calls += 1
        return self.observation


class FakeDetectorPerception:
    def __init__(self):
        self.seen_depth = None

    def latest_jpeg(self):
        return b"live"

    def localize(self, detection, depth_m=None):
        self.seen_depth = depth_m
        return TargetState(detection, 0.0, 2.0, None)


class TestFuseDepth(unittest.TestCase):
    def test_depth_median_removes_finger_occlusion(self):
        base = np.full((10, 20), 2.0, dtype=np.float32)
        depths = []
        for col in (2, 9, 16):
            depth = base.copy()
            depth[:, col:col + 2] = 0.0
            depths.append(depth)
        fused = fuse_depth_frames(depths, 0.1, 8.0)
        self.assertEqual(fused.shape, base.shape)
        self.assertTrue(np.allclose(fused, 2.0))

    def test_invalid_frames_ignored_and_all_invalid_is_zero(self):
        first = np.full((2, 2), 2.0, dtype=np.float32)
        second = first.copy()
        third = first.copy()
        first[0, 0] = 0.0
        second[0, 0] = np.nan
        third[0, 0] = 0.0
        depth = fuse_depth_frames([first, second, third], 0.1, 8.0)
        self.assertEqual(float(depth[0, 0]), 0.0)
        self.assertAlmostEqual(float(depth[1, 1]), 2.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            fuse_depth_frames([np.zeros((2, 2)), np.zeros((3, 3))], 0.1, 8.0)


class TestFusedSweep(unittest.TestCase):
    def test_sweep_captures_fused_frame_and_reopens(self):
        clock = StepClock()
        perception = FakeSweepPerception()
        config = GripperConfig(enabled=True, open_m=0.102, close_m=0.005,
                               frames=3, sweep_s=0.12, open_timeout_s=0.5)
        sweep = FusedSweep(perception, config, min_depth_m=0.1,
                           max_depth_m=8.0, clock=clock, sleep=clock.sleep)
        result = sweep.capture()
        self.assertIsInstance(result, FusedObservation)
        self.assertEqual(result.frames, 3)
        self.assertEqual(len(result.jpegs), 3)
        self.assertEqual(perception.captures, 3)
        self.assertAlmostEqual(perception.opening, 0.102)
        import cv2
        for jpeg in result.jpegs:
            decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape, (24, 32, 3))
            self.assertGreater(float(decoded.mean()), 180.0)
        self.assertTrue(np.allclose(result.depth_m, 2.0))

    def test_missing_gripper_state_falls_back(self):
        class NoState(FakeSweepPerception):
            def gripper_state(self, max_age_s=1.0):
                return None

        config = GripperConfig(enabled=True, frames=3, sweep_s=0.05)
        clock = StepClock()
        sweep = FusedSweep(NoState(), config, min_depth_m=0.1,
                           max_depth_m=8.0, clock=clock, sleep=clock.sleep)
        self.assertIsNone(sweep.capture())

    def test_disabled_never_captures(self):
        perception = FakeSweepPerception()
        config = GripperConfig(enabled=False)
        sweep = FusedSweep(perception, config, min_depth_m=0.1,
                           max_depth_m=8.0)
        self.assertIsNone(sweep.capture())
        self.assertEqual(perception.captures, 0)


class TestDetectorUsesFusedObservation(unittest.TestCase):
    def test_observation_detects_each_raw_frame_and_uses_fused_depth(self):
        perception = FakeDetectorPerception()
        observation = FusedObservation(
            jpegs=[b"frame-a", b"frame-b"],
            depth_m=np.full((2, 2), 2.0, dtype=np.float32), frames=2)
        capture = FakeFusedCapture(observation)
        detector = HttpDetector(perception, "http://x/detect", 0.25, 1.0, 4,
                                fused_capture=capture)
        seen = []

        def fake_detect_jpeg(jpeg, target):
            seen.append(jpeg)
            return [Detection(label=target, score=0.5, bbox=(0, 0, 1, 1))]

        detector._detect_jpeg = fake_detect_jpeg
        detections = detector.detect_observation("red carrot toy")
        self.assertEqual(len(detections), 2)
        self.assertEqual(capture.calls, 1)
        self.assertEqual(seen, [b"frame-a", b"frame-b"])
        detector.localize(detections[0])
        self.assertIs(perception.seen_depth, observation.depth_m)

    def test_plain_detect_does_not_sweep_gripper(self):
        perception = FakeDetectorPerception()
        observation = FusedObservation(
            jpegs=[b"frame-a"], depth_m=np.ones((2, 2), dtype=np.float32), frames=1)
        capture = FakeFusedCapture(observation)
        detector = HttpDetector(perception, "http://x/detect", 0.25, 1.0, 4,
                                fused_capture=capture)
        detector._detect_jpeg = lambda jpeg, target: []
        detector.detect("red carrot toy")
        self.assertEqual(capture.calls, 0)


class TestGripperConfig(unittest.TestCase):
    def test_defaults_and_parse(self):
        cfg = Config.from_cfg({})
        self.assertTrue(cfg.gripper.enabled)
        self.assertAlmostEqual(cfg.gripper.open_m, 0.102)
        self.assertAlmostEqual(cfg.gripper.close_m, 0.005)
        self.assertEqual(cfg.gripper.frames, 8)
        custom = Config.from_cfg({"gripper": {"enabled": False, "open_m": 0.09,
                                               "close_m": 0.01, "frames": 4,
                                               "sweep_s": 2.0}})
        self.assertFalse(custom.gripper.enabled)
        self.assertAlmostEqual(custom.gripper.open_m, 0.09)
        self.assertAlmostEqual(custom.gripper.close_m, 0.01)
        self.assertEqual(custom.gripper.frames, 4)
        bad = Config.from_cfg({"gripper": {"open_m": 0.02, "close_m": 0.05}})
        self.assertAlmostEqual(bad.gripper.open_m, 0.102)
        self.assertAlmostEqual(bad.gripper.close_m, 0.005)


if __name__ == "__main__":
    unittest.main()
