"""Gemini depth math: pure numpy, no ROS."""
from __future__ import annotations

import math
import unittest

import numpy as np

from object_seek_skill.clients.perception import (
    bearing_range, camera_to_base, depth_to_metres, ground_range,
    map_pose_from_base, select_depth_point,
)


class TestDepthConversion(unittest.TestCase):
    def test_uint16_millimetres(self):
        raw = np.array([[1000, 2000]], dtype=np.uint16)
        out = depth_to_metres(raw, "16UC1")
        np.testing.assert_allclose(out, [[1.0, 2.0]], rtol=0, atol=1e-6)

    def test_float_metres(self):
        raw = np.array([[1.5, 2.5]], dtype=np.float32)
        out = depth_to_metres(raw, "32FC1")
        np.testing.assert_allclose(out, raw)

    def test_explicit_scale_wins(self):
        raw = np.array([[1000]], dtype=np.uint16)
        out = depth_to_metres(raw, "16UC1", scale_m=0.0005)
        np.testing.assert_allclose(out, [[0.5]], atol=1e-6)


class TestSelectDepth(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[100.0, 0, 50.0], [0, 100.0, 50.0], [0, 0, 1]])
        self.depth = np.full((100, 100), 2.0, dtype=np.float32)
        self.depth[40:61, 40:61] = 1.0  # near square in the middle

    def test_picks_nearest_surface(self):
        point = select_depth_point(self.depth, (30, 30, 70, 70), self.K,
                                   percentile=20.0, min_pixels=10)
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point["z"], 1.0, delta=0.02)
        self.assertAlmostEqual(point["u"], 50.0, delta=1.0)
        self.assertAlmostEqual(point["v"], 50.0, delta=1.0)
        self.assertAlmostEqual(point["X"], 0.0, delta=0.02)
        self.assertAlmostEqual(point["Y"], 0.0, delta=0.02)
        self.assertGreater(point["pixels"], 10)

    def test_too_few_pixels(self):
        point = select_depth_point(self.depth, (0, 0, 5, 5), self.K,
                                   percentile=20.0, min_pixels=100)
        self.assertIsNone(point)

    def test_invalid_depth(self):
        empty = np.zeros((100, 100), dtype=np.float32)
        self.assertIsNone(select_depth_point(empty, (30, 30, 70, 70), self.K,
                                             min_pixels=1))

    def test_bad_bbox(self):
        self.assertIsNone(select_depth_point(self.depth, (70, 70, 30, 30),
                                             self.K, min_pixels=1))
        self.assertIsNone(select_depth_point(self.depth, None, self.K))


class TestCameraGeometry(unittest.TestCase):
    def test_default_optical_to_base(self):
        # Optical z forward -> base x; optical x right -> base -y.
        point_base = camera_to_base([0.0, 0.0, 2.0])
        np.testing.assert_allclose(point_base, [2.0, 0.0, 0.0], atol=1e-9)
        bearing, distance = bearing_range(point_base)
        self.assertAlmostEqual(bearing, 0.0)
        self.assertAlmostEqual(distance, 2.0)

        point_base = camera_to_base([0.5, 0.0, 2.0])
        np.testing.assert_allclose(point_base, [2.0, -0.5, 0.0], atol=1e-9)
        bearing, distance = bearing_range(point_base)
        self.assertAlmostEqual(bearing, math.degrees(math.atan2(-0.5, 2.0)))
        self.assertAlmostEqual(distance, math.hypot(2.0, 0.5))

    def test_identity_mount(self):
        point = camera_to_base([1.0, 2.0, 3.0], np.eye(4))
        np.testing.assert_allclose(point, [1.0, 2.0, 3.0], atol=1e-9)

    def test_map_pose(self):
        pose = map_pose_from_base([3.0, 0.0, 0.0], (1.0, 2.0, 0.0))
        self.assertAlmostEqual(pose.x, 4.0)
        self.assertAlmostEqual(pose.y, 2.0)
        self.assertAlmostEqual(pose.yaw, 0.0)

        pose = map_pose_from_base([3.0, 0.0, 0.0], (1.0, 2.0, math.pi / 2))
        self.assertAlmostEqual(pose.x, 1.0)
        self.assertAlmostEqual(pose.y, 5.0)
        self.assertAlmostEqual(pose.yaw, math.pi / 2)

    def test_map_pose_without_robot(self):
        self.assertIsNone(map_pose_from_base([3.0, 0.0, 0.0], None))

    def test_ground_range_with_camera_height(self):
        # Standing camera 0.78 m, carrot point 0.10 m: 1.77 m slant -> 1.63 m.
        self.assertAlmostEqual(ground_range(1.77, 0.78, 0.10), 1.634, delta=0.01)

    def test_ground_range_disabled(self):
        self.assertAlmostEqual(ground_range(1.90, 0.0, 0.10), 1.90)

    def test_ground_range_shorter_than_height_keeps_distance(self):
        self.assertAlmostEqual(ground_range(0.5, 0.78, 0.10), 0.5)


if __name__ == "__main__":
    unittest.main()
