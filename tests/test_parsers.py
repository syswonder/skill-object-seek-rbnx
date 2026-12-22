"""Pure detector/config tests; no ROS/atlas/codegen needed."""
from __future__ import annotations

import json
import socket
import unittest

from object_seek_skill.clients.detectors import HttpDetector, parse_detections
from object_seek_skill.config import Config, SeekConfig


class TestDetectorParser(unittest.TestCase):
    def test_flat_and_nested(self):
        reply = {"detections": [
            {"label": "cup", "score": 0.8, "bbox": [1, 2, 3, 4]},
            {"class": "chair", "conf": "0.6", "box": [5, 6, 7, 8]},
            {"label": "bad"},
        ]}
        dets = parse_detections(reply)
        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0].label, "cup")
        self.assertAlmostEqual(dets[0].score, 0.8)
        self.assertEqual(dets[1].label, "chair")

    def test_data_json_and_value_list(self):
        wrapped = {"data": json.dumps({"detections": [
            {"label": "box", "score": 0.5, "bbox": [0, 0, 10, 10]}]})}
        self.assertEqual(parse_detections(wrapped)[0].label, "box")
        value = {"value": [{"label": "door", "score": 0.4,
                            "bbox": [0, 0, 10, 10]}]}
        self.assertEqual(parse_detections(value)[0].label, "door")

    def test_max_detections(self):
        reply = {"detections": [{"label": "x", "score": 0.5,
                                 "bbox": [0, 0, 1, 1]}] * 5}
        self.assertEqual(len(parse_detections(reply, 2)), 2)


class TestConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = Config.from_cfg({})
        self.assertEqual(cfg.detector.http_url, "")
        self.assertEqual(cfg.detector.targets, [])
        self.assertAlmostEqual(cfg.detector.http_timeout_s, 15.0)
        self.assertEqual(cfg.perception.camera_info_contract,
                         "robonix/primitive/camera/intrinsics")
        self.assertAlmostEqual(cfg.motion.stand_off_m, 0.85)
        self.assertAlmostEqual(cfg.motion.stand_off_min, 0.70)
        self.assertAlmostEqual(cfg.motion.stand_off_max, 1.00)
        self.assertAlmostEqual(cfg.motion.scan_step_deg, 45.0)
        self.assertAlmostEqual(cfg.motion.track_rate_hz, 15.0)
        self.assertAlmostEqual(cfg.timeout_s, 120.0)

    def test_http_tracking_and_arm_config(self):
        cfg = Config.from_cfg({
            "detector": {"http_url": "http://x/detect",
                         "http_timeout_s": 20, "conf": 0.3,
                         "max_detections": 3,
                         "targets": ["red carrot toy", "yellow potato toy"]},
            "perception": {"depth_contract": "robonix/primitive/camera/depth",
                           "min_pixels": 20, "depth_scale_m": 0.001},
            "motion": {"stand_off_m": 0.80, "scan_step_deg": 60,
                       "arrival_frames": 5},
            "arm": {"photo_joints_deg": [10, 20, 30, 40, 50, 60],
                    "speed_percent": 50, "timeout_s": 12},
            "timeout_s": 42,
            "out_dir": "/tmp/seek_frames",
        })
        self.assertEqual(cfg.detector.http_url, "http://x/detect")
        self.assertAlmostEqual(cfg.detector.http_timeout_s, 20.0)
        self.assertAlmostEqual(cfg.detector.conf, 0.3)
        self.assertEqual(cfg.detector.max_detections, 3)
        self.assertEqual(cfg.detector.targets,
                         ["red carrot toy", "yellow potato toy"])
        self.assertEqual(cfg.perception.min_pixels, 20)
        self.assertAlmostEqual(cfg.perception.depth_scale_m, 0.001)
        self.assertAlmostEqual(cfg.motion.stand_off_m, 0.80)
        self.assertAlmostEqual(cfg.motion.scan_step_deg, 60.0)
        self.assertEqual(cfg.motion.arrival_frames, 5)
        self.assertEqual(cfg.arm.photo_joints_deg,
                         [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
        self.assertEqual(cfg.arm.speed_percent, 50)
        self.assertAlmostEqual(cfg.arm.timeout_s, 12.0)
        self.assertAlmostEqual(cfg.timeout_s, 42.0)
        self.assertEqual(cfg.out_dir, "/tmp/seek_frames")

    def test_bad_values_fall_back(self):
        cfg = Config.from_cfg({
            "detector": {"conf": "x", "targets": "red carrot toy"},
            "motion": {"stand_off_m": -1, "arrival_frames": 0,
                       "scan_step_deg": "x"},
        })
        self.assertAlmostEqual(cfg.detector.conf, 0.25)
        self.assertEqual(cfg.detector.targets, ["red carrot toy"])
        self.assertGreater(cfg.motion.stand_off_m, 0)
        self.assertGreaterEqual(cfg.motion.arrival_frames, 1)
        self.assertGreater(cfg.motion.scan_step_deg, 0)

    def test_targets_parse(self):
        cfg = Config.from_cfg({"detector": {"targets": [
            "red carrot toy", "", None, "yellow potato toy"]}})
        self.assertEqual(cfg.detector.targets,
                         ["red carrot toy", "yellow potato toy"])
        cfg = Config.from_cfg({"detector": {"targets": "red carrot toy"}})
        self.assertEqual(cfg.detector.targets, ["red carrot toy"])
        cfg = Config.from_cfg({"detector": {"targets": 3}})
        self.assertEqual(cfg.detector.targets, [])

    def test_arm_config_defaults(self):
        cfg = Config.from_cfg({})
        self.assertEqual(cfg.arm.photo_joints_deg, [0.0] * 6)
        self.assertEqual(cfg.arm.speed_percent, 30)
        self.assertAlmostEqual(cfg.arm.timeout_s, 60.0)
        bad = Config.from_cfg({"arm": {"photo_joints_deg": [1, 2, 3]}})
        self.assertEqual(bad.arm.photo_joints_deg, [0.0] * 6)

    def test_seek_config_band(self):
        cfg = SeekConfig(stand_off_m=0.85, stand_off_tol_m=0.15)
        self.assertAlmostEqual(cfg.stand_off_min, 0.70)
        self.assertAlmostEqual(cfg.stand_off_max, 1.00)


class TestDetectorProbe(unittest.TestCase):
    def test_probe_reaches_listening_port(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        try:
            detector = HttpDetector(None, f"http://127.0.0.1:{port}/detect",
                                    0.15, 0.2, 4)
            ok, why = detector.probe()
        finally:
            server.close()
        self.assertTrue(ok, why)

    def test_probe_reports_closed_port(self):
        closed = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
        closed.close()
        detector = HttpDetector(None, f"http://127.0.0.1:{port}/detect",
                                0.15, 0.2, 4)
        ok, why = detector.probe()
        self.assertFalse(ok)
        self.assertIn("连不上", why)


if __name__ == "__main__":
    unittest.main()
