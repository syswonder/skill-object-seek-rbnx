"""Pure state-machine tests: no ROS, no atlas, no network."""
from __future__ import annotations

import math
import unittest

from object_seek_skill.config import SeekConfig
from object_seek_skill.seek import (
    BLOCKED, Detection, ERROR, KalmanFilter2D, LOST, NOT_FOUND, POSE_WAIT_S,
    Pose2D, READY, TIMEOUT, TargetState, run_seek,
)


class StepClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, dt):
        self.now += max(0.001, float(dt))

    def advance(self, dt):
        self.now += float(dt)


class FakeMotion:
    def __init__(self, clock, x=0.0, y=0.0, yaw=0.0):
        self.clock = clock
        self.x, self.y, self.yaw = x, y, yaw
        self.commands = []
        self.sit_calls = 0
        self.fail = False

    def rotate(self, degrees, timeout_s):
        self.commands.append(("rotate", degrees))
        if self.fail:
            return False
        self.yaw += math.radians(degrees)
        self.clock.sleep(0.05)
        return True

    def drive(self, linear_mps, angular_rps):
        self.commands.append(("drive", linear_mps, angular_rps))
        if self.fail:
            return False
        dt = 0.05
        self.x += linear_mps * dt * math.cos(self.yaw)
        self.y += linear_mps * dt * math.sin(self.yaw)
        self.yaw += angular_rps * dt
        self.clock.sleep(dt)
        return True

    def stop(self):
        self.commands.append(("stop",))

    def sit(self):
        self.sit_calls += 1
        return not self.fail

    def pose(self):
        return Pose2D(self.x, self.y, self.yaw)


class FakePerception:
    """A target at a fixed odom point; visibility can be switched off."""

    def __init__(self, motion, target, *, visible=True):
        self.motion = motion
        self.target = target
        self.visible = visible
        self.calls = 0

    def detect(self, target):
        self.calls += 1
        if not self.visible:
            return []
        return [Detection(label=target, score=0.9, bbox=(10, 10, 20, 20))]

    def localize(self, detection):
        current = self.motion.pose()
        dx = self.target[0] - current.x
        dy = self.target[1] - current.y
        distance = math.hypot(dx, dy)
        bearing = (math.degrees(math.atan2(dy, dx) - current.yaw) + 180.0) % 360.0 - 180.0
        map_pose = Pose2D(self.target[0], self.target[1],
                          math.atan2(dy, dx))
        return TargetState(detection, bearing, distance, map_pose)


class SlowPoseMotion(FakeMotion):
    """pose() 前几次返回 None，模拟刚激活时 /odom 还没到的空档。"""

    def __init__(self, clock, x=0.0, y=0.0, yaw=0.0, none_calls=2):
        super().__init__(clock, x, y, yaw)
        self.none_calls = int(none_calls)
        self.pose_calls = 0

    def pose(self):
        self.pose_calls += 1
        if self.pose_calls <= self.none_calls:
            return None
        return super().pose()


class FixedTargetPerception(FakePerception):
    """localize 不碰 robot pose：map_pose 留空，逼 find 自己去等 odom。"""

    def localize(self, detection):
        return TargetState(detection, 0.0, 3.0, None)


class FakeNavigator:
    """Records goals; returns the queued states and teleports on success."""

    def __init__(self, states=(), clock=None, motion=None):
        self.states = list(states)
        self.clock = clock
        self.motion = motion
        self.goals = []
        self.cancels = []
        self._arrived = False

    def navigate(self, goal, frame="odom"):
        self.goals.append((goal, frame))
        return "run-1"

    def status(self, run_id):
        if self.clock is not None:
            self.clock.advance(0.05)
        state = self.states.pop(0) if self.states else "RUNNING"
        if state == "SUCCEEDED" and self.motion is not None and not self._arrived:
            goal = self.goals[-1][0]
            self.motion.x, self.motion.y, self.motion.yaw = goal.x, goal.y, goal.yaw
            self._arrived = True
        return state, ""

    def cancel(self, run_id):
        self.cancels.append(run_id)
        return True


def _config(**overrides):
    values = dict(stand_off_m=0.85, stand_off_tol_m=0.15,
                  scan_step_deg=45.0, scan_settle_s=0.01,
                  align_tolerance_deg=8.0, heading_tol_deg=10.0,
                  approach_speed_mps=0.20, backoff_speed_mps=0.10,
                  max_yaw_rate_rps=1.0, yaw_gain=1.5,
                  track_rate_hz=20.0, detect_rate_hz=20.0,
                  lost_grace_s=0.05, arrival_frames=2,
                  kf_process_noise=0.20, kf_measurement_noise=0.20,
                  kf_gate_m=1.20, motion_timeout_s=10.0)
    values.update(overrides)
    return SeekConfig(**values)


class TestSeek(unittest.TestCase):
    def test_forward_track_reaches_standoff_and_sits(self):
        clock = StepClock()
        motion = FakeMotion(clock, 0.0, 0.0, 0.0)
        perception = FakePerception(motion, (3.0, 0.0))
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, READY)
        self.assertAlmostEqual(result.target.range_m, 0.85, delta=0.16)
        self.assertLess(abs(result.target.bearing_deg), 10.0)
        self.assertEqual(motion.sit_calls, 1)
        self.assertTrue(any(cmd[0] == "drive" for cmd in motion.commands))
        self.assertFalse(any(cmd[0] == "rotate" for cmd in motion.commands))

    def test_aligns_to_target(self):
        clock = StepClock()
        motion = FakeMotion(clock, 0.0, 0.0, 0.0)
        perception = FakePerception(motion, (0.0, 3.0))
        result = run_seek("yellow potato toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, READY)
        self.assertLess(abs(result.target.bearing_deg), 10.0)
        self.assertEqual(motion.sit_calls, 1)
        self.assertTrue(any(cmd[0] in ("rotate", "drive") for cmd in motion.commands))

    def test_not_found_stops_after_one_circle(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (5.0, 0.0), visible=False)
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, NOT_FOUND)
        rotations = [cmd for cmd in motion.commands if cmd[0] == "rotate"]
        self.assertGreaterEqual(len(rotations), 7)
        self.assertFalse(any(cmd[0] == "drive" for cmd in motion.commands))
        self.assertEqual(motion.sit_calls, 0)

    def test_detector_down_aborts_before_rotating(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (5.0, 0.0), visible=False)

        def detect(target):
            perception.calls += 1
            perception.last_error = "URLError: [Errno 111] Connection refused"
            return []

        perception.detect = detect
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, ERROR)
        self.assertIn("检测服务不可用", result.message)
        self.assertEqual(perception.calls, 1)
        self.assertEqual([cmd for cmd in motion.commands
                          if cmd[0] in ("rotate", "drive")], [])

    def test_detector_down_during_track_returns_error(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (3.0, 0.0))
        calls = {"n": 0}
        original = perception.detect

        def detect(target):
            calls["n"] += 1
            if calls["n"] <= 1:
                return original(target)
            perception.last_error = "URLError: Connection refused"
            return []

        perception.detect = detect
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, ERROR)
        self.assertIn("检测服务不可用", result.message)

    def test_lost_target_does_not_return_ready(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (3.0, 0.0))
        calls = {"n": 0}
        original = perception.detect

        def detect(target):
            calls["n"] += 1
            return original(target) if calls["n"] <= 2 else []

        perception.detect = detect
        result = run_seek("red carrot toy", perception, motion,
                          _config(lost_grace_s=0.05), timeout_s=30.0,
                          clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, LOST)
        self.assertNotEqual(result.status, READY)
        self.assertEqual(motion.sit_calls, 0)

    def test_track_pivots_when_target_moves_off_axis(self):
        clock = StepClock()
        motion = FakeMotion(clock, 0.0, 0.0, 0.0)
        perception = FakePerception(motion, (3.0, 0.0))
        calls = {"n": 0}
        original = perception.detect

        def detect(target):
            calls["n"] += 1
            if calls["n"] == 3:
                perception.target = (3.0, 0.9)
            return original(target)

        perception.detect = detect
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, READY)
        self.assertEqual(motion.sit_calls, 1)
        pivots = [cmd for cmd in motion.commands
                  if cmd[0] == "drive" and cmd[1] == 0.0 and abs(cmd[2]) >= 0.55]
        self.assertTrue(pivots, "expected at least one in-place pivot")

    def test_timeout(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (100.0, 0.0))
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=0.1, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, TIMEOUT)

    def test_navigation_cruise_goal_and_final_creep(self):
        clock = StepClock()
        motion = FakeMotion(clock, 0.0, 0.0, 0.0)
        perception = FakePerception(motion, (3.0, 0.0))
        nav = FakeNavigator(["RUNNING", "SUCCEEDED"], clock, motion)
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep,
                          navigator=nav)
        self.assertEqual(result.status, READY)
        self.assertEqual(motion.sit_calls, 1)
        self.assertEqual(len(nav.goals), 1)
        goal, frame = nav.goals[0]
        self.assertEqual(frame, "odom")
        # cruise base = final 0.25 + margin 0.35 + front 0.305
        self.assertAlmostEqual(goal.x, 3.0 - 0.905, delta=0.03)
        self.assertAlmostEqual(goal.y, 0.0, delta=0.03)
        self.assertAlmostEqual(goal.yaw, 0.0, delta=0.01)
        # After Nav2, the odom creep closes the remaining 0.35 m.
        self.assertAlmostEqual(motion.x, 3.0 - 0.555, delta=0.05)
        self.assertTrue(any(cmd[0] == "drive" for cmd in motion.commands))

    def test_navigation_skips_when_already_close(self):
        clock = StepClock()
        motion = FakeMotion(clock, 0.0, 0.0, 0.0)
        perception = FakePerception(motion, (0.45, 0.0))
        nav = FakeNavigator([], clock)
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep,
                          navigator=nav)
        self.assertEqual(result.status, READY)
        self.assertEqual(motion.sit_calls, 1)
        self.assertEqual(nav.goals, [])

    def test_navigation_failure_returns_error(self):
        clock = StepClock()
        motion = FakeMotion(clock, 0.0, 0.0, 0.0)
        perception = FakePerception(motion, (3.0, 0.0))
        nav = FakeNavigator(["FAILED"], clock, motion)
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep,
                          navigator=nav)
        self.assertEqual(result.status, ERROR)
        self.assertEqual(motion.sit_calls, 0)

    def test_waits_for_odom_before_localizing(self):
        clock = StepClock()
        motion = SlowPoseMotion(clock, none_calls=2)
        perception = FixedTargetPerception(motion, (3.0, 0.0))
        nav = FakeNavigator(["RUNNING", "SUCCEEDED"], clock, motion)
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep,
                          navigator=nav)
        self.assertEqual(result.status, READY)
        self.assertEqual(len(nav.goals), 1)
        self.assertGreaterEqual(motion.pose_calls, 3)

    def test_missing_odom_still_errors_after_wait(self):
        clock = StepClock()
        motion = SlowPoseMotion(clock, none_calls=10 ** 6)
        perception = FixedTargetPerception(motion, (3.0, 0.0))
        nav = FakeNavigator([], clock)
        start = clock()
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep,
                          navigator=nav)
        self.assertEqual(result.status, ERROR)
        self.assertIn("map/odom 位姿", result.message)
        self.assertGreaterEqual(clock() - start, POSE_WAIT_S)
        self.assertEqual(nav.goals, [])

    def test_navigation_timeout_cancels(self):
        clock = StepClock()
        motion = FakeMotion(clock, 0.0, 0.0, 0.0)
        perception = FakePerception(motion, (3.0, 0.0))
        nav = FakeNavigator(["RUNNING"] * 100, clock, motion)
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=0.1, clock=clock, sleeper=clock.sleep,
                          navigator=nav)
        self.assertEqual(result.status, TIMEOUT)
        self.assertEqual(nav.cancels, ["run-1"])
        self.assertEqual(motion.sit_calls, 0)

    def test_before_look_failure(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (3.0, 0.0))
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=10.0, clock=clock, sleeper=clock.sleep,
                          before_look=lambda: False)
        self.assertEqual(result.status, ERROR)
        self.assertIn("arm_pose", result.message)

    def test_before_look_called_once(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (3.0, 0.0))
        calls = []

        def before_look():
            calls.append(1)
            return True

        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=30.0, clock=clock, sleeper=clock.sleep,
                          before_look=before_look)
        self.assertEqual(result.status, READY)
        self.assertEqual(len(calls), 1)

    def test_blocked_scan(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        motion.fail = True
        # No detections, so the scan reaches its rotate instead of stopping at
        # the first sighting.
        perception = FakePerception(motion, (3.0, 0.0), visible=False)
        result = run_seek("red carrot toy", perception, motion, _config(),
                          timeout_s=10.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, BLOCKED)

    def test_empty_target(self):
        clock = StepClock()
        motion = FakeMotion(clock)
        perception = FakePerception(motion, (3.0, 0.0))
        result = run_seek("", perception, motion, _config(),
                          timeout_s=10.0, clock=clock, sleeper=clock.sleep)
        self.assertEqual(result.status, ERROR)


class TestKalman(unittest.TestCase):
    def test_first_update_initializes(self):
        kf = KalmanFilter2D(gate_m=1.0)
        self.assertTrue(kf.update(1.0, 2.0))
        self.assertEqual(kf.position(), (1.0, 2.0))

    def test_predict_moves_with_velocity(self):
        kf = KalmanFilter2D()
        kf.reset(0.0, 0.0)
        kf.predict(1.0)
        self.assertAlmostEqual(kf.position()[0], 0.0)
        self.assertAlmostEqual(kf.position()[1], 0.0)

    def test_outlier_rejected(self):
        kf = KalmanFilter2D(gate_m=1.0)
        kf.reset(0.0, 0.0)
        kf.predict(0.1)
        self.assertFalse(kf.update(10.0, 10.0))
        self.assertAlmostEqual(kf.position()[0], 0.0)
        self.assertAlmostEqual(kf.position()[1], 0.0)

    def test_update_converges(self):
        kf = KalmanFilter2D(gate_m=2.0)
        kf.reset(0.0, 0.0)
        for _ in range(5):
            kf.predict(0.1)
            kf.update(1.0, 1.0)
        x, y = kf.position()
        self.assertAlmostEqual(x, 1.0, delta=0.1)
        self.assertAlmostEqual(y, 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
