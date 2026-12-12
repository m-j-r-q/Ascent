import numpy as np
import pytest
from ascent.engine import earth
from ascent.engine.blocks.actuators import GimbalActuator
from ascent.engine.blocks.controller import PIDAttitudeController, PitchProgram
from ascent.engine.blocks.estimator import Estimate, PassThroughEstimator
from ascent.engine.blocks.sensors import SensorSuite
from ascent.engine.rocket import RocketParams
from ascent.engine.simulation import initial_state


def test_actuator_respects_the_angle_limit():
    act = GimbalActuator(limit_deg=8.0)
    for _ in range(2000):
        u = act.step(np.array([1.0, -1.0]), 0.002)
    assert np.allclose(u, [np.radians(8.0), -np.radians(8.0)], atol=1e-6)


def test_actuator_respects_the_rate_limit():
    act = GimbalActuator(rate_limit_deg_s=60.0)
    u = act.step(np.array([0.1, 0.0]), 0.002)
    assert u[0] <= np.radians(60.0) * 0.002 + 1e-12


def test_actuator_reaches_a_small_command():
    act = GimbalActuator()
    for _ in range(1000):
        u = act.step(np.array([0.05, -0.03]), 0.002)
    assert np.allclose(u, [0.05, -0.03], atol=1e-6)


def test_sensors_with_noise_off_return_the_truth():
    x = initial_state(RocketParams(), 85.0, 0.0)
    meas = SensorSuite(noise_enabled=False).update(0.0, x)
    assert np.allclose(meas.q, x[6:10])
    assert np.allclose(meas.gyro, 0.0)
    assert np.allclose(meas.gps_pos, x[0:3])
    assert meas.baro_alt == pytest.approx(x[2])


def test_sensor_noise_is_repeatable_for_the_same_seed():
    x = initial_state(RocketParams(), 85.0, 0.0)
    a = SensorSuite(seed=3).update(0.0, x)
    b = SensorSuite(seed=3).update(0.0, x)
    assert np.allclose(a.gyro, b.gyro)
    assert np.allclose(a.gps_pos, b.gps_pos)
    assert not np.allclose(a.gps_pos, x[0:3])


def test_sensors_hold_their_value_between_samples():
    x = initial_state(RocketParams(), 85.0, 0.0)
    sens = SensorSuite(seed=1, gps_rate=10.0)             # one GPS sample per 0.1 s
    first = sens.update(0.0, x)
    moved = x.copy()
    moved[0] += 100.0
    held = sens.update(0.05, moved)
    fresh = sens.update(0.10, moved)
    assert np.allclose(held.gps_pos, first.gps_pos)
    assert fresh.gps_pos[0] > first.gps_pos[0] + 50.0


def test_estimator_passes_measurements_through():
    x = initial_state(RocketParams(), 85.0, 0.0)
    meas = SensorSuite(noise_enabled=False).update(0.0, x)
    est = PassThroughEstimator().update(meas)
    assert np.allclose(est.q, meas.q) and np.allclose(est.w, meas.gyro)


def test_controller_tilts_the_gimbal_to_correct_the_pointing_error():
    x = initial_state(RocketParams(), 80.0, 0.0)           # leaning 10 degrees off vertical
    est = Estimate(r=x[0:3], v=x[3:6], q=x[6:10], w=np.zeros(3))
    ctrl = PIDAttitudeController(PitchProgram.hold(90.0))
    cmd = ctrl.update(0.0, est)
    assert cmd[0] > 0.0
    assert abs(cmd[1]) < 1e-12


def test_controller_damps_rotation():
    x = initial_state(RocketParams(), 90.0, 0.0)
    est = Estimate(r=x[0:3], v=x[3:6], q=x[6:10], w=np.array([0.0, 0.5, 0.0]))
    cmd = PIDAttitudeController(PitchProgram.hold(90.0)).update(0.0, est)
    assert cmd[0] > 0.0             # spinning about +y -> gimbal that creates -y moment


def test_actuator_dead_time_delays_the_response():
    act = GimbalActuator(delay=0.02)               # 4 physics steps at h = 5 ms
    cmd = np.array([0.05, 0.0])
    for _ in range(4):
        assert np.allclose(act.step(cmd, 0.005), 0.0)
    assert act.step(cmd, 0.005)[0] > 0.0           # the command arrives on the 5th step


def test_actuator_without_dead_time_responds_immediately():
    act = GimbalActuator(delay=0.0)
    assert act.step(np.array([0.05, 0.0]), 0.005)[0] > 0.0


def test_pitch_program_is_measured_from_the_local_horizon():
    R = earth.R_EARTH
    r = np.array([R * np.sin(0.1), 0.0, R * np.cos(0.1) - R])      # 637 km downrange
    frame = earth.local_frame(r)
    assert np.allclose(PitchProgram.hold(90.0).direction(0.0, frame), earth.up(r))
    horizontal = PitchProgram.hold(0.0, 0.0).direction(0.0, frame)
    assert abs(np.dot(horizontal, earth.up(r))) < 1e-12
    # Without a frame it is the launch frame, as before.
    assert np.allclose(PitchProgram.hold(90.0).direction(0.0), [0.0, 0.0, 1.0])
