import numpy as np
import pytest

from ascent.engine.quaternion import q_to_R
from ascent.engine.rocket import RocketParams
from ascent.engine.simulation import make_default_simulation

from ascent.engine.rocket import ThrustCurve
from ascent.engine.rocket_io import default_definition, params_from_definition


def mass_model_params():
    return params_from_definition(default_definition(),
                                  ThrustCurve.constant(1200.0, 6.0), 220.0)


def test_stability_margin_grows_while_propellant_burns():
    sim = make_default_simulation(elevation_deg=90.0, noise=False, h=0.005,
                                  params=mass_model_params())
    margin0 = sim.snapshot()["static_margin"]
    sim.run(t_end=6.5)
    assert sim.snapshot()["static_margin"] > margin0
    assert sim.x[13] == pytest.approx(20.0, abs=0.01)


def test_controller_recovers_from_a_tilted_launch_with_a_mass_model():
    sim = make_default_simulation(elevation_deg=85.0, noise=False, h=0.005,
                                  params=mass_model_params())
    hist = sim.run(t_end=6.0)
    el = elevation_history(hist["x"])
    i5 = int(np.argmin(np.abs(hist["t"] - 5.0)))
    assert abs(el[i5] - 90.0) < 2.0

def elevation_history(x_hist):
    return np.array([np.degrees(np.arcsin(np.clip(q_to_R(q)[2, 0], -1.0, 1.0)))
                     for q in x_hist[:, 6:10]])


@pytest.fixture(scope="module")
def vertical_flight():
    sim = make_default_simulation(elevation_deg=90.0, noise=False, h=0.005)
    return sim, sim.run()


def test_flight_lifts_off_peaks_and_lands(vertical_flight):
    sim, hist = vertical_flight
    assert sim.landed
    assert 500.0 < hist["x"][:, 2].max() < 10000.0
    assert hist["t"][-1] < 300.0


def test_quaternion_stays_unit_length(vertical_flight):
    _, hist = vertical_flight
    assert np.allclose(np.linalg.norm(hist["x"][:, 6:10], axis=1), 1.0, atol=1e-9)


def test_propellant_is_fully_consumed(vertical_flight):
    _, hist = vertical_flight
    assert hist["x"][-1, 13] == pytest.approx(RocketParams().dry_mass, abs=0.01)


def test_vertical_launch_stays_vertical_until_apogee(vertical_flight):
    _, hist = vertical_flight
    x = hist["x"]
    i_apogee = int(np.argmax(x[:, 2]))
    assert np.hypot(x[:i_apogee + 1, 0], x[:i_apogee + 1, 1]).max() < 1e-3


def test_controller_recovers_from_a_tilted_launch():
    sim = make_default_simulation(elevation_deg=85.0, noise=False, h=0.005)
    hist = sim.run(t_end=6.0)
    el = elevation_history(hist["x"])
    i5 = int(np.argmin(np.abs(hist["t"] - 5.0)))
    assert el[0] == pytest.approx(85.0, abs=1e-6)
    assert abs(el[i5] - 90.0) < 1.5

def test_hard_landing_is_a_crash_and_soft_threshold_is_not():
    sim = make_default_simulation(elevation_deg=90.0, noise=False, h=0.005)
    sim.run()
    assert sim.crashed and sim.impact_speed > 50.0

    lenient = make_default_simulation(elevation_deg=90.0, noise=False, h=0.005)
    lenient.crash_speed = 1e9
    lenient.run()
    assert lenient.landed and not lenient.crashed
    assert lenient.impact_speed == pytest.approx(sim.impact_speed, rel=1e-6)

def test_the_rocket_starts_on_its_tail_at_the_launch_point():
    sim = make_default_simulation(elevation_deg=90.0, noise=False, h=0.005)
    assert np.allclose(sim.x[0:3], [0.0, 0.0, 1.1])        # nozzle at the origin, CG 1.1 m up


def test_hold_down_keeps_the_rocket_on_the_pad_until_release():
    params = RocketParams(hold_until=3.0)
    sim = make_default_simulation(noise=False, h=0.01, params=params)
    sim.run(t_end=2.0)
    assert sim.on_pad and np.allclose(sim.x[3:6], 0.0)
    assert sim.snapshot()["mission_time"] == pytest.approx(-1.0, abs=0.02)
    sim.run(t_end=4.0)
    assert not sim.on_pad
    assert sim.release_time == pytest.approx(3.0, abs=0.02)
    assert sim.snapshot()["mission_time"] > 0.0
