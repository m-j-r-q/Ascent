import numpy as np
import pytest

from ascent.engine.atmosphere import G0
from ascent.engine.blocks.actuators import GimbalActuator
from ascent.engine.blocks.controller import PitchProgram
from ascent.engine.falcon9 import falcon9_definition
from ascent.engine.plant import Plant
from ascent.engine.quaternion import q_to_R
from ascent.engine.rocket_io import motor_from_definition, params_from_definition
from ascent.engine.simulation import make_default_simulation
from ascent.engine import earth

def falcon():
    defn = falcon9_definition()
    curve, isp = motor_from_definition(defn)
    return defn, params_from_definition(defn, curve, isp)


def test_masses_match_the_published_liftoff_mass():
    _, p = falcon()
    assert p.initial_mass == pytest.approx(549054.0, abs=1.0)
    assert p.dry_mass == pytest.approx(138054.0, abs=1.0)
    assert p.propellant_mass == pytest.approx(411000.0)


def test_thrust_and_specific_impulse_match_the_published_values():
    _, p = falcon()
    plant = Plant(p)
    assert plant.thrust(0.0, p.initial_mass, 101325.0) == pytest.approx(7.607e6, rel=1e-6)
    assert plant.thrust(0.0, p.initial_mass, 0.0) == pytest.approx(8.227e6, rel=1e-3)
    assert plant.specific_impulse(101325.0) == pytest.approx(282.0)
    assert plant.specific_impulse(0.0) == pytest.approx(311.0, rel=1e-3)
    assert 1.3 < 7.607e6 / (p.initial_mass * G0) < 1.5            # liftoff thrust-to-weight


def test_throttle_bucket_and_acceleration_limit():
    _, p = falcon()
    plant = Plant(p)
    assert plant.thrust(70.0, p.initial_mass, 101325.0) == pytest.approx(0.7 * 7.607e6)
    late = plant.thrust(100.0, 1.001 * p.dry_mass, 0.0)
    assert late == pytest.approx(4.0 * G0 * 1.001 * p.dry_mass)


def test_cg_moves_forward_and_the_vehicle_is_unstable_at_liftoff_then_stable():
    _, p = falcon()
    x0 = p.mass_properties(p.initial_mass)[0]
    x1 = p.mass_properties(p.dry_mass)[0]
    assert x0 == pytest.approx(40.0, abs=0.7) and x1 == pytest.approx(21.9, abs=0.7)
    cp = p.aero_at(0.0)[2]
    assert (cp - x0) / p.diameter < -2.0          # CP ahead of the CG: needs thrust vectoring
    assert (cp - x1) / p.diameter > 1.0


def test_transonic_drag_rise():
    _, p = falcon()
    assert p.aero_at(1.1)[0] > 1.8 * p.aero_at(0.3)[0]

def test_thrust_and_specific_impulse_match_the_published_values():
    _, p = falcon()
    plant = Plant(p)
    # After the ignition ramp, before the max-Q throttle bucket (t = 10 s).
    assert plant.thrust(10.0, p.initial_mass, 101325.0) == pytest.approx(7.607e6, rel=1e-6)
    assert plant.thrust(10.0, p.initial_mass, 0.0) == pytest.approx(8.227e6, rel=1e-3)
    assert plant.thrust(0.0, p.initial_mass, 101325.0) == 0.0          # not yet ignited
    assert plant.specific_impulse(101325.0) == pytest.approx(282.0)
    assert plant.specific_impulse(0.0) == pytest.approx(311.0, rel=1e-3)
    assert 1.3 < 7.607e6 / (p.initial_mass * G0) < 1.5

def test_falcon_flies_a_stable_ascent_to_main_engine_cutoff():
    defn, params = falcon()
    c = defn["control"]
    assert params.hold_until == pytest.approx(2.5)
    program = PitchProgram([0.0, c["po_start"], c["po_end"]], [90.0, 90.0, c["po_final"]], 0.0)
    sim = make_default_simulation(
        elevation_deg=90.0, noise=False, h=0.01, params=params, program=program,
        controller_gains=(c["kp"], c["ki"], c["kd"]),
        actuator=GimbalActuator(c["g_limit"], c["g_rate"], c["g_tau_ms"] / 1000.0,
                                c["g_delay_ms"] / 1000.0))
    hist = sim.run(t_end=190.0)
    t, x = hist["t"], hist["x"]

    out_of_fuel = np.flatnonzero(x[:, 13] <= params.dry_mass + 1.0)
    assert len(out_of_fuel) > 0
    i = int(out_of_fuel[0])                                         # main engine cutoff
    assert 150.0 < t[i] < 180.0                                     # near the published 162 s
    assert sim.release_time == pytest.approx(2.5, abs=0.02)

    assert 40e3 < earth.altitude(x[i, 0:3]) < 150e3
    assert 1800.0 < np.linalg.norm(x[i, 3:6]) < 3600.0
    assert earth.ground_range(x[i, 0:3]) > 20e3                     # it really goes downrange

    g = np.array([earth.gravity_vector(r) for r in x[:, 0:3]])
    dv = np.diff(x[:, 3:6], axis=0) / np.diff(t)[:, None]
    proper = np.linalg.norm(dv - g[:-1], axis=1) / G0
    during = (t[1:] > 20.0) & (t[1:] < t[i] - 1.0)
    assert proper[during].max() < 4.5                               # held near 4 g

    i150 = int(np.argmin(np.abs(t - 150.0)))
    up = earth.up(x[i150, 0:3])
    elevation = np.degrees(np.arcsin(np.dot(q_to_R(x[i150, 6:10])[:, 0], up)))
    assert abs(elevation - c["po_final"]) < 15.0       