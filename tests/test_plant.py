import numpy as np
import pytest

from ascent.engine.forces import gravity_accel
from ascent.engine.plant import Plant
from ascent.engine.quaternion import q_from_axis_angle
from ascent.engine.rigidbody import pack
from ascent.engine.rocket import Environment, RocketParams, ThrustCurve

ZERO3 = np.zeros(3)
Q_UP = q_from_axis_angle([0, 1, 0], -np.pi / 2)         # body x-axis -> inertial up
Q_DOWN = q_from_axis_angle([0, 1, 0], np.pi / 2)        # body x-axis -> inertial down


def test_propellant_mass_matches_impulse():
    p = RocketParams()
    assert p.propellant_mass == pytest.approx(1200.0 * 6.0 / (220.0 * 9.80665))


def test_thrust_stops_after_burnout_or_when_propellant_is_gone():
    p = RocketParams()
    plant = Plant(p)
    assert plant.thrust(1.0, p.initial_mass) == pytest.approx(1200.0)
    assert plant.thrust(7.0, p.initial_mass) == 0.0
    assert plant.thrust(1.0, p.dry_mass) == 0.0


def test_straight_thrust_accelerates_upward_without_rotating():
    p = RocketParams()
    plant = Plant(p, Environment(aero_enabled=False))
    x = pack(ZERO3, ZERO3, Q_UP, ZERO3, p.initial_mass)
    dx = plant.derivatives(0.0, x, np.zeros(2))
    assert np.allclose(dx[10:13], 0.0, atol=1e-12)
    assert dx[5] == pytest.approx(1200.0 / p.initial_mass - 9.80665, rel=1e-6)


def test_gimbal_angles_create_moments_of_the_expected_sign():
    p = RocketParams()
    plant = Plant(p, Environment(aero_enabled=False))
    x = pack(ZERO3, ZERO3, Q_UP, ZERO3, p.initial_mass)
    pitch = plant.derivatives(0.0, x, np.array([0.05, 0.0]))
    yaw = plant.derivatives(0.0, x, np.array([0.0, 0.05]))
    assert pitch[11] < 0.0          # positive gimbal pitch -> negative pitch acceleration
    assert yaw[12] < 0.0            # positive gimbal yaw   -> negative yaw acceleration


def test_terminal_velocity_balances_drag_and_weight():
    p = RocketParams(thrust_curve=ThrustCurve.constant(0.0, 1.0))   # no motor
    env = Environment(use_isa=False)
    plant = Plant(p, env)
    m = p.initial_mass
    Vt = np.sqrt(2.0 * m * gravity_accel(0.0) / (env.rho_const * p.ref_area * p.cd))
    x = pack(ZERO3, [0.0, 0.0, -Vt], Q_DOWN, ZERO3, m)               # falling nose-first
    dx = plant.derivatives(10.0, x, np.zeros(2))
    assert abs(dx[5]) < 1e-6


def test_aerodynamic_moment_weathercocks_toward_the_airflow():
    p = RocketParams()
    plant = Plant(p, Environment(use_isa=False))
    # Coasting upward at 200 m/s while also drifting 20 m/s toward +x.
    x = pack(ZERO3, [20.0, 0.0, 200.0], Q_UP, ZERO3, p.dry_mass)
    dx = plant.derivatives(100.0, x, np.zeros(2))        # t = 100 s: motor is out
    assert dx[3] < 0.0              # sideways force opposes the sideways velocity
    assert dx[11] > 0.0             # nose is pushed toward +x, into line with the velocity
