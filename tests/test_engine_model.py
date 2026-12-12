import numpy as np
import pytest

from ascent.engine.atmosphere import G0
from ascent.engine.plant import Plant
from ascent.engine.quaternion import q_from_axis_angle
from ascent.engine.rigidbody import pack
from ascent.engine.rocket import Environment, RocketParams, ThrustCurve


def make(**kw):
    return RocketParams(thrust_curve=ThrustCurve.constant(1000.0, 10.0), isp=200.0, **kw)


def test_default_engine_ignores_ambient_pressure():
    plant = Plant(make())
    assert plant.thrust(1.0, 30.0, 0.0) == plant.thrust(1.0, 30.0, 101325.0) == 1000.0


def test_vacuum_gain_raises_thrust_and_isp():
    plant = Plant(make(thrust_vac_gain=0.10, isp_vac_gain=0.12))
    assert plant.thrust(1.0, 30.0, 101325.0) == pytest.approx(1000.0)
    assert plant.thrust(1.0, 30.0, 0.0) == pytest.approx(1100.0)
    assert plant.thrust(1.0, 30.0, 50662.5) == pytest.approx(1050.0)
    assert plant.specific_impulse(0.0) == pytest.approx(224.0)


def test_mass_flow_is_thrust_over_effective_isp():
    p = make()
    plant = Plant(p, Environment(use_isa=False))
    q = q_from_axis_angle([0, 1, 0], -np.pi / 2)
    x = pack([0, 0, 0], [0, 0, 0], q, [0, 0, 0], p.initial_mass)
    dx = plant.derivatives(1.0, x, np.zeros(2))
    assert dx[13] == pytest.approx(-1000.0 / (200.0 * G0))


def test_acceleration_limiter_throttles_the_engine():
    p = make(max_accel_g=4.0)                  # dry mass is 20 kg
    plant = Plant(p)
    heavy, light = 1000.0, 25.0                # both above the dry mass, so propellant remains
    assert plant.thrust(1.0, heavy) == pytest.approx(1000.0)               # 4 g limit not reached
    assert plant.thrust(1.0, light) == pytest.approx(4.0 * G0 * light)     # 980.7 N < 1000 N: limited
    assert plant.thrust(1.0, 20.0) == 0.0                                  # no propellant left


def test_explicit_propellant_mass_overrides_the_impulse_estimate():
    p = make(prop_mass=123.0)
    assert p.propellant_mass == 123.0
    assert p.initial_mass == pytest.approx(p.dry_mass + 123.0)
    assert make().propellant_mass == pytest.approx(10000.0 / (200.0 * G0))
