import numpy as np
import pytest

from ascent.engine.aero import AeroTable
from ascent.engine.forces import gravity_accel
from ascent.engine.plant import Plant
from ascent.engine.quaternion import q_from_axis_angle
from ascent.engine.rigidbody import pack
from ascent.engine.rocket import Environment, RocketParams, ThrustCurve

ZERO3 = np.zeros(3)
Q_UP = q_from_axis_angle([0, 1, 0], -np.pi / 2)
Q_DOWN = q_from_axis_angle([0, 1, 0], np.pi / 2)
NO_MOTOR = ThrustCurve.constant(0.0, 1.0)


def test_table_interpolates_and_holds_the_end_values():
    t = AeroTable([0.0, 1.0, 2.0], [0.4, 0.8, 0.5], [10.0, 14.0, 12.0], [1.9, 1.8, 1.85])
    assert np.allclose(t(0.5), (0.6, 12.0, 1.85))
    assert np.allclose(t(-3.0), (0.4, 10.0, 1.9))
    assert np.allclose(t(9.0), (0.5, 12.0, 1.85))


def test_constant_table_and_dict_round_trip():
    t = AeroTable.constant(0.5, 12.0, 1.9)
    assert np.allclose(t(3.3), (0.5, 12.0, 1.9))
    again = AeroTable.from_dict(t.to_dict())
    assert np.allclose(again(1.0), t(1.0))


def test_bad_tables_are_rejected():
    with pytest.raises(ValueError):
        AeroTable([0.0, 0.0], [0.5, 0.5], [12.0, 12.0], [1.9, 1.9])        # not increasing
    with pytest.raises(ValueError):
        AeroTable([0.0, 1.0], [0.5], [12.0, 12.0], [1.9, 1.9])             # length mismatch
    with pytest.raises(ValueError):
        AeroTable([0.0, 1.0], [-0.5, 0.5], [12.0, 12.0], [1.9, 1.9])       # negative Cd


def test_rocket_without_a_table_uses_its_constants():
    p = RocketParams(cd=0.7, cn_alpha=9.0, x_cp=1.6)
    assert p.aero_at(2.0) == (0.7, 9.0, 1.6)


def test_drag_follows_the_mach_table():
    table = AeroTable([0.0, 1.0, 2.0], [0.4, 0.8, 0.8], [12.0] * 3, [1.9] * 3)
    p = RocketParams(thrust_curve=NO_MOTOR, aero_table=table)
    env = Environment(use_isa=False)
    plant = Plant(p, env)
    m = p.initial_mass
    for mach, cd in ((0.5, 0.6), (1.0, 0.8)):
        V = mach * env.a_const
        x = pack(ZERO3, [0.0, 0.0, -V], Q_DOWN, ZERO3, m)               # falling nose-first
        drag_accel = plant.derivatives(10.0, x, np.zeros(2))[5] + gravity_accel(0.0)
        expected = 0.5 * env.rho_const * V * V * p.ref_area * cd / m
        assert drag_accel == pytest.approx(expected, rel=1e-6)


def test_static_margin_follows_the_cp_table():
    table = AeroTable([0.0, 1.0], [0.5, 0.5], [12.0, 12.0], [1.9, 1.5])
    p = RocketParams(thrust_curve=NO_MOTOR, aero_table=table)
    plant = Plant(p, Environment(use_isa=False))

    def margin(mach):
        x = pack(ZERO3, [0.0, 0.0, mach * 340.29], Q_UP, ZERO3, p.initial_mass)
        return plant.telemetry(0.0, x, np.zeros(2))["static_margin"]

    assert margin(1.0) < margin(0.0)
