import numpy as np
import pytest

from ascent.engine.massmodel import Component, Grain, MassModel
from ascent.engine.rocket import RocketParams

GRAIN = Grain(x_front=1.0, length=2.0, outer_radius=0.1)


def test_two_point_masses_give_cg_and_parallel_axis_inertia():
    model = MassModel([Component("a", 1.0, 0.0), Component("b", 3.0, 4.0)], GRAIN)
    x, I = model.properties(0.0, 0.0)
    assert x == pytest.approx(3.0)                       # (1*0 + 3*4) / 4
    assert I[1, 1] == pytest.approx(1.0 * 9.0 + 3.0 * 1.0)
    assert I[2, 2] == pytest.approx(I[1, 1])
    assert I[0, 0] == pytest.approx(0.0)


def test_solid_cylinder_matches_the_standard_formulas():
    m, L, d = 10.0, 2.0, 0.2
    model = MassModel([Component("tube", m, L / 2, "solid", L, d / 2)], GRAIN)
    x, I = model.properties(0.0, 0.0)
    r = d / 2
    assert x == pytest.approx(L / 2)
    assert I[0, 0] == pytest.approx(0.5 * m * r * r)
    assert I[1, 1] == pytest.approx(m * (3 * r * r + L * L) / 12)


def test_single_cylinder_agrees_with_the_legacy_uniform_model():
    legacy = RocketParams(dry_mass=10.0, diameter=0.2, length=2.0, x_cg=1.0)
    model = MassModel([Component("tube", 10.0, 1.0, "solid", 2.0, 0.1)], GRAIN)
    assert np.allclose(model.properties(0.0, 0.0)[1], legacy.inertia(10.0))


def test_thin_shell_has_more_roll_inertia_than_a_solid_cylinder():
    shell = Component("s", 1.0, 0.0, "shell", 1.0, 0.1).own_inertia()
    solid = Component("c", 1.0, 0.0, "solid", 1.0, 0.1).own_inertia()
    assert shell[0] == pytest.approx(1.0 * 0.1 ** 2)
    assert shell[0] > solid[0]


def test_radial_grain_keeps_its_centre_and_widens_its_core():
    g = Grain(1.0, 2.0, 0.1, inner_radius=0.0, burn="radial")
    full = g.remaining(2.0, 1.0)
    half = g.remaining(1.0, 0.5)
    assert full[0] == pytest.approx(2.0) and half[0] == pytest.approx(2.0)
    assert full[1] == pytest.approx(0.5 * 2.0 * 0.1 ** 2)      # solid cylinder at the start
    assert half[1] / 1.0 > full[1] / 2.0                       # hollow: more inertia per kg


def test_end_burning_grain_centre_moves_forward():
    g = Grain(1.0, 2.0, 0.1, burn="end")
    assert g.remaining(2.0, 1.0)[0] == pytest.approx(2.0)
    assert g.remaining(1.0, 0.5)[0] == pytest.approx(1.5)


def test_cg_moves_toward_the_nose_as_aft_propellant_burns():
    model = MassModel([Component("front", 10.0, 0.0)], GRAIN)
    x_full = model.properties(5.0, 5.0)[0]
    x_empty = model.properties(0.0, 5.0)[0]
    assert x_full > x_empty


def test_pitch_inertia_falls_as_propellant_burns():
    model = MassModel([Component("front", 10.0, 0.0), Component("aft", 5.0, 3.0)], GRAIN)
    assert model.properties(5.0, 5.0)[1][1, 1] > model.properties(1.0, 5.0)[1][1, 1]


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        Component("x", 1.0, 0.0, shape="cube")
    with pytest.raises(ValueError):
        Component("x", -1.0, 0.0)
    with pytest.raises(ValueError):
        MassModel([Component("zero", 0.0, 0.0)], GRAIN)
    with pytest.raises(ValueError):
        Grain(1.0, 2.0, 0.1, inner_radius=0.2)

def test_drain_keeps_the_liquid_at_the_aft_end_of_its_tank():
    g = Grain(10.0, 20.0, 1.0, burn="drain")
    assert g.remaining(10.0, 1.0)[0] == pytest.approx(20.0)        # full tank: its middle
    assert g.remaining(5.0, 0.5)[0] == pytest.approx(25.0)         # half left: aft half


def test_two_tanks_share_the_propellant_by_their_shares():
    tanks = [Grain(0.0, 10.0, 1.0, burn="drain", share=0.75),
             Grain(10.0, 10.0, 1.0, burn="drain", share=0.25)]
    model = MassModel([Component("c", 10.0, 10.0)], tanks)
    x_cg, _ = model.properties(40.0, 40.0)
    expected = (10.0 * 10.0 + 30.0 * 5.0 + 10.0 * 15.0) / 50.0
    assert x_cg == pytest.approx(expected)


def test_a_single_grain_still_works_and_bad_shares_are_rejected():
    assert MassModel([Component("c", 1.0, 0.0)], GRAIN).grain is GRAIN
    with pytest.raises(ValueError):
        Grain(0.0, 1.0, 0.1, share=0.0)
