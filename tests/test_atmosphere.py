import numpy as np
import pytest

from ascent.engine.atmosphere import isa, isa_geopotential


def test_sea_level():
    atm = isa_geopotential(0.0)
    assert atm.T == pytest.approx(288.15)
    assert atm.p == pytest.approx(101325.0)
    assert atm.rho == pytest.approx(1.225, rel=1e-3)
    assert atm.a == pytest.approx(340.29, rel=1e-3)


def test_tropopause_11km():
    atm = isa_geopotential(11000.0)
    assert atm.T == pytest.approx(216.65)
    assert atm.p == pytest.approx(22632.0, rel=1e-3)
    assert atm.rho == pytest.approx(0.3639, rel=2e-3)


def test_20km_and_32km():
    a20 = isa_geopotential(20000.0)
    assert a20.p == pytest.approx(5474.9, rel=1e-3)
    assert a20.rho == pytest.approx(0.08803, rel=2e-3)
    a32 = isa_geopotential(32000.0)
    assert a32.T == pytest.approx(228.65)
    assert a32.p == pytest.approx(868.02, rel=1e-3)
    assert a32.rho == pytest.approx(0.013225, rel=3e-3)


def test_density_and_pressure_fall_with_altitude():
    heights = np.linspace(0.0, 80000.0, 200)
    rho = np.array([isa(h).rho for h in heights])
    p = np.array([isa(h).p for h in heights])
    assert np.all(np.diff(rho) < 0)
    assert np.all(np.diff(p) < 0)


def test_below_ground_is_clamped_to_sea_level():
    assert isa(-50.0).rho == pytest.approx(isa(0.0).rho, rel=1e-3)
