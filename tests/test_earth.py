import numpy as np
import pytest

from ascent.engine import earth
from ascent.engine.atmosphere import G0
from ascent.engine.plant import Plant
from ascent.engine.integrator import rk4_step
from ascent.engine.rigidbody import pack
from ascent.engine.rocket import Environment, RocketParams, ThrustCurve

R = earth.R_EARTH


def on_surface(angle):
    """A point on the ground `angle` radians from the launch point, towards the east."""
    return np.array([R * np.sin(angle), 0.0, R * np.cos(angle) - R])


def test_altitude_and_gravity_at_the_pad_and_aloft():
    assert earth.altitude([0.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-6)
    assert earth.altitude([0.0, 0.0, 100.0]) == pytest.approx(100.0, abs=1e-6)
    assert np.allclose(earth.gravity_vector([0.0, 0.0, 0.0]), [0.0, 0.0, -G0])
    g = earth.gravity_vector([0.0, 0.0, 100e3])
    assert np.linalg.norm(g) == pytest.approx(G0 * (R / (R + 100e3)) ** 2, rel=1e-9)


def test_gravity_points_at_the_centre_far_from_the_pad():
    r = on_surface(0.1) + earth.up(on_surface(0.1)) * 50e3
    g = earth.gravity_vector(r)
    assert np.allclose(g / np.linalg.norm(g), -earth.up(r))
    assert g[0] < 0.0 and g[2] < 0.0           # pulls back toward the pad and down


def test_surface_drops_away_with_distance():
    assert earth.surface_z(100e3, 0.0) == pytest.approx(-100e3 ** 2 / (2 * R), rel=1e-3)
    assert earth.altitude([30e3, 0.0, earth.surface_z(30e3, 0.0)]) == pytest.approx(0.0, abs=1e-6)


def test_local_frame_is_orthonormal_and_carried_without_twist():
    for angle in (0.0, 0.05, 0.4, 1.2):
        e, n, u = earth.local_frame(on_surface(angle))
        assert np.allclose([e @ e, n @ n, u @ u, e @ n, e @ u, n @ u], [1, 1, 1, 0, 0, 0],
                           atol=1e-12)
        assert np.allclose(np.cross(e, n), u)
    e, n, u = earth.local_frame(on_surface(0.1))                  # flying east: north stays north
    assert np.allclose(n, [0.0, 1.0, 0.0])
    assert np.allclose(e, [np.cos(0.1), 0.0, -np.sin(0.1)])
    assert earth.ground_range(on_surface(0.1)) == pytest.approx(R * 0.1)


def test_ray_hits_the_ground_below():
    hit = earth.ray_surface_hit([1000.0, 0.0, 5000.0], [0.0, 0.0, -1.0])
    assert hit[0] == pytest.approx(1000.0) and hit[2] == pytest.approx(earth.surface_z(1000.0, 0.0))
    assert earth.ray_surface_hit([0.0, 0.0, 100.0], [0.0, 0.0, 1.0]) is None


def test_a_body_at_circular_speed_stays_in_orbit():
    """Verifies gravity, the integrator and the frame together: a quarter orbit."""
    p = RocketParams(thrust_curve=ThrustCurve.constant(0.0, 1.0))
    plant = Plant(p, Environment(aero_enabled=False))
    r_orb = R + 400e3
    v_c = np.sqrt(earth.MU / r_orb)
    x = pack([0.0, 0.0, 400e3], [v_c, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
             p.initial_mass)
    f = lambda t, s: plant.derivatives(t, s, np.zeros(2))
    period = 2.0 * np.pi * np.sqrt(r_orb ** 3 / earth.MU)
    t, steps = 0.0, int(period / 4.0)
    for _ in range(steps):
        x = rk4_step(f, t, x, 1.0)
        t += 1.0
    assert abs(earth.altitude(x[0:3]) - 400e3) < 100.0
    assert abs(np.linalg.norm(x[3:6]) - v_c) < 0.5
    angle = np.arccos(np.clip(earth.up(x[0:3])[2], -1.0, 1.0))
    assert angle == pytest.approx(np.pi / 2.0, abs=2e-3)         # a quarter of the way round
