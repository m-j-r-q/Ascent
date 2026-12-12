import numpy as np
import pytest

from ascent.engine.integrator import rk4_step
from ascent.engine.quaternion import q_from_axis_angle, q_to_R
from ascent.engine.rigidbody import normalize_state, pack, rigid_body_derivative

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO3 = np.zeros(3)


def test_free_fall_matches_analytic():
    g = np.array([0.0, 0.0, -9.81])
    f = lambda t, s: rigid_body_derivative(s, ZERO3, ZERO3, np.eye(3), 0.0, g)
    x = pack(ZERO3, ZERO3, IDENTITY, ZERO3, 1.0)
    t, h = 0.0, 0.01
    for _ in range(200):
        x = rk4_step(f, t, x, h)
        t += h
    assert x[2] == pytest.approx(-0.5 * 9.81 * 4.0, abs=1e-9)
    assert x[5] == pytest.approx(-9.81 * 2.0, abs=1e-9)


def test_body_force_is_rotated_into_the_inertial_frame():
    q = q_from_axis_angle([0, 1, 0], -np.pi / 2)        # body x-axis -> inertial up
    x = pack(ZERO3, ZERO3, q, ZERO3, 2.0)
    dx = rigid_body_derivative(x, np.array([10.0, 0.0, 0.0]), ZERO3,
                               np.eye(3), 0.0, ZERO3)
    assert np.allclose(dx[3:6], [0.0, 0.0, 5.0])


def test_mass_rate_is_passed_through():
    x = pack(ZERO3, ZERO3, IDENTITY, ZERO3, 5.0)
    dx = rigid_body_derivative(x, ZERO3, ZERO3, np.eye(3), -0.3, ZERO3)
    assert dx[13] == pytest.approx(-0.3)


def test_torque_free_axisymmetric_body_matches_analytic_solution():
    Ixx, Iyy = 2.0, 5.0
    I = np.diag([Ixx, Iyy, Iyy])
    w0 = np.array([3.0, 1.0, 0.0])
    f = lambda t, s: rigid_body_derivative(s, ZERO3, ZERO3, I, 0.0, ZERO3)
    x = pack(ZERO3, ZERO3, IDENTITY, w0, 10.0)
    L0 = q_to_R(x[6:10]) @ (I @ x[10:13])               # angular momentum, inertial
    T, h = 2.0, 1e-3
    t = 0.0
    for _ in range(int(round(T / h))):
        x = normalize_state(rk4_step(f, t, x, h))
        t += h
    w = x[10:13]
    lam = (Iyy - Ixx) * w0[0] / Iyy                      # transverse rotation rate
    assert w[0] == pytest.approx(w0[0], abs=1e-6)        # spin about the axis is constant
    assert w[1] == pytest.approx(w0[1] * np.cos(lam * T), abs=1e-5)
    assert w[2] == pytest.approx(-w0[1] * np.sin(lam * T), abs=1e-5)
    L = q_to_R(x[6:10]) @ (I @ w)
    assert np.allclose(L, L0, atol=1e-5)                 # momentum conserved in space
