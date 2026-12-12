import numpy as np
import pytest

from ascent.engine.integrator import euler_step, rk4_step


def integrate(step, f, x0, T, h):
    x, t = np.array(x0, dtype=float), 0.0
    for _ in range(int(round(T / h))):
        x = step(f, t, x, h)
        t += h
    return x


def decay_error(step, h):
    f = lambda t, x: -x                      # exact solution: exp(-t)
    x = integrate(step, f, [1.0], 1.0, h)
    return abs(x[0] - np.exp(-1.0))


def test_rk4_error_drops_about_16x_when_step_is_halved():
    ratio = decay_error(rk4_step, 0.1) / decay_error(rk4_step, 0.05)
    assert ratio > 14.0                      # fourth-order method


def test_euler_error_drops_about_2x_when_step_is_halved():
    ratio = decay_error(euler_step, 0.1) / decay_error(euler_step, 0.05)
    assert 1.8 < ratio < 2.2                 # first-order method


def test_rk4_is_far_more_accurate_than_euler():
    assert decay_error(rk4_step, 0.1) < 1e-3 * decay_error(euler_step, 0.1)


def test_rk4_is_exact_for_a_cubic():
    f = lambda t, x: np.array([t ** 2])      # exact solution: t^3 / 3
    x = integrate(rk4_step, f, [0.0], 2.0, 0.25)
    assert x[0] == pytest.approx(8.0 / 3.0, abs=1e-12)
