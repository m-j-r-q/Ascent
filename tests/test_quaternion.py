import numpy as np
from scipy.integrate import solve_ivp

from ascent.engine.quaternion import (
    q_mul, q_normalize, q_from_axis_angle, q_to_R, q_dot,
)


def random_unit_quaternion(rng):
    return q_normalize(rng.normal(size=4))


def test_normalize_gives_unit_length():
    q = q_normalize([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(np.linalg.norm(q), 1.0)


def test_identity_gives_identity_matrix():
    q = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(q_to_R(q), np.eye(3))


def test_90_degrees_about_z_sends_x_to_y():
    q = q_from_axis_angle([0, 0, 1], np.pi / 2)
    assert np.allclose(q_to_R(q) @ [1, 0, 0], [0, 1, 0])


def test_R_is_a_proper_rotation():
    rng = np.random.default_rng(0)
    for _ in range(100):
        R = q_to_R(random_unit_quaternion(rng))
        assert np.allclose(R.T @ R, np.eye(3))      # orthonormal
        assert np.isclose(np.linalg.det(R), 1.0)    # not a reflection


def test_quaternion_product_matches_matrix_product():
    rng = np.random.default_rng(1)
    for _ in range(100):
        a = random_unit_quaternion(rng)
        b = random_unit_quaternion(rng)
        assert np.allclose(q_to_R(q_mul(a, b)), q_to_R(a) @ q_to_R(b))


def test_full_turn_returns_to_start_with_sign_flip():
    omega = np.array([0.0, 0.0, 2 * np.pi])   # one full turn in 1 second
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    sol = solve_ivp(lambda t, q: q_dot(q, omega), (0.0, 1.0), q0,
                    rtol=1e-10, atol=1e-12)
    q_end = sol.y[:, -1]
    assert np.allclose(q_to_R(q_end), np.eye(3), atol=1e-6)  # same rotation
    assert np.allclose(q_end, -q0, atol=1e-6)                # double cover
    assert np.isclose(np.linalg.norm(q_end), 1.0, atol=1e-8)
