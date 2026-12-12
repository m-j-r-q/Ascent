"""6DOF rigid-body equations of motion with a quaternion attitude.

State vector x (14 numbers):
    x[0:3]   position r in the inertial frame (x east, y north, z up)
    x[3:6]   velocity v in the inertial frame
    x[6:10]  quaternion q [w, x, y, z], body -> inertial
    x[10:13] angular rates omega in the body frame
    x[13]    mass m
"""
import numpy as np

from .quaternion import q_dot, q_normalize, q_to_R

STATE_SIZE = 14


def pack(r, v, q, w, m):
    return np.concatenate([np.asarray(r, float), np.asarray(v, float),
                           np.asarray(q, float), np.asarray(w, float), [float(m)]])


def unpack(x):
    return x[0:3], x[3:6], x[6:10], x[10:13], x[13]


def normalize_state(x):
    """Return a copy of x with the quaternion rescaled to length 1."""
    x = np.array(x, dtype=float)
    x[6:10] = q_normalize(x[6:10])
    return x


def rigid_body_derivative(x, F_body, M_body, I_body, mdot, g_vec):
    """dx/dt for a body with total force F_body [N] and moment M_body [N m]
    (both in the body frame, gravity excluded), inertia I_body, mass rate mdot
    and gravity vector g_vec (inertial frame).

    The small term (dI/dt) * omega from the changing inertia is neglected.
    """
    r, v, q, w, m = unpack(x)
    qn = q_normalize(q)           # RK4 stages can leave q slightly off unit length
    R = q_to_R(qn)
    dx = np.empty(STATE_SIZE)
    dx[0:3] = v
    dx[3:6] = R @ F_body / m + g_vec
    dx[6:10] = q_dot(qn, w)
    dx[10:13] = np.linalg.solve(I_body, M_body - np.cross(w, I_body @ w))
    dx[13] = mdot
    return dx
