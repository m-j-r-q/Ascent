import numpy as np


def q_mul(a, b):
    """Hamilton product a ⊗ b. Quaternions are [w, x, y, z]."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def q_normalize(q):
    """Scale q to length 1 (needed again after every integration step)."""
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def q_from_axis_angle(axis, angle):
    """Quaternion for a rotation of `angle` radians about `axis`."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis))


def q_to_R(q):
    """3x3 rotation matrix for unit quaternion q. Maps body -> inertial."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ])


def q_dot(q, omega_body):
    """Time derivative of q given body-frame angular rates (rad/s)."""
    return 0.5 * q_mul(q, np.array([0.0, *omega_body]))
