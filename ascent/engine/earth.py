"""A spherical, non-rotating Earth in the launch-fixed frame.

Frame: x east, y north, z up at the launch point, with the origin ON THE GROUND at the pad.
The Earth's centre is at (0, 0, -R). "Up" anywhere else points away from the centre, and
gravity points toward it, so a long flight curves over the horizon like the real thing.
"""
import numpy as np

from .atmosphere import G0

R_EARTH = 6_371_000.0
MU = G0 * R_EARTH ** 2            # chosen so that gravity is exactly G0 at the surface
CENTER = np.array([0.0, 0.0, -R_EARTH])


def radius_vector(r):
    return np.asarray(r, dtype=float) - CENTER


def altitude(r):
    """Height above the surface [m]."""
    return float(np.linalg.norm(radius_vector(r)) - R_EARTH)


def up(r):
    v = radius_vector(r)
    return v / np.linalg.norm(v)


def gravity_vector(r):
    v = radius_vector(r)
    d = np.linalg.norm(v)
    return -MU * v / d ** 3


def surface_z(x, y):
    """Height of the ground above the launch plane at horizontal position (x, y)."""
    rho2 = np.asarray(x, dtype=float) ** 2 + np.asarray(y, dtype=float) ** 2
    return np.sqrt(np.maximum(R_EARTH ** 2 - rho2, 0.0)) - R_EARTH


def local_frame(r):
    """(east, north, up) at position r, carried over from the launch frame without twist
    (a rotation about the axis perpendicular to both z and the local up)."""
    u = up(r)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, u)
    s = float(np.linalg.norm(axis))
    if s < 1e-12:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), u
    k = axis / s
    c = float(u[2])
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    rot = c * np.eye(3) + (1.0 - c) * np.outer(k, k) + s * K
    return rot @ np.array([1.0, 0.0, 0.0]), rot @ np.array([0.0, 1.0, 0.0]), u


def ground_range(r):
    """Distance travelled along the ground from the launch point [m]."""
    return float(R_EARTH * np.arccos(np.clip(up(r)[2], -1.0, 1.0)))


def ray_surface_hit(p, d):
    """Where a ray from p along unit direction d first meets the ground, or None."""
    w = radius_vector(p)
    d = np.asarray(d, dtype=float)
    b = float(np.dot(w, d))
    c = float(np.dot(w, w) - R_EARTH ** 2)
    disc = b * b - c
    if disc < 0.0:
        return None
    t = -b - np.sqrt(disc)
    if t < 0.0:
        return None
    return np.asarray(p, dtype=float) + t * d
