"""Engine plume shape and mesh. Pure NumPy: no Qt, no OpenGL.

The plume is built in a frame with the nozzle exit plane at x = 0 and the plume along -x.
Its shape follows the pressure ratio between the nozzle exit and the surrounding air:
near the ground (exit pressure below ambient) it stays narrow with bright shock diamonds;
as the air thins it bulges outward into a wide, faint bell. This is a visual model driven by
physical quantities, not a fluid simulation.
"""
from dataclasses import dataclass

import numpy as np

from ..engine import earth
from .exhaust import FIRE_B, FIRE_G, FIRE_KEYS, FIRE_R

SEA_LEVEL = 101325.0
# (radius as a fraction of the envelope, base opacity): the inner shells are brighter, so
# additive blending makes a hot core with a soft edge.
SHELLS = ((1.00, 0.20), (0.62, 0.30), (0.30, 0.45))


@dataclass
class PlumeLayout:
    r_env: float            # radius of the envelope that contains every nozzle [m]
    r_exit: float           # exit radius of one nozzle [m]
    offsets: np.ndarray     # (n, 2) nozzle centres relative to the axis [m]
    p_exit: float           # nozzle exit pressure [Pa]


@dataclass
class PlumeShape:
    length: float           # [m]
    widest: float           # widest radius as a multiple of r_env
    brightness: float       # 0..1
    spacing: float          # distance between shock diamonds [m]
    diamonds: float         # 0..1 strength of the shock diamonds


def engine_layout(defn):
    """Nozzle layout from a rocket definition (its visual "engines" section)."""
    R = 0.5 * float(defn["diameter"])
    p_exit = float((defn.get("engine") or {}).get("p_exit", 60_000.0))
    eng = (defn.get("visual") or {}).get("engines")
    if eng and int(eng.get("count", 0)) > 0:
        n = int(eng["count"])
        ring = float(eng.get("ring", 0.67)) * R
        r_exit = float(eng["exit"]) * R
        offsets = [(0.0, 0.0)]
        if n > 1:
            offsets += [(ring * np.cos(2.0 * np.pi * k / (n - 1)),
                         ring * np.sin(2.0 * np.pi * k / (n - 1))) for k in range(n - 1)]
        return PlumeLayout(ring + r_exit if n > 1 else r_exit, r_exit,
                           np.array(offsets), p_exit)
    r_exit = 0.55 * R
    return PlumeLayout(r_exit, r_exit, np.zeros((1, 2)), p_exit)


def plume_shape(p_ambient, thrust_frac, layout, flicker=1.0):
    p = max(float(p_ambient), 1.0)
    ratio = layout.p_exit / p                        # > 1: the exhaust is underexpanded
    pf = min(p / SEA_LEVEL, 1.0)
    length = layout.r_env * 20.0 * (1.0 + 1.5 * (1.0 - pf)) * (0.35 + 0.65 * thrust_frac) * flicker
    widest = float(np.clip(1.0 + 1.6 * np.log10(ratio), 1.0, 12.0)) if ratio > 1.0 else 0.95
    brightness = (0.30 + 0.70 * pf ** 0.35) * (0.25 + 0.75 * min(thrust_frac, 1.0))
    log_ratio = np.log10(ratio)
    diamonds = float(np.clip(abs(log_ratio) / 0.15, 0.0, 1.0)
                     * np.clip((0.9 - log_ratio) / 0.5, 0.0, 1.0))
    spacing = 1.8 * layout.r_env * np.sqrt(abs(ratio - 1.0) + 0.5)
    return PlumeShape(length, widest, brightness, spacing, diamonds)


def _ramp(tt):
    return np.column_stack([np.interp(tt, FIRE_KEYS, FIRE_R),
                            np.interp(tt, FIRE_KEYS, FIRE_G),
                            np.interp(tt, FIRE_KEYS, FIRE_B)])


def _tube(xs, radii, n_side, center=(0.0, 0.0)):
    """Vertices of a surface of revolution along x: ring i at xs[i], radius radii[i]."""
    ang = np.linspace(0.0, 2.0 * np.pi, n_side, endpoint=False)
    cy, cz = center
    rings = [np.column_stack([np.full(n_side, x), cy + r * np.cos(ang), cz + r * np.sin(ang)])
             for x, r in zip(xs, radii)]
    return np.vstack(rings)


def _tube_faces(n_rings, n_side, base):
    k = np.arange(n_side)
    k2 = (k + 1) % n_side
    faces = []
    for i in range(n_rings - 1):
        a, b = base + i * n_side, base + (i + 1) * n_side
        faces.append(np.column_stack([a + k, a + k2, b + k]))
        faces.append(np.column_stack([a + k2, b + k2, b + k]))
    return np.vstack(faces)


def build_plume(shape, layout, n_side=20, n_rings=16, n_core_rings=8, n_core_side=10):
    """(vertices, faces, vertex_colors, (diamond_positions, diamond_sizes, diamond_alphas)).

    The face array depends only on the layout, never on the shape, so a mesh item can keep
    its faces and just receive new vertices and colours each frame."""
    t = np.linspace(0.0, 1.0, n_rings)
    s = shape.length * t ** 1.25
    radius = layout.r_env * (1.0 + (shape.widest - 1.0) * (1.0 - np.exp(-3.5 * t)))
    radius = radius * np.sqrt(np.clip(1.0 - t ** 3, 0.0, 1.0))
    if shape.diamonds > 0.0 and shape.spacing > 0.0:
        radius = radius * (1.0 + 0.07 * shape.diamonds * np.cos(2.0 * np.pi * s / shape.spacing))
    radius = np.maximum(radius, 0.02 * layout.r_env)
    cluster = len(layout.offsets) > 1
    # Seen from the side the individual engine cores should show through near the nozzles.
    fade_in = np.clip(0.35 + t / 0.2, 0.0, 1.0) if cluster else np.ones_like(t)

    verts, colors, faces = [], [], []
    base = 0
    for frac, alpha0 in SHELLS:
        verts.append(_tube(-s, radius * frac, n_side))
        rgb = _ramp(t * (0.55 + 0.45 * frac))                    # inner shells look hotter
        alpha = alpha0 * shape.brightness * (1.0 - t) ** 1.2 * fade_in / np.sqrt(shape.widest)
        colors.append(np.repeat(np.column_stack([rgb, alpha]), n_side, axis=0))
        faces.append(_tube_faces(n_rings, n_side, base))
        base += n_rings * n_side

    if cluster:
        tc = np.linspace(0.0, 1.0, n_core_rings)
        core_len = min(0.5 * shape.length, 8.0 * layout.r_exit)
        rc = np.maximum(layout.r_exit * (1.0 - 0.5 * tc) * np.sqrt(1.0 - tc ** 3),
                        0.02 * layout.r_exit)
        rgb = _ramp(0.05 + 0.3 * tc)
        alpha = 0.55 * shape.brightness * (1.0 - tc) ** 0.8
        core_colors = np.repeat(np.column_stack([rgb, alpha]), n_core_side, axis=0)
        for oy, oz in layout.offsets:
            verts.append(_tube(-core_len * tc ** 1.1, rc, n_core_side, (oy, oz)))
            colors.append(core_colors)
            faces.append(_tube_faces(n_core_rings, n_core_side, base))
            base += n_core_rings * n_core_side

    # Shock diamonds: bright blobs along the axis, only when the nozzle is mismatched.
    positions, sizes, alphas = [], [], []
    if shape.diamonds > 0.01 and shape.spacing > 0.0:
        for k in range(1, 7):
            sk = k * shape.spacing * (1.0 - 0.04 * k)
            if sk > 0.8 * shape.length:
                break
            positions.append([-sk, 0.0, 0.0])
            sizes.append(2.0 * float(np.interp(sk, s, radius)) * 0.55)
            alphas.append(0.55 * shape.diamonds * shape.brightness * 0.78 ** k)
    dia = (np.array(positions).reshape(-1, 3), np.array(sizes), np.array(alphas))
    return (np.vstack(verts), np.vstack(faces).astype(np.int32), np.vstack(colors), dia)


def flatten_at_ground(V, axis_xy, unit):
    """Plume vertices that would be underground are pressed onto the ground and spread
    outward, like exhaust hitting a flame deflector."""
    V = np.array(V, dtype=float)
    floor = earth.surface_z(V[:, 0], V[:, 1])
    depth = floor - V[:, 2]
    below = depth > 0.0
    if below.any():
        axis = np.asarray(axis_xy, dtype=float)
        rel = V[below, :2] - axis
        V[below, :2] = axis + rel * (1.0 + depth[below, None] / max(float(unit), 1e-6))
        V[below, 2] = floor[below] + 0.05
    return V
