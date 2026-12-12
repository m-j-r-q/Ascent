"""Airframe meshes built from a rocket definition. Pure NumPy: no Qt, no OpenGL.

Body axes: x points to the nose, origin at the launch CG. A definition's "visual" section
stores sections as fractions of the rocket length (from the nose) and of the body radius,
so editing the length or diameter rescales the picture. Fins, engines, legs and grid fins
are parameters of the same section.
"""
from dataclasses import dataclass

import numpy as np

from ..engine.rocket_io import GENERIC_VISUAL


@dataclass
class Part:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: tuple
    specular: float
    shininess: float


def parse_color(text, default=(0.8, 0.8, 0.8)):
    s = str(text).strip().lstrip("#")
    try:
        if len(s) != 6:
            raise ValueError
        return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4)) + (1.0,)
    except ValueError:
        return (*default, 1.0)


def section_rings(x_aft, x_nose, r_aft, r_nose, shape="straight", steps=14):
    """(x, radius) rings from the aft end to the nose end. 'ogive' is a pointed, curved profile."""
    if shape == "ogive":
        u = np.linspace(1.0, 0.0, steps + 1)               # aft end first: x increases
        xs = x_nose - u * (x_nose - x_aft)
        rs = r_nose + (r_aft - r_nose) * (2.0 * u - u * u)
        return [(float(x), float(max(r, 0.0))) for x, r in zip(xs, rs)]
    return [(float(x_aft), float(r_aft)), (float(x_nose), float(r_nose))]


def loft(rings, n=48, center=(0.0, 0.0), cap_aft=False, cap_nose=False):
    """Surface of revolution through rings [(x, radius), ...] with x increasing (tail to nose)."""
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    cy, cz = center
    verts = [np.column_stack([np.full(n, x), cy + r * np.cos(ang), cz + r * np.sin(ang)])
             for x, r in rings]
    faces = []
    for i in range(len(rings) - 1):
        a, b = i * n, (i + 1) * n
        ra, rb = rings[i][1], rings[i + 1][1]
        for k in range(n):
            k2 = (k + 1) % n
            if ra > 1e-9:                       # skip triangles collapsed onto a point
                faces.append((a + k, a + k2, b + k))
            if rb > 1e-9:
                faces.append((a + k2, b + k2, b + k))
    ring_vertices = n * len(rings)
    centres = []
    if cap_aft and rings[0][1] > 1e-9:
        c = ring_vertices + len(centres)
        centres.append([rings[0][0], cy, cz])
        faces += [(c, (k + 1) % n, k) for k in range(n)]
    if cap_nose and rings[-1][1] > 1e-9:
        c = ring_vertices + len(centres)
        centres.append([rings[-1][0], cy, cz])
        last = (len(rings) - 1) * n
        faces += [(c, last + k, last + (k + 1) % n) for k in range(n)]
    V = np.vstack(verts)
    if centres:
        V = np.vstack([V, np.array(centres)])
    return V, np.array(faces, dtype=np.int32)


_BOX_FACES = [(0, 3, 2), (0, 2, 1), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
              (3, 7, 6), (3, 6, 2), (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]


def _rotate(x, d, t, phi):
    """Local (x, radial d, tangential t) -> body (x, y, z), turned by phi about the x-axis."""
    c, s = np.cos(phi), np.sin(phi)
    return (x, d * c - t * s, d * s + t * c)


def box_mesh(x0, x1, d0, d1, t0, t1, phi):
    """Box spanning x0..x1 (axial), d0..d1 (radial), t0..t1 (tangential) at angle phi."""
    corners = [(x0, d0, t0), (x1, d0, t0), (x1, d1, t0), (x0, d1, t0),
               (x0, d0, t1), (x1, d0, t1), (x1, d1, t1), (x0, d1, t1)]
    V = np.array([_rotate(x, d, t, phi) for x, d, t in corners], dtype=float)
    return V, np.array(_BOX_FACES, dtype=np.int32)


def fin_mesh(points_xd, thickness, phi):
    """Thin prism from a convex polygon in the (x, radial) plane, listed counter-clockwise."""
    n = len(points_xd)
    half = thickness / 2.0
    local = [(x, d, half) for x, d in points_xd] + [(x, d, -half) for x, d in points_xd]
    V = np.array([_rotate(x, d, t, phi) for x, d, t in local], dtype=float)
    faces = []
    for k in range(1, n - 1):
        faces.append((0, k, k + 1))                    # top face, normal +t
        faces.append((n, n + k + 1, n + k))            # bottom face, normal -t
    for i in range(n):
        j = (i + 1) % n
        faces.append((i + n, j + n, j))                # side faces, outward
        faces.append((i + n, j, i))
    return V, np.array(faces, dtype=np.int32)


def _merge(meshes):
    verts, faces, offset = [], [], 0
    for V, F in meshes:
        verts.append(V)
        faces.append(np.asarray(F, dtype=np.int32) + offset)
        offset += len(V)
    return np.vstack(verts), np.vstack(faces)


def _material(color):
    lum = 0.30 * color[0] + 0.59 * color[1] + 0.11 * color[2]
    return 0.2 + 0.4 * lum, 24.0 + 40.0 * lum


def _fin_pieces(f, L, R, cg_x):
    root, tip = f["root"] * L, f["tip"] * L
    span, sweep = f["span"] * 2.0 * R, min(f["sweep"] * L, f["root"] * L)
    x_te = cg_x - L                                    # trailing edge flush with the tail
    x_rle = x_te + root
    x_tle = x_rle - sweep
    x_tte = max(x_tle - tip, x_te)
    poly = [(x_te, R), (x_rle, R), (x_tle, R + span), (x_tte, R + span)]
    count = int(f["count"])
    thickness = max(0.04 * span, 1e-3)
    return [fin_mesh(poly, thickness, 2.0 * np.pi * k / count) for k in range(count)]


def _engine_pieces(e, L, R, cg_x):
    n = int(e["count"])
    ring, exit_r, throat_r = e.get("ring", 0.67) * R, e["exit"] * R, e.get("throat", 0.09) * R
    x_tail, x_base = cg_x - L, cg_x - e["x_base"] * L
    centres = [(0.0, 0.0)]
    if n > 1:
        centres += [(ring * np.cos(2 * np.pi * k / (n - 1)), ring * np.sin(2 * np.pi * k / (n - 1)))
                    for k in range(n - 1)]
    return [loft([(x_tail, exit_r), (x_base, throat_r)], 20, center=c, cap_nose=True)
            for c in centres]


def _leg_pieces(g, L, R, cg_x):
    n = int(g["count"])
    w, thick = g.get("half_width", 0.19) * R, g.get("thickness", 0.19) * R
    x0, x1 = cg_x - g["x_bottom"] * L, cg_x - g["x_top"] * L
    offset = np.pi / 4.0 if n == 4 else 0.0
    return [box_mesh(x0, x1, 0.98 * R, R + thick, -w, w, offset + 2.0 * np.pi * k / n)
            for k in range(n)]


def _grid_fin_pieces(g, L, R, cg_x):
    n = int(g["count"])
    x0 = cg_x - (g["x"] + g["chord"] / 2.0) * L
    x1 = cg_x - (g["x"] - g["chord"] / 2.0) * L
    w, thick = g.get("span", 0.49) * R, g.get("thickness", 0.07) * R
    return [box_mesh(x0, x1, 0.99 * R, R + thick, -w, w, 2.0 * np.pi * k / n)
            for k in range(n)]


def build_parts(defn, cg_x, sides=48):
    """Meshes for a rocket definition, one Part per colour. cg_x is the launch CG from the nose."""
    L = float(defn["length"])
    R = 0.5 * float(defn["diameter"])
    vis = defn.get("visual") or GENERIC_VISUAL
    pieces = []                                        # (colour text, name, vertices, faces)

    sections = vis.get("sections", [])
    if sections:
        nose_i = min(range(len(sections)), key=lambda i: float(sections[i]["x0"]))
        aft_i = max(range(len(sections)), key=lambda i: float(sections[i]["x1"]))
    for i, s in enumerate(sections):
        a0, a1 = float(s["x0"]), float(s["x1"])
        r_nose, r_aft = float(s["r0"]) * R, float(s["r1"]) * R
        rings = section_rings(cg_x - a1 * L, cg_x - a0 * L, r_aft, r_nose, s.get("shape", "straight"))
        V, F = loft(rings, sides, cap_aft=(i == aft_i), cap_nose=(i == nose_i))
        pieces.append((s.get("color", "#dddddd"), s.get("name", "section"), V, F))

    extras = (("fins", _fin_pieces, "Fins"), ("engines", _engine_pieces, "Engines"),
              ("legs", _leg_pieces, "Legs"), ("grid_fins", _grid_fin_pieces, "Grid fins"))
    for key, builder, label in extras:
        spec = vis.get(key)
        if spec and int(spec.get("count", 0)) > 0:
            for V, F in builder(spec, L, R, cg_x):
                pieces.append((spec.get("color", "#555555"), label, V, F))

    groups = {}
    for color, name, V, F in pieces:
        groups.setdefault(color, []).append((name, V, F))
    parts = []
    for color, items in groups.items():
        V, F = _merge([(v, f) for _, v, f in items])
        rgba = parse_color(color)
        spec, shin = _material(rgba)
        parts.append(Part(name=", ".join(dict.fromkeys(n for n, _, _ in items)), vertices=V,
                          faces=F, color=rgba, specular=spec, shininess=shin))
    return parts
