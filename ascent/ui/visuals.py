"""Appearance settings and the pure-NumPy pieces of the scene (no Qt, no OpenGL)."""
from dataclasses import dataclass
from ..engine import earth
import numpy as np

SKY_MODES = ("Sky by altitude", "Solid colour", "Night")
GROUND_KINDS = {
    "Grass": (0.17, 0.33, 0.15),
    "Desert": (0.58, 0.47, 0.32),
    "Concrete": (0.47, 0.47, 0.49),
    "Ocean": (0.04, 0.18, 0.33),
    "None": None,
}

# Grid layers per camera mode: ((fine spacing, fine half-extent), (coarse spacing, coarse
# half-extent)) in metres. The grid is re-centred on the camera in steps of its spacing,
# so it always looks fixed in the world but never has an edge in view.
GRID_SPECS = {
    "Close follow": ((10.0, 150.0), (100.0, 1500.0)),
    "Wide follow": ((100.0, 3000.0), (1000.0, 30000.0)),
    "Overview (fixed)": ((500.0, 10000.0), (5000.0, 100000.0)),
    "Earth view": ((10_000.0, 300_000.0), (100_000.0, 3_000_000.0)),
}


@dataclass
class AppearanceSettings:
    sky_mode: str = "Sky by altitude"
    solid_rgb: tuple = (20, 24, 33)
    sky_scale: float = 1.0        # >1 makes the sky darken at lower altitude
    ground: str = "Grass"
    grid: bool = True
    ref_field: bool = True        # fixed dots around the rocket
    ref_strength: float = 0.4     # 0 = invisible, 1 = strong
    streaks: bool = False         # speed streaks on the dots
    mast: bool = True             # altitude mast beside the pad
    poles: bool = False           # distance poles around the pad
    hud: bool = True
    smoke: bool = True
    plume_gain: float = 1.0
    fov: float = 60.0


_SKY_ALT = np.array([0.0, 1000.0, 3000.0, 8000.0, 20000.0, 45000.0, 80000.0])
_SKY_RGB = np.array([[135, 190, 245], [100, 160, 235], [62, 112, 200], [28, 58, 145],
                     [9, 22, 75], [2, 5, 28], [0, 0, 0]], dtype=float)


def sky_rgb(altitude, mode="Sky by altitude", solid_rgb=(20, 24, 33), scale=1.0):
    """Background colour as three ints 0-255."""
    if mode == "Solid colour":
        return tuple(int(c) for c in solid_rgb)
    if mode == "Night":
        return (5, 8, 20)
    h = altitude * scale
    return tuple(int(round(np.interp(h, _SKY_ALT, _SKY_RGB[:, i]))) for i in range(3))


def snap(value, spacing):
    """Round value to the nearest multiple of spacing."""
    return float(np.round(value / spacing) * spacing)


def interpolate_state(prev, curr, alpha):
    """State between two physics steps, for smooth drawing. Everything is blended linearly
    except the quaternion, which is blended and re-normalised."""
    a = float(np.clip(alpha, 0.0, 1.0))
    prev = np.asarray(prev, dtype=float)
    curr = np.asarray(curr, dtype=float)
    out = prev + (curr - prev) * a
    qp, qc = prev[6:10], curr[6:10]
    if np.dot(qp, qc) < 0.0:               # q and -q are the same rotation: blend the short way
        qp = -qp
    q = qp + (qc - qp) * a
    n = np.linalg.norm(q)
    out[6:10] = q / n if n > 0.0 else qc
    return out


class ReferenceField:
    """Points fixed in the world around the rocket. As the rocket moves they stream past,
    which gives a sense of speed. Points leaving the box wrap to the other side, fading in
    and out at the edges (and near the rocket) so they never pop."""

    def __init__(self, count=160, seed=0):
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.reset(np.zeros(3), 30.0)

    def reset(self, center, half):
        self.half = float(half)
        self.pos = np.asarray(center, dtype=float) + self.rng.uniform(
            -half, half, (self.count, 3))
        self._update_fade(np.asarray(center, dtype=float))

    def update(self, center, half=None):
        if half is not None and half != self.half:
            self.reset(center, half)
            return
        c = np.asarray(center, dtype=float)
        h = self.half
        rel = (self.pos - c + h) % (2.0 * h) - h
        self.pos = c + rel
        self._update_fade(c)

    def _update_fade(self, c):
        rel = self.pos - c
        edge = np.abs(rel).max(axis=1)
        dist = np.linalg.norm(rel, axis=1)
        inner = 0.15 * self.half                     # keep the area around the rocket clear
        self.fade = (np.clip(2.0 * (1.0 - edge / self.half), 0.0, 1.0)
                     * np.clip((dist - inner) / inner, 0.0, 1.0))

    def streaks(self, velocity, seconds):
        """Line segments (head, tail) for every point; the tail trails toward where it came from."""
        seg = np.empty((2 * self.count, 3))
        seg[0::2] = self.pos
        seg[1::2] = self.pos + np.asarray(velocity, dtype=float) * seconds
        return seg


def altitude_mast_segments(x=25.0, y=0.0, base_z=0.0, max_alt=120000.0):
    """A vertical mast beside the pad with ticks every 100 m, 500 m and 1 km (line pairs)."""
    ticks = ([(a, 15.0) for a in range(100, 2001, 100)]
             + [(a, 50.0) for a in range(2500, 10001, 500)]
             + [(a, 200.0) for a in range(11000, int(max_alt) + 1, 1000)])
    segs = [[x, y, base_z], [x, y, max_alt]]
    for alt, half in ticks:
        segs += [[x, y - half, float(alt)], [x, y + half, float(alt)]]
    return np.array(segs, dtype=float)


def pole_segments(floor_z, count=8):
    """Vertical poles on rings around the pad, as distance references (line pairs)."""
    segs = []
    for radius, height in ((100.0, 15.0), (300.0, 40.0), (1000.0, 120.0)):
        for k in range(count):
            ang = 2.0 * np.pi * k / count
            x, y = radius * np.cos(ang), radius * np.sin(ang)
            segs += [[x, y, floor_z], [x, y, floor_z + height]]
    return np.array(segs, dtype=float)


def _pairs(points):
    """Consecutive points -> line-segment pairs (p0,p1), (p1,p2), ..."""
    return np.repeat(points, 2, axis=0)[1:-1]


def grid_lines(cx, cy, spacing, half, samples=33):
    """Grid lines x = k*spacing and y = k*spacing inside the box centred on (cx, cy), lying ON
    the curved ground. Returns (points, distance_from_centre); points come in pairs, one pair
    per segment."""
    ks_x = np.arange(np.ceil((cx - half) / spacing),
                     np.floor((cx + half) / spacing) + 1) * spacing
    ks_y = np.arange(np.ceil((cy - half) / spacing),
                     np.floor((cy + half) / spacing) + 1) * spacing
    along = np.linspace(-half, half, samples)
    segments = []
    for x in ks_x:
        ys = cy + along
        xs = np.full(samples, x)
        segments.append(_pairs(np.column_stack([xs, ys, earth.surface_z(xs, ys)])))
    for y in ks_y:
        xs = cx + along
        ys = np.full(samples, y)
        segments.append(_pairs(np.column_stack([xs, ys, earth.surface_z(xs, ys)])))
    if not segments:                       # the box is smaller than one grid cell
        return np.zeros((2, 3)), np.zeros(2)
    pos = np.vstack(segments)
    return pos, np.hypot(pos[:, 0] - cx, pos[:, 1] - cy)
