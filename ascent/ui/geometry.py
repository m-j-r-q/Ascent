"""Pure-NumPy helpers for the 3D view. No Qt or OpenGL here, so it can be unit-tested."""
import numpy as np

N_SIDES = 24

# Camera presets. "scale" draws the rocket larger so it is visible from far away.
CAMERA_MODES = {
    "Close follow": {"distance": 14.0, "elevation": 12.0, "azimuth": -60.0,
                     "scale": 1.0, "follow": True},
    "Wide follow": {"distance": 400.0, "elevation": 18.0, "azimuth": -60.0,
                    "scale": 20.0, "follow": True},
    "Overview (fixed)": {"distance": 4000.0, "elevation": 18.0, "azimuth": -60.0,
                         "scale": 60.0, "follow": False, "center": (0.0, 0.0, 1100.0)},
    "Earth view": {"distance": 3.0e6, "elevation": 25.0, "azimuth": -60.0,
                   "scale": 1200.0, "follow": True},
}


def _ring(x, radius, n):
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([np.full(n, x), radius * np.cos(ang), radius * np.sin(ang)])


def tube_mesh(x0, x1, radius, n=N_SIDES):
    """Cylinder along the body x-axis from x0 to x1, closed at x0."""
    verts = np.vstack([_ring(x0, radius, n), _ring(x1, radius, n), [[x0, 0.0, 0.0]]])
    centre = 2 * n
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + i])
        faces.append([j, n + j, n + i])
        faces.append([centre, j, i])
    return verts, np.array(faces, dtype=int)


def cone_mesh(x_base, x_tip, radius, n=N_SIDES):
    verts = np.vstack([_ring(x_base, radius, n), [[x_tip, 0.0, 0.0]]])
    faces = [[i, (i + 1) % n, n] for i in range(n)]
    return verts, np.array(faces, dtype=int)


def fins_mesh(x_tail, radius, root=0.55, span=0.16, sweep=0.30, count=4):
    verts, faces = [], []
    for k in range(count):
        phi = 2.0 * np.pi * k / count
        c, s = np.cos(phi), np.sin(phi)
        pts = [(x_tail + root, radius), (x_tail, radius),
               (x_tail, radius + span), (x_tail + sweep, radius + span)]
        base = len(verts)
        verts += [[x, rad * c, rad * s] for x, rad in pts]
        faces += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    return np.array(verts, dtype=float), np.array(faces, dtype=int)


def flame_mesh(radius, n=16):
    """Unit-length flame: base at x = 0, tip at x = -1 (out of the nozzle)."""
    return cone_mesh(0.0, -1.0, radius, n)


def make_rocket_geometry(params):
    """Meshes in body axes: origin at the CG, nose towards +x."""
    r = params.diameter / 2.0
    x_cg0 = params.mass_properties(params.initial_mass)[0]    # CG at launch
    x_nose = x_cg0
    x_tail = -(params.length - x_cg0)
    nose_len = min(4.0 * params.diameter, 0.3 * params.length)
    x_shoulder = x_nose - nose_len
    return {
        "body": tube_mesh(x_tail, x_shoulder, r),
        "nose": cone_mesh(x_shoulder, x_nose, r),
        "fins": fins_mesh(x_tail, r),
        "flame": flame_mesh(0.8 * r),
        "tail_x": x_tail,
    }


def pose_matrix(r, R, scale=1.0):
    """4x4 matrix taking body-frame points to the world: rotate by R, scale, move to r."""
    M = np.eye(4)
    M[:3, :3] = scale * np.asarray(R)
    M[:3, 3] = r
    return M


def flame_matrix(r, R, scale, tail_x, length):
    """Pose for the flame: stretch the unit flame to `length` metres, hang it at the nozzle."""
    B = np.eye(4)
    B[0, 3] = tail_x
    S = np.diag([length, 1.0, 1.0, 1.0])
    return pose_matrix(r, R, scale) @ B @ S


def flight_phase(snap):
    """Human-readable phase from a Simulation.snapshot() dictionary."""
    if snap.get("crashed"):
        return "Crashed"
    if snap["landed"]:
        return "Landed"
    if snap["on_pad"]:
        return "On pad"
    if snap["thrust"] > 0.0:
        return "Powered ascent"
    return "Coasting" if snap["x"][5] > 0.0 else "Descent"
