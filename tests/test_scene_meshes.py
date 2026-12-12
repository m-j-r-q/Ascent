import numpy as np
import pytest

from ascent.engine import earth
from ascent.ui.scene.meshes import earth_cap_mesh, sky_sphere_mesh, sky_vertex_colors
from ascent.ui.visuals import grid_lines


def test_cap_lies_on_the_sphere_and_faces_outward():
    V, F = earth_cap_mesh(0.2, rings=40, around=48)
    assert F.min() >= 0 and F.max() < len(V)
    centre = np.array([0.0, 0.0, -earth.R_EARTH])
    assert np.allclose(np.linalg.norm(V - centre, axis=1), earth.R_EARTH, atol=0.05)
    a, b, c = (V[F[:, i]] for i in range(3))
    outward = (a + b + c) / 3.0 - centre
    assert np.all(np.einsum("ij,ij->i", np.cross(b - a, c - a), outward) > 0.0)
    assert V[:, 2].min() == pytest.approx(-earth.R_EARTH * (1.0 - np.cos(0.2)), rel=1e-6)


def test_cap_is_dense_near_the_centre():
    V, _ = earth_cap_mesh(1.45, rings=150, around=144)
    first_ring = np.hypot(V[1:145, 0], V[1:145, 1]).max()
    assert first_ring < 1000.0                          # the first ring is within a kilometre


def test_grid_lines_lie_on_the_curved_ground_and_snap_to_multiples():
    pos, dist = grid_lines(130.0, 0.0, 100.0, 1000.0)
    assert len(pos) % 2 == 0 and len(pos) == len(dist)
    assert np.allclose(pos[:, 2], earth.surface_z(pos[:, 0], pos[:, 1]))
    assert np.any(np.isclose(pos[:, 0], 200.0))         # a line at a multiple of the spacing
    assert dist.max() <= 2 ** 0.5 * 1000.0 + 1e-6
    assert np.abs(pos[:, 0] - 130.0).max() <= 1000.0 + 1e-6     # no line beyond the box
    assert np.abs(pos[:, 1] - 0.0).max() <= 1000.0 + 1e-6


def test_the_limb_glow_appears_only_at_altitude_and_near_the_horizon():
    V, _ = sky_sphere_mesh()
    base = (135, 190, 245)
    assert np.allclose(sky_vertex_colors(V, base, 0.0), sky_vertex_colors(V, base, 2000.0))
    high = sky_vertex_colors(V, (0, 0, 0), 300e3)       # a black sky: only the glow adds colour
    assert high[:, 2].max() > 0.3
    assert np.allclose(high[V[:, 2] > 0.9, :3], 0.0)    # nothing near the zenith

def test_a_box_smaller_than_one_grid_cell_gives_a_harmless_placeholder():
    pos, dist = grid_lines(50.0, 50.0, 100.0, 10.0)
    assert pos.shape[1] == 3 and len(pos) % 2 == 0 and len(pos) == len(dist)
