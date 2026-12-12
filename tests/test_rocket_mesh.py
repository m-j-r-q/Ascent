import numpy as np
import pytest

from ascent.engine.falcon9 import falcon9_definition
from ascent.engine.rocket_io import default_definition
from ascent.ui.rocket_mesh import (box_mesh, build_parts, fin_mesh, loft, parse_color,
                                   section_rings)


def outward_everywhere(V, F, centre):
    for tri in F:
        a, b, c = V[tri]
        normal = np.cross(b - a, c - a)
        if np.dot(normal, (a + b + c) / 3.0 - centre) <= 0.0:
            return False
    return True


def test_loft_sides_point_outward_and_caps_point_along_the_axis():
    V, F = loft([(0.0, 1.0), (2.0, 1.0)], n=24, cap_aft=True, cap_nose=True)
    for tri in F:
        a, b, c = V[tri]
        normal = np.cross(b - a, c - a)
        xs = V[tri][:, 0]
        if np.allclose(xs, 0.0):
            assert normal[0] < 0.0                                 # aft cap faces backward
        elif np.allclose(xs, 2.0):
            assert normal[0] > 0.0                                 # nose cap faces forward
        else:
            centroid = (a + b + c) / 3.0
            assert np.dot(normal, [0.0, centroid[1], centroid[2]]) > 0.0


def test_box_and_fin_normals_point_away_from_their_centres():
    V, F = box_mesh(0.0, 2.0, 1.0, 3.0, -1.0, 1.0, 0.7)
    assert outward_everywhere(V, F, V.mean(axis=0))
    poly = [(0.0, 1.0), (1.0, 1.0), (0.7, 1.5), (0.3, 1.5)]
    V, F = fin_mesh(poly, 0.02, 1.1)
    assert outward_everywhere(V, F, V.mean(axis=0))


def test_ogive_rings_rise_in_x_and_start_at_the_tip():
    rings = section_rings(0.0, 7.6, 2.6, 0.0, "ogive")
    xs = [x for x, _ in rings]
    assert xs == sorted(xs) and rings[0] == (0.0, 2.6) and rings[-1][1] == 0.0


def test_colours_parse():
    assert parse_color("#ff0000") == (1.0, 0.0, 0.0, 1.0)
    assert parse_color("nonsense")[3] == 1.0


@pytest.mark.parametrize("make,cg", [(falcon9_definition, 40.0), (default_definition, 1.4)])
def test_parts_are_valid_and_span_the_rocket(make, cg):
    defn = make()
    parts = build_parts(defn, cg)
    assert len(parts) >= 2
    allv = np.vstack([p.vertices for p in parts])
    for p in parts:
        assert p.faces.max() < len(p.vertices) and np.isfinite(p.vertices).all()
        assert all(0.0 <= c <= 1.0 for c in p.color)
    assert allv[:, 0].max() == pytest.approx(cg, abs=1e-6)                       # nose tip
    assert allv[:, 0].min() == pytest.approx(cg - defn["length"], abs=1e-6)      # tail


def test_falcon_has_the_expected_livery_and_proportions():
    defn = falcon9_definition()
    parts = build_parts(defn, 40.0)
    colours = {tuple(round(c, 2) for c in p.color[:3]) for p in parts}
    assert len(colours) >= 5                       # white, black, soot, nozzles, legs, grid fins
    r = np.hypot(*np.vstack([p.vertices for p in parts])[:, 1:].T)
    assert r.max() == pytest.approx(2.6, abs=0.05)                  # the fairing is the widest part
    assert defn["visual"]["engines"]["count"] == 9

def test_no_triangle_has_zero_area():
    for make, cg in ((falcon9_definition, 40.0), (default_definition, 1.4)):
        for p in build_parts(make(), cg):
            a, b, c = (p.vertices[p.faces[:, i]] for i in range(3))
            area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            assert area.min() > 1e-9
