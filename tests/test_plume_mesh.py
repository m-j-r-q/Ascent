import numpy as np
import pytest

from ascent.engine.falcon9 import falcon9_definition
from ascent.engine.rocket_io import default_definition
from ascent.ui.plume_mesh import (SEA_LEVEL, build_plume, engine_layout, flatten_at_ground,
                                  plume_shape)


def test_falcon_layout_has_nine_nozzles_inside_the_envelope():
    lay = engine_layout(falcon9_definition())
    assert len(lay.offsets) == 9
    reach = np.linalg.norm(lay.offsets, axis=1) + lay.r_exit
    assert reach.max() == pytest.approx(lay.r_env)


def test_small_rocket_has_a_single_nozzle():
    lay = engine_layout(default_definition())
    assert len(lay.offsets) == 1 and lay.r_env == pytest.approx(lay.r_exit)


def test_plume_widens_lengthens_and_dims_with_altitude():
    lay = engine_layout(falcon9_definition())
    low, high = plume_shape(SEA_LEVEL, 1.0, lay), plume_shape(100.0, 1.0, lay)
    assert high.widest > 3.0 * low.widest
    assert high.length > 2.0 * low.length
    assert high.brightness < 0.6 * low.brightness


def test_shock_diamonds_only_appear_when_the_nozzle_is_mismatched():
    lay = engine_layout(falcon9_definition())
    assert plume_shape(SEA_LEVEL, 1.0, lay).diamonds == pytest.approx(1.0)
    assert plume_shape(lay.p_exit, 1.0, lay).diamonds == pytest.approx(0.0, abs=1e-9)
    assert plume_shape(500.0, 1.0, lay).diamonds == 0.0


def test_a_low_throttle_gives_a_shorter_dimmer_plume():
    lay = engine_layout(falcon9_definition())
    full, low = plume_shape(SEA_LEVEL, 1.0, lay), plume_shape(SEA_LEVEL, 0.2, lay)
    assert low.length < full.length and low.brightness < full.brightness


def test_faces_depend_only_on_the_layout_so_a_mesh_item_can_keep_them():
    lay = engine_layout(falcon9_definition())
    V1, F1, C1, _ = build_plume(plume_shape(SEA_LEVEL, 1.0, lay), lay)
    V2, F2, C2, _ = build_plume(plume_shape(1000.0, 0.4, lay), lay)
    assert np.array_equal(F1, F2) and V1.shape == V2.shape
    assert F1.max() < len(V1) and C1.shape == (len(V1), 4)
    assert 0.0 <= C1.min() and C1.max() <= 1.0


def test_plume_extends_behind_the_nozzle_along_minus_x():
    lay = engine_layout(default_definition())
    shape = plume_shape(SEA_LEVEL, 1.0, lay)
    V, _, _, _ = build_plume(shape, lay)
    assert V[:, 0].max() <= 1e-9
    assert V[:, 0].min() == pytest.approx(-shape.length)


def test_vertices_below_ground_are_pressed_onto_it_and_spread_out():
    V = np.array([[5.0, 0.0, 3.0], [5.0, 0.0, -2.0]])
    out = flatten_at_ground(V, [0.0, 0.0], 4.0)
    assert np.allclose(out[0], V[0])
    assert out[1, 2] == pytest.approx(0.05, abs=1e-4)
    assert out[1, 0] > 5.0
