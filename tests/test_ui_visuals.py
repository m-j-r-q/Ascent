import numpy as np
import pytest

from ascent.ui.geometry import CAMERA_MODES
from ascent.ui.visuals import (GRID_SPECS, ReferenceField, altitude_mast_segments,
                               interpolate_state, pole_segments, sky_rgb, snap)


def test_sky_darkens_with_altitude_and_reaches_black():
    heights = [0.0, 1000.0, 3000.0, 8000.0, 20000.0, 45000.0, 80000.0]
    brightness = [sum(sky_rgb(h)) for h in heights]
    assert brightness == sorted(brightness, reverse=True)
    assert sky_rgb(0.0) == (135, 190, 245)
    assert sky_rgb(120000.0) == (0, 0, 0)


def test_small_rockets_see_a_clear_change_in_the_sky():
    assert sum(sky_rgb(2600.0)) < 0.8 * sum(sky_rgb(0.0))
    assert sum(sky_rgb(2600.0, scale=4.0)) < sum(sky_rgb(2600.0))


def test_other_sky_modes_ignore_altitude():
    assert sky_rgb(50000.0, "Solid colour", (10, 20, 30)) == (10, 20, 30)
    assert sky_rgb(0.0, "Night") == sky_rgb(50000.0, "Night")


def test_reference_points_stay_in_the_box_and_stay_fixed_in_the_world():
    field = ReferenceField(count=200, seed=3)
    field.reset(np.zeros(3), 30.0)
    before = field.pos.copy()
    centre = np.array([5.0, -2.0, 1000.0])              # the rocket flew a long way
    field.update(centre)
    assert np.abs(field.pos - centre).max() <= 30.0 + 1e-9
    shift = (field.pos - before) / 60.0                 # wrapped by whole box widths only
    assert np.allclose(shift, np.round(shift))
    assert field.fade.min() >= 0.0 and field.fade.max() <= 1.0


def test_no_dots_are_drawn_close_to_the_rocket():
    field = ReferenceField(count=400, seed=1)
    field.reset(np.zeros(3), 30.0)
    dist = np.linalg.norm(field.pos, axis=1)
    assert np.all(field.fade[dist < 0.15 * 30.0] == 0.0)


def test_changing_the_box_size_redistributes_the_points():
    field = ReferenceField(count=100)
    field.update(np.zeros(3), half=300.0)
    assert field.half == 300.0
    assert np.abs(field.pos).max() <= 300.0 + 1e-9


def test_streaks_point_back_along_the_velocity():
    field = ReferenceField(count=50)
    seg = field.streaks([0.0, 0.0, 100.0], 0.05)
    assert seg.shape == (100, 3)
    assert np.allclose(seg[1::2] - seg[0::2], [0.0, 0.0, 5.0])


def test_mast_and_poles_geometry():
    mast = altitude_mast_segments(base_z=-1.2, max_alt=120000.0)
    assert mast.shape[0] % 2 == 0 and mast[:, 2].max() == 120000.0
    assert mast[0, 2] == -1.2
    poles = pole_segments(-1.0)
    assert poles.shape == (48, 3)
    assert np.allclose(poles[1::2, 2] - poles[0::2, 2], np.repeat([15.0, 40.0, 120.0], 8))


def test_snap_rounds_to_the_nearest_spacing():
    assert snap(14.9, 10.0) == 10.0
    assert snap(15.1, 10.0) == 20.0
    assert snap(-4.0, 10.0) == 0.0


def test_every_camera_mode_has_a_grid_spec():
    assert set(CAMERA_MODES) == set(GRID_SPECS)


def make_state(x, q):
    s = np.zeros(14)
    s[0] = x
    s[6:10] = q
    return s


def test_interpolation_blends_position_and_keeps_the_quaternion_unit():
    a = make_state(0.0, [1.0, 0.0, 0.0, 0.0])
    b = make_state(10.0, [np.cos(0.1), 0.0, np.sin(0.1), 0.0])
    mid = interpolate_state(a, b, 0.5)
    assert mid[0] == pytest.approx(5.0)
    assert np.linalg.norm(mid[6:10]) == pytest.approx(1.0)
    assert np.allclose(interpolate_state(a, b, 2.0), b)       # alpha is clamped to [0, 1]
    assert np.allclose(interpolate_state(a, b, -1.0), a)


def test_interpolation_takes_the_short_way_round_the_quaternion_sign():
    a = make_state(0.0, [1.0, 0.0, 0.0, 0.0])
    b = make_state(0.0, [-1.0, 0.0, 0.0, 0.0])                # the same rotation as a
    mid = interpolate_state(a, b, 0.5)
    assert np.linalg.norm(mid[6:10]) == pytest.approx(1.0)
