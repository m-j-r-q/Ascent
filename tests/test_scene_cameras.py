import pytest

from ascent.ui.geometry import CAMERA_MODES
from ascent.ui.scene.cameras import EARTH_VIEW_DISTANCE, camera_modes, grid_specs

LOCAL = ("Close follow", "Wide follow", "Overview (fixed)")


def test_local_presets_scale_with_the_rocket_but_keep_the_drawing_scale():
    small, big = camera_modes(2.5), camera_modes(70.0)
    for name in LOCAL:
        assert big[name]["distance"] == pytest.approx(small[name]["distance"] * 28.0)
        assert big[name]["scale"] == small[name]["scale"]


def test_earth_view_keeps_a_fixed_distance_and_draws_the_rocket_at_a_fixed_size():
    for length in (2.5, 70.0):
        m = camera_modes(length)["Earth view"]
        assert m["distance"] == EARTH_VIEW_DISTANCE and m["follow"]
        assert m["scale"] * length == pytest.approx(9.0e4)


def test_preset_names_match_the_ui_list_and_grid_specs():
    assert set(camera_modes(2.5)) == set(CAMERA_MODES) == set(grid_specs(2.5))


def test_grid_grows_more_slowly_than_the_rocket():
    small, big = grid_specs(2.5), grid_specs(70.0)
    ratio = big["Close follow"][0][0] / small["Close follow"][0][0]
    assert 1.0 < ratio < 28.0
