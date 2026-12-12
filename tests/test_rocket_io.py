import pytest

from ascent.engine.rocket import ThrustCurve
from ascent.engine.rocket_io import (default_definition, load_definition,
                                     params_from_definition, save_definition)


def make_params(defn=None):
    return params_from_definition(defn or default_definition(),
                                  ThrustCurve.constant(1200.0, 6.0), 220.0)


def test_default_rocket_is_consistent_and_stable():
    p = make_params()
    assert p.dry_mass == pytest.approx(20.0)
    x0, I0 = p.mass_properties(p.initial_mass)
    x1, I1 = p.mass_properties(p.dry_mass)
    assert x1 < x0                              # CG moves toward the nose as propellant burns
    assert I1[1, 1] < I0[1, 1]
    margin0 = (p.x_cp - x0) / p.diameter
    margin1 = (p.x_cp - x1) / p.diameter
    assert 1.0 < margin0 < margin1


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "rocket.json"
    save_definition(default_definition(), path)
    assert load_definition(path) == default_definition()


def test_missing_field_is_reported_as_value_error():
    defn = default_definition()
    del defn["grain"]
    with pytest.raises(ValueError):
        make_params(defn)


def test_component_outside_the_rocket_is_rejected():
    defn = default_definition()
    defn["components"][0]["x"] = 9.0
    with pytest.raises(ValueError):
        make_params(defn)


def test_grain_that_does_not_fit_is_rejected():
    defn = default_definition()
    defn["grain"]["x_front"] = 2.4
    with pytest.raises(ValueError):
        make_params(defn)


def test_bad_json_file_is_reported(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{ not json")
    with pytest.raises(ValueError):
        load_definition(path)

def test_default_rocket_has_a_valid_mach_table():
    p = make_params()
    cd_sub, _, cp_sub = p.aero_at(0.3)
    cd_trans, _, cp_trans = p.aero_at(1.1)
    assert cd_trans > cd_sub                    # the transonic drag rise
    assert cp_trans < cp_sub                    # the CP moves forward through Mach 1


def test_bad_aero_table_is_reported():
    defn = default_definition()
    defn["aero"]["mach"] = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    with pytest.raises(ValueError):
        make_params(defn)
