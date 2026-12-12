import numpy as np
import pytest

from ascent.engine.thrust_io import parse_csv, parse_rasp

RASP = """\
; test motor
F50T 29 98 4-6-9 0.0336 0.0898 AeroTech
   0.013 73.7
   0.500 60.0
   1.500 40.0
   2.000  0.0
;
"""


def test_rasp_header_and_curve():
    m = parse_rasp(RASP)
    t = np.array([0.0, 0.013, 0.5, 1.5, 2.0])
    T = np.array([0.0, 73.7, 60.0, 40.0, 0.0])
    assert m.name == "F50T"
    assert m.propellant_mass == pytest.approx(0.0336)
    assert m.total_mass == pytest.approx(0.0898)
    assert m.curve(0.0) == pytest.approx(0.0)              # ignition ramp added at t = 0
    assert m.curve(0.013) == pytest.approx(73.7)
    assert m.burn_time == pytest.approx(2.0)
    assert m.peak_thrust == pytest.approx(73.7)
    assert m.total_impulse == pytest.approx(np.sum(0.5 * (T[:-1] + T[1:]) * np.diff(t)))
    assert m.effective_isp() == pytest.approx(m.total_impulse / (0.0336 * 9.80665))


def test_rasp_in_grams_is_detected_and_converted():
    text = "D12 24 70 0,3,5 12.0 25.8 Estes\n0.0 0.0\n0.5 14.0\n1.0 0.0\n;\n"
    m = parse_rasp(text)
    assert m.propellant_mass == pytest.approx(0.012)
    assert m.total_mass == pytest.approx(0.0258)


def test_rasp_stops_at_the_end_of_the_first_motor():
    text = RASP + "G64 29 124 0 0.063 0.151 AeroTech\n0.0 0.0\n1.0 50.0\n2.0 0.0\n;\n"
    assert parse_rasp(text).name == "F50T"


def test_csv_with_header_row():
    m = parse_csv("time,thrust\n0,0\n0.1,50\n1.0,50\n1.1,0\n", name="mine")
    assert m.name == "mine"
    assert m.burn_time == pytest.approx(1.1)
    assert m.peak_thrust == pytest.approx(50.0)
    assert m.propellant_mass is None and m.effective_isp() is None


def test_bad_files_raise_value_error():
    with pytest.raises(ValueError):
        parse_rasp("; nothing here\n")
    with pytest.raises(ValueError):
        parse_rasp("X 1 2 0 0.1 0.2 M\n0.0 abc\n")
    with pytest.raises(ValueError):
        parse_csv("0,0\n")
