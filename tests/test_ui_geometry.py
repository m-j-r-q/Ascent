import numpy as np
import pytest

from ascent.engine.quaternion import q_from_axis_angle, q_to_R
from ascent.engine.rocket import RocketParams
from ascent.ui.geometry import (flame_matrix, flight_phase, make_rocket_geometry,
                                pose_matrix)


def test_mesh_extents_match_the_rocket_dimensions():
    p = RocketParams()
    geo = make_rocket_geometry(p)
    nose_verts, _ = geo["nose"]
    body_verts, _ = geo["body"]
    assert nose_verts[:, 0].max() == pytest.approx(p.x_cg)          # nose tip
    assert body_verts[:, 0].min() == pytest.approx(-p.engine_arm)   # tail
    assert np.hypot(body_verts[:, 1], body_verts[:, 2]).max() == pytest.approx(p.diameter / 2)


def test_all_face_indices_are_valid():
    geo = make_rocket_geometry(RocketParams())
    for name in ("body", "nose", "fins", "flame"):
        verts, faces = geo[name]
        assert faces.min() >= 0 and faces.max() < len(verts)


def test_pose_matrix_rotates_scales_and_translates():
    R = q_to_R(q_from_axis_angle([0, 0, 1], np.pi / 2))
    M = pose_matrix([1.0, 2.0, 3.0], R, scale=2.0)
    assert np.allclose(M @ [1.0, 0.0, 0.0, 1.0], [1.0, 4.0, 3.0, 1.0])


def test_flame_hangs_from_the_nozzle_and_stretches_backwards():
    M = flame_matrix(np.zeros(3), np.eye(3), 1.0, tail_x=-1.1, length=2.0)
    assert np.allclose(M @ [0.0, 0.0, 0.0, 1.0], [-1.1, 0.0, 0.0, 1.0])    # base at nozzle
    assert np.allclose(M @ [-1.0, 0.0, 0.0, 1.0], [-3.1, 0.0, 0.0, 1.0])   # tip 2 m behind


def test_flight_phase_labels():
    def snap(landed=False, on_pad=False, thrust=0.0, vz=0.0, crashed=False):
        x = np.zeros(14)
        x[5] = vz
        return {"landed": landed, "on_pad": on_pad, "thrust": thrust, "x": x,
                "crashed": crashed}
    assert flight_phase(snap(landed=True, crashed=True)) == "Crashed"
    assert flight_phase(snap(landed=True)) == "Landed"
    assert flight_phase(snap(on_pad=True)) == "On pad"
    assert flight_phase(snap(thrust=500.0, vz=20.0)) == "Powered ascent"
    assert flight_phase(snap(vz=20.0)) == "Coasting"
    assert flight_phase(snap(vz=-20.0)) == "Descent"
