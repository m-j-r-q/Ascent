import numpy as np

from ascent.ui.exhaust import Plume

ARGS = dict(nozzle=np.zeros(3), back_dir=np.array([0.0, 0.0, -1.0]),
            rocket_vel=np.zeros(3), scale=1.0, wind=np.zeros(3), floor_z=-1e9)


def run(plume, seconds, thrust_frac, dt=0.016):
    for _ in range(int(seconds / dt)):
        plume.update(dt, thrust_frac=thrust_frac, **ARGS)


def test_no_particles_without_thrust():
    p = Plume()
    run(p, 1.0, 0.0)
    assert not p.fire.alive.any() and not p.smoke.alive.any()


def test_particles_appear_with_thrust_and_stay_within_capacity():
    p = Plume()
    run(p, 1.0, 1.0)
    assert 0 < p.fire.alive.sum() <= p.fire.cap
    assert 0 < p.smoke.alive.sum() <= p.smoke.cap


def test_flame_leaves_along_the_exhaust_direction():
    p = Plume()
    run(p, 0.5, 1.0)
    assert p.fire.vel[p.fire.alive][:, 2].mean() < 0.0      # exhaust points down


def test_particles_expire_after_thrust_stops():
    p = Plume()
    run(p, 1.0, 1.0)
    run(p, 1.0, 0.0)                    # flame lives at most ~0.22 s
    assert not p.fire.alive.any()
    run(p, 5.0, 0.0)                    # smoke lives at most 4 s
    assert not p.smoke.alive.any()


def test_ground_stops_particles_from_going_below_the_floor():
    p = Plume()
    args = dict(ARGS, floor_z=-1.0)
    for _ in range(60):
        p.update(0.016, thrust_frac=1.0, **args)
    assert p.fire.pos[p.fire.alive][:, 2].min() >= -1.0 - 1e-9


def test_render_arrays_are_valid_even_when_empty():
    p = Plume()
    pos, col, size = p.fire_arrays()
    assert pos.shape == (1, 3) and col.shape == (1, 4) and size.shape == (1,)
    run(p, 0.5, 1.0)
    for pos, col, size in (p.fire_arrays(), p.smoke_arrays()):
        assert len(pos) == len(col) == len(size)
        assert col.min() >= 0.0 and col.max() <= 1.0
        assert np.all(size > 0.0)

def test_plume_never_leads_the_nozzle_while_the_rocket_climbs():
    p = Plume()
    dt, v_up = 0.016, 100.0
    for frame in range(1, 80):
        nozzle = np.array([0.0, 0.0, 50.0 + v_up * dt * frame])
        p.update(dt, nozzle=nozzle, back_dir=np.array([0.0, 0.0, -1.0]),
                 rocket_vel=np.array([0.0, 0.0, v_up]), thrust_frac=1.0, scale=1.0,
                 wind=np.zeros(3), floor_z=-1e9)
        for system in (p.fire, p.smoke):
            assert system.pos[system.alive][:, 2].max() <= nozzle[2] + 1e-9


def test_smoke_is_left_behind_in_the_air():
    p = Plume()
    dt, v_up = 0.016, 100.0
    for frame in range(1, 60):
        nozzle = np.array([0.0, 0.0, 50.0 + v_up * dt * frame])
        p.update(dt, nozzle=nozzle, back_dir=np.array([0.0, 0.0, -1.0]),
                 rocket_vel=np.array([0.0, 0.0, v_up]), thrust_frac=1.0, scale=1.0,
                 wind=np.zeros(3), floor_z=-1e9)
    # The oldest smoke has fallen far behind the rocket instead of travelling with it.
    assert p.smoke.pos[p.smoke.alive][:, 2].min() < nozzle[2] - 30.0
