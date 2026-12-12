import numpy as np

from ascent.ui.explosion import Explosion


def run(e, seconds, dt=0.016):
    for _ in range(int(seconds / dt)):
        e.update(dt)


def test_explosion_throws_particles_up_and_out():
    e = Explosion()
    e.trigger([10.0, 5.0, -1.0], radius=8.0, floor_z=-1.0)
    assert e.active
    assert e.fire.alive.sum() > 100 and e.debris.alive.sum() > 50
    assert e.fire.vel[e.fire.alive][:, 2].mean() > 0.0
    assert e.fire.pos[e.fire.alive][:, 2].min() >= -1.0 - 1e-9


def test_debris_stays_above_the_ground_and_everything_eventually_fades():
    e = Explosion()
    e.trigger([0.0, 0.0, -1.0], radius=8.0, floor_z=-1.0)
    for _ in range(300):
        e.update(0.016)
        assert e.debris.pos[e.debris.alive][:, 2].min(initial=0.0) >= -1.0 - 1e-9
    run(e, 10.0)
    assert not e.active


def test_flash_and_shock_ring_are_short_lived():
    e = Explosion()
    e.trigger([0.0, 0.0, 0.0], radius=5.0, floor_z=0.0)
    r0 = e.ring_radius()
    e.update(0.1)
    assert e.ring_radius() > r0
    assert e.ring_points() is not None and e.flash_arrays()[2][0] > 1.0
    run(e, 1.5)
    assert e.ring_points() is None
    assert e.flash_arrays()[1][0, 3] == 0.0


def test_render_arrays_are_valid_before_and_during_the_explosion():
    e = Explosion()
    for arrays in (e.fire_arrays(), e.smoke_arrays(), e.debris_arrays(), e.flash_arrays()):
        assert arrays[0].shape == (1, 3)
    e.trigger([0.0, 0.0, 0.0], radius=5.0, floor_z=0.0)
    e.update(0.05)
    for pos, col, size in (e.fire_arrays(), e.smoke_arrays(), e.debris_arrays()):
        assert len(pos) == len(col) == len(size)
        assert col.min() >= 0.0 and col.max() <= 1.0 and np.all(size > 0.0)
