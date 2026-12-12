import numpy as np

from ascent.ui.padfx import PadEffects

NO_WIND = [0.0, 0.0, 0.0]


def run(p, seconds, intensity, dt=0.016, unit=2.0):
    for _ in range(int(seconds / dt)):
        p.update(dt, intensity, unit, NO_WIND, 0.0)


def test_steam_and_dust_only_appear_with_engine_power_near_the_ground():
    p = PadEffects()
    p.update(0.1, 0.0, 2.0, NO_WIND, 0.0)
    assert not p.steam.alive.any() and not p.dust.alive.any()
    run(p, 0.64, 1.0)
    assert p.steam.alive.sum() > 50 and p.dust.alive.sum() > 20


def test_pad_particles_never_go_below_the_ground():
    p = PadEffects()
    for _ in range(60):
        p.update(0.016, 1.0, 2.0, NO_WIND, 0.0)
        for system in (p.steam, p.dust):
            assert system.pos[system.alive][:, 2].min(initial=0.0) >= -1e-9


def test_dust_spreads_outward_from_the_pad_axis():
    p = PadEffects()
    run(p, 1.0, 1.0)
    radius = np.hypot(*p.dust.pos[p.dust.alive][:, :2].T)
    assert radius.mean() > 2.0


def test_everything_fades_after_the_engines_stop():
    p = PadEffects()
    run(p, 1.0, 1.0)
    for _ in range(140):                       # steam lives at most 12 s
        p.update(0.1, 0.0, 2.0, NO_WIND, 0.0)
    assert not p.steam.alive.any() and not p.dust.alive.any()


def test_render_arrays_are_valid():
    p = PadEffects()
    assert p.steam_arrays()[0].shape == (1, 3)
    run(p, 0.5, 1.0)
    for pos, col, size in (p.steam_arrays(), p.dust_arrays()):
        assert len(pos) == len(col) == len(size)
        assert 0.0 <= col.min() and col.max() <= 1.0 and np.all(size > 0.0)
