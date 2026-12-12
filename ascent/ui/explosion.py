"""Impact explosion: flash, fireball, smoke column, sparks and debris, shock ring."""
import numpy as np

from .exhaust import FIRE_B, FIRE_G, FIRE_KEYS, FIRE_R, ParticleSystem, _empty

FLASH_TIME = 0.25
RING_TIME = 1.2


class Explosion:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.fire = ParticleSystem(600, seed)
        self.smoke = ParticleSystem(400, seed + 1)
        self.debris = ParticleSystem(160, seed + 2)
        self.clear()

    def clear(self):
        for system in (self.fire, self.smoke, self.debris):
            system.clear()
        self.active = False
        self.t = 0.0
        self.radius = 1.0
        self.origin = np.zeros(3)
        self.floor_z = 0.0

    def _directions(self, n, up_bias):
        v = self.rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        v[:, 2] = np.abs(v[:, 2]) * up_bias + 0.05        # thrown up and out, not into the ground
        return v / np.linalg.norm(v, axis=1)[:, None]

    def trigger(self, origin, radius, floor_z):
        """Start an explosion of the given fireball radius [m] at origin."""
        self.clear()
        self.active = True
        self.radius = float(radius)
        self.origin = np.asarray(origin, dtype=float).copy()
        self.floor_z = float(floor_z)
        r = self.radius

        def burst(system, n, up_bias, speed_range, life_range, size_frac):
            d = self._directions(n, up_bias)
            speed = r * self.rng.uniform(*speed_range, n)
            pos = self.origin + self.rng.normal(0.0, 0.05 * r, (n, 3))
            pos[:, 2] = np.maximum(pos[:, 2], self.floor_z)
            life = self.rng.uniform(*life_range, n)
            size = size_frac * r * self.rng.uniform(0.6, 1.2, n)
            system.emit(pos, d * speed[:, None], life, size)

        burst(self.fire, 500, 0.9, (0.4, 1.6), (0.7, 1.6), 0.22)
        burst(self.smoke, 300, 1.2, (0.1, 0.4), (4.0, 8.0), 0.30)
        burst(self.debris, 120, 1.5, (0.8, 2.5), (3.0, 6.0), 0.03)

    def update(self, dt):
        if not self.active:
            return
        dt = min(max(dt, 0.0), 0.1)
        self.t += dt
        z = self.floor_z
        self.fire.advance(dt, drag=2.5, floor_z=z, floor_mode="stop")
        self.smoke.advance(dt, drag=0.5, accel=[0.0, 0.0, 0.5], floor_z=z, floor_mode="stop")
        self.debris.advance(dt, accel=[0.0, 0.0, -9.81], floor_z=z, floor_mode="stop")
        if not (self.fire.alive.any() or self.smoke.alive.any() or self.debris.alive.any()):
            self.active = False

    # ---- what the renderer draws -------------------------------------------
    def fire_arrays(self):
        s = self.fire
        a = s.alive
        if not a.any():
            return _empty()
        f = s.age[a] / s.life[a]
        color = np.column_stack([np.interp(f, FIRE_KEYS, FIRE_R),
                                 np.interp(f, FIRE_KEYS, FIRE_G),
                                 np.interp(f, FIRE_KEYS, FIRE_B),
                                 0.45 * (1.0 - f) ** 1.1])
        return s.pos[a].copy(), color, s.size0[a] * (1.0 + 1.6 * f)

    def smoke_arrays(self):
        s = self.smoke
        a = s.alive
        if not a.any():
            return _empty()
        f = s.age[a] / s.life[a]
        alpha = 0.40 * np.minimum(1.0, f * 4.0) * (1.0 - f)
        color = np.column_stack([np.full(f.shape, 0.12), np.full(f.shape, 0.12),
                                 np.full(f.shape, 0.14), alpha])
        return s.pos[a].copy(), color, s.size0[a] * (1.0 + 3.0 * f)

    def debris_arrays(self):
        s = self.debris
        a = s.alive
        if not a.any():
            return _empty()
        f = s.age[a] / s.life[a]
        heat = (1.0 - f) ** 2                          # glowing at first, then dark
        color = np.column_stack([0.15 + 0.85 * heat, 0.15 + 0.45 * heat,
                                 np.full(f.shape, 0.15), 0.9 * (1.0 - f ** 3)])
        return s.pos[a].copy(), color, s.size0[a]

    def flash_arrays(self):
        if not self.active or self.t > FLASH_TIME:
            return _empty()
        k = 1.0 - self.t / FLASH_TIME
        pos = (self.origin + np.array([0.0, 0.0, 0.3 * self.radius]))[None, :]
        return (pos, np.array([[1.0, 0.95, 0.80, 0.8 * k]]),
                np.array([self.radius * 2.5 * (0.5 + 0.5 * k)]))

    def ring_radius(self):
        return self.radius * 3.0 * (1.0 - np.exp(-self.t / 0.3))

    def ring_points(self):
        """(points, rgba) for the expanding shock ring, or None once it has faded."""
        if not self.active or self.t > RING_TIME:
            return None
        ang = np.linspace(0.0, 2.0 * np.pi, 65)
        R = self.ring_radius()
        pts = np.column_stack([self.origin[0] + R * np.cos(ang),
                               self.origin[1] + R * np.sin(ang),
                               np.full(ang.shape, self.floor_z + 0.2)])
        return pts, (1.0, 0.9, 0.7, 0.6 * (1.0 - self.t / RING_TIME))
