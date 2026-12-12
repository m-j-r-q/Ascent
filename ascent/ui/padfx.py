"""Launch-pad effects: steam from the water deluge and a low dust ring. Pure NumPy."""
import numpy as np

from .exhaust import ParticleSystem, _empty

STEAM_RATE = 260.0      # particles per second at full intensity
DUST_RATE = 140.0


class PadEffects:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.steam = ParticleSystem(700, seed + 10)
        self.dust = ParticleSystem(400, seed + 11)
        self.clear()

    def clear(self):
        self.steam.clear()
        self.dust.clear()
        self._steam_carry = 0.0
        self._dust_carry = 0.0

    def update(self, dt, intensity, unit, wind, floor_z, origin_xy=(0.0, 0.0)):
        """intensity 0..1: engine power times closeness to the ground. unit: the rocket's
        radius as drawn [m]; sizes and speeds scale with it."""
        dt = min(max(dt, 0.0), 0.1)
        wind = np.asarray(wind, dtype=float)
        lift = 0.5 * np.sqrt(max(unit, 1e-6) / 1.83)          # steam is slightly buoyant
        self.steam.advance(dt, drag=0.35, wind=wind, accel=[0.0, 0.0, lift],
                           floor_z=floor_z, floor_mode="stop")
        self.dust.advance(dt, drag=0.9, wind=wind, floor_z=floor_z, floor_mode="stop")
        if dt <= 0.0 or intensity <= 0.02:
            return
        v0 = np.sqrt(max(unit, 1e-6) * 1.83)
        ox, oy = origin_xy

        n = STEAM_RATE * intensity * dt + self._steam_carry
        k = int(n)
        self._steam_carry = n - k
        if k:
            ang = self.rng.uniform(0.0, 2.0 * np.pi, k)
            ring = unit * self.rng.uniform(0.5, 2.0, k)
            speed = v0 * self.rng.uniform(2.0, 9.0, k)
            pos = np.column_stack([ox + ring * np.cos(ang), oy + ring * np.sin(ang),
                                   floor_z + self.rng.uniform(0.0, 0.5 * unit, k)])
            vel = np.column_stack([speed * np.cos(ang), speed * np.sin(ang),
                                   v0 * self.rng.uniform(0.3, 2.0, k)]) + wind
            self.steam.emit(pos, vel, self.rng.uniform(5.0, 12.0, k),
                            unit * self.rng.uniform(0.6, 1.4, k))

        n = DUST_RATE * intensity * dt + self._dust_carry
        k = int(n)
        self._dust_carry = n - k
        if k:
            ang = self.rng.uniform(0.0, 2.0 * np.pi, k)
            ring = unit * self.rng.uniform(1.0, 3.0, k)
            speed = v0 * self.rng.uniform(4.0, 14.0, k)
            pos = np.column_stack([ox + ring * np.cos(ang), oy + ring * np.sin(ang),
                                   floor_z + self.rng.uniform(0.0, 0.2 * unit, k)])
            vel = np.column_stack([speed * np.cos(ang), speed * np.sin(ang), np.zeros(k)])
            self.dust.emit(pos, vel, self.rng.uniform(2.0, 5.0, k),
                           unit * self.rng.uniform(0.4, 1.0, k))

    # ---- what the renderer draws -------------------------------------------
    def steam_arrays(self):
        s = self.steam
        a = s.alive
        if not a.any():
            return _empty()
        f = s.age[a] / s.life[a]
        alpha = 0.20 * np.minimum(1.0, f * 8.0) * (1.0 - f) ** 0.8
        color = np.column_stack([np.full(f.shape, 0.93), np.full(f.shape, 0.94),
                                 np.full(f.shape, 0.96), alpha])
        return s.pos[a].copy(), color, s.size0[a] * (1.0 + 6.0 * f)

    def dust_arrays(self):
        s = self.dust
        a = s.alive
        if not a.any():
            return _empty()
        f = s.age[a] / s.life[a]
        alpha = 0.28 * np.minimum(1.0, f * 10.0) * (1.0 - f)
        color = np.column_stack([np.full(f.shape, 0.55), np.full(f.shape, 0.50),
                                 np.full(f.shape, 0.43), alpha])
        return s.pos[a].copy(), color, s.size0[a] * (1.0 + 3.0 * f)
