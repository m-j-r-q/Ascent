"""Particle systems and the engine exhaust plume. No Qt or OpenGL here."""
import numpy as np

FIRE_KEYS = np.array([0.0, 0.12, 0.45, 1.0])        # colour ramp over particle age
FIRE_R = np.array([1.00, 1.00, 1.00, 0.45])
FIRE_G = np.array([1.00, 0.85, 0.45, 0.08])
FIRE_B = np.array([0.85, 0.35, 0.05, 0.00])

FIRE_RATE = 700.0  # particles per second at full thrust
SMOKE_RATE = 250.0
V_EX = 12.0            # exhaust speed relative to the rocket, display m/s per unit scale


class ParticleSystem:
    def __init__(self, capacity, seed=0):
        self.cap = capacity
        self.rng = np.random.default_rng(seed)
        self.clear()

    def clear(self):
        n = self.cap
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 3))
        self.age = np.zeros(n)
        self.life = np.ones(n)
        self.size0 = np.ones(n)
        self.alive = np.zeros(n, dtype=bool)

    def emit(self, pos, vel, life, size0, age0=None):
        free = np.flatnonzero(~self.alive)
        k = min(len(free), len(life))
        if k == 0:
            return
        idx = free[:k]
        self.pos[idx] = pos[:k]
        self.vel[idx] = vel[:k]
        self.age[idx] = 0.0 if age0 is None else age0[:k]
        self.life[idx] = life[:k]
        self.size0[idx] = size0[:k]
        self.alive[idx] = True

    def advance(self, dt, drag=0.0, wind=None, floor_z=None, floor_center=None,
                accel=None, floor_mode="splash"):
        """Move the live particles by dt. floor_mode: 'splash' slides them outward along
        the ground, 'stop' lets them skid to a halt. Nothing ever bounces upward."""
        a = self.alive
        if not a.any():
            return
        if accel is not None:
            self.vel[a] += np.asarray(accel, dtype=float) * dt
        if drag > 0.0 and dt > 0.0:             # air slowly takes over the particle's velocity
            w = np.zeros(3) if wind is None else np.asarray(wind, dtype=float)
            self.vel[a] = w + (self.vel[a] - w) * np.exp(-drag * dt)
        self.pos[a] += self.vel[a] * dt
        self.age[a] += dt
        if floor_z is not None:
            hit = a & (self.pos[:, 2] < floor_z)
            if floor_mode == "stop":
                self.pos[hit, 2] = floor_z
                self.vel[hit] *= np.array([0.2, 0.2, 0.0])
            else:
                self._splash(hit, floor_z, floor_center)
        self.alive &= self.age < self.life

    def _splash(self, hit, floor_z, center):
        if not hit.any():
            return
        down_speed = np.abs(self.vel[hit, 2])
        rel = self.pos[hit, :2] - (np.zeros(2) if center is None else np.asarray(center))
        norm = np.linalg.norm(rel, axis=1)
        direction = np.empty_like(rel)
        ok = norm > 1e-6
        direction[ok] = rel[ok] / norm[ok, None]
        n_bad = int((~ok).sum())
        if n_bad:
            ang = self.rng.uniform(0.0, 2.0 * np.pi, n_bad)
            direction[~ok] = np.column_stack([np.cos(ang), np.sin(ang)])
        self.vel[hit, :2] = 0.5 * self.vel[hit, :2] + 0.6 * down_speed[:, None] * direction
        self.vel[hit, 2] = 0.0
        self.pos[hit, 2] = floor_z


def _perpendicular_axes(d):
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _empty():
    """One invisible particle, so a GL item never gets an empty array."""
    return np.zeros((1, 3)), np.array([[0.0, 0.0, 0.0, 0.0]]), np.array([0.01])


class Plume:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.fire = ParticleSystem(500, seed)
        self.smoke = ParticleSystem(700, seed + 1)
        self.gain = 1.0                 # plume density multiplier (Appearance tab)
        self.smoke_alpha = 1.0        
        self.smoke_enabled = True
        self.clear()

    def clear(self):
        self.fire.clear()
        self.smoke.clear()
        self._fire_carry = 0.0
        self._smoke_carry = 0.0

    # ---- emission: every particle is born at a random moment inside the frame ----------
    def _emit_fire(self, k, nozzle, d, v_rocket, frac, scale, dt):
        e1, e2 = _perpendicular_axes(d)
        t_born = self.rng.uniform(0.0, 1.0, k) * dt          # how long ago it was born
        speed = V_EX * scale * self.rng.uniform(0.75, 1.25, k)
        spread = self.rng.normal(0.0, 0.10, (k, 2)) * speed[:, None]
        rel_vel = d * speed[:, None] + e1 * spread[:, :1] + e2 * spread[:, 1:]
        off = self.rng.normal(0.0, 0.02 * scale, (k, 2))
        # Position follows the velocity RELATIVE to the rocket, so it can never lead the nozzle.
        pos = nozzle + e1 * off[:, :1] + e2 * off[:, 1:] + rel_vel * t_born[:, None]
        life = self.rng.uniform(0.10, 0.22, k) * (0.6 + 0.4 * frac)
        size = 0.16 * scale * self.rng.uniform(0.7, 1.3, k)
        self.fire.emit(pos, v_rocket + rel_vel, life, size, age0=t_born)

    def _emit_smoke(self, k, nozzle, d, v_rocket, wind, scale, dt):
        e1, e2 = _perpendicular_axes(d)
        t_born = self.rng.uniform(0.0, 1.0, k) * dt
        speed = 0.6 * scale * self.rng.uniform(0.0, 1.0, k)
        noise = self.rng.normal(0.0, 0.35 * scale, (k, 2))
        vel = wind + d * speed[:, None] + e1 * noise[:, :1] + e2 * noise[:, 1:]
        # Smoke is left behind in the air: it starts at rest in the air, not moving with the rocket.
        pos = nozzle + d * 0.4 * scale + (vel - v_rocket) * t_born[:, None]
        life = self.rng.uniform(2.5, 4.0, k)
        size = 0.18 * scale * self.rng.uniform(0.8, 1.2, k)
        self.smoke.emit(pos, vel, life, size, age0=t_born)

    def update(self, dt, nozzle, back_dir, rocket_vel, thrust_frac, scale, wind, floor_z,
               density_ratio=1.0):
        """Advance by dt simulated seconds. back_dir points from the nozzle away from the rocket.
        density_ratio = air density / sea-level density: thin air makes thin smoke."""
        density_ratio = float(np.clip(density_ratio, 0.0, 1.0))
        self.smoke_alpha = density_ratio ** 0.5
        dt = min(max(dt, 0.0), 0.1)
        d = np.asarray(back_dir, dtype=float)
        d = d / np.linalg.norm(d)
        nozzle = np.asarray(nozzle, dtype=float)
        v_rocket = np.asarray(rocket_vel, dtype=float)
        wind = np.asarray(wind, dtype=float)
        centre = nozzle[:2]

        self.fire.advance(dt, floor_z=floor_z, floor_center=centre)
        self.smoke.advance(dt, drag=0.4, wind=wind, floor_z=floor_z, floor_center=centre)

        if dt > 0.0 and thrust_frac > 0.01:
            n = FIRE_RATE * self.gain * thrust_frac * dt + self._fire_carry
            k = int(n)
            self._fire_carry = n - k
            if k:
                self._emit_fire(k, nozzle, d, v_rocket, thrust_frac, scale, dt)
            if self.smoke_enabled:
                n = (SMOKE_RATE * self.gain * thrust_frac * dt * density_ratio ** 0.7
                     + self._smoke_carry)
                k = int(n)
                self._smoke_carry = n - k
                if k:
                    self._emit_smoke(k, nozzle, d, v_rocket, wind, scale, dt)
            self.fire.advance(0.0, floor_z=floor_z, floor_center=centre)
            self.smoke.advance(0.0, floor_z=floor_z, floor_center=centre)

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
                                 0.40 * (1.0 - f) ** 1.3])
        return s.pos[a].copy(), color, s.size0[a] * (1.0 - 0.5 * f)

    def smoke_arrays(self):
        s = self.smoke
        a = s.alive
        if not a.any():
            return _empty()
        f = s.age[a] / s.life[a]
        alpha = 0.22 * np.minimum(1.0, f * 6.0) * (1.0 - f) * self.smoke_alpha
        color = np.column_stack([np.full(f.shape, 0.55), np.full(f.shape, 0.55),
                                 np.full(f.shape, 0.58), alpha])
        return s.pos[a].copy(), color, s.size0[a] * (1.0 + 4.0 * f)