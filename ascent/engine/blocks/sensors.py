from dataclasses import dataclass

import numpy as np

from ..quaternion import q_mul, q_normalize
from ..rigidbody import unpack
from ..earth import altitude
from .base import Block, RateGate


@dataclass
class Measurements:
    q: np.ndarray          # attitude from an AHRS-style sensor, [w, x, y, z]
    gyro: np.ndarray       # body rates [rad/s]
    gps_pos: np.ndarray    # inertial position [m]
    gps_vel: np.ndarray    # inertial velocity [m/s]
    baro_alt: float        # barometric altitude [m]


class SensorSuite(Block):
    """Noisy sensors, each sampled at its own rate and held between samples."""

    def __init__(self, seed=0, noise_enabled=True,
                 gyro_rate=100.0, att_rate=100.0, gps_rate=10.0, baro_rate=25.0,
                 gyro_sigma=0.005, gyro_bias=(0.002, -0.001, 0.0015),
                 att_sigma=0.004, gps_pos_sigma=1.5, gps_vel_sigma=0.1,
                 baro_sigma=2.0):
        self.seed = seed
        self.noise_enabled = noise_enabled          # toggle live from the GUI
        self.gyro_sigma = gyro_sigma
        self.gyro_bias = np.array(gyro_bias, dtype=float)
        self.att_sigma = att_sigma
        self.gps_pos_sigma = gps_pos_sigma
        self.gps_vel_sigma = gps_vel_sigma
        self.baro_sigma = baro_sigma
        self._gyro_gate = RateGate(gyro_rate)
        self._att_gate = RateGate(att_rate)
        self._gps_gate = RateGate(gps_rate)
        self._baro_gate = RateGate(baro_rate)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        for gate in (self._gyro_gate, self._att_gate, self._gps_gate, self._baro_gate):
            gate.reset()
        self._q = None
        self._gyro = None
        self._gps_pos = None
        self._gps_vel = None
        self._baro = None

    def _noise(self, sigma, n):
        if not self.noise_enabled:
            return np.zeros(n)
        return self.rng.normal(0.0, sigma, n)

    def update(self, t, x):
        """Sample the sensors that are due at time t; return the latest values."""
        r, v, q, w, m = unpack(x)
        bias = self.gyro_bias if self.noise_enabled else 0.0
        if self._gyro_gate.ready(t):
            self._gyro = w + bias + self._noise(self.gyro_sigma, 3)
        if self._att_gate.ready(t):
            n = self._noise(self.att_sigma, 3)        # small random rotation
            self._q = q_mul(q, q_normalize(np.array([1.0, *(0.5 * n)])))
        if self._gps_gate.ready(t):
            self._gps_pos = r + self._noise(self.gps_pos_sigma, 3)
            self._gps_vel = v + self._noise(self.gps_vel_sigma, 3)
        if self._baro_gate.ready(t):
            self._baro = float(altitude(r) + self._noise(self.baro_sigma, 1)[0])
        return Measurements(q=self._q.copy(), gyro=self._gyro.copy(),
                            gps_pos=self._gps_pos.copy(), gps_vel=self._gps_vel.copy(),
                            baro_alt=self._baro)
