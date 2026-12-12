import numpy as np

from .. import earth
from ..quaternion import q_to_R
from .base import Block, RateGate

_EAST, _NORTH, _UP = np.eye(3)


class PitchProgram:
    """Desired pointing direction over time: elevation(t) above the LOCAL horizon, fixed
    azimuth measured from east towards north."""

    def __init__(self, times, elevations_deg, azimuth_deg=0.0):
        self.times = np.asarray(times, dtype=float)
        self.elevations_deg = np.asarray(elevations_deg, dtype=float)
        self.azimuth_deg = azimuth_deg

    @classmethod
    def hold(cls, elevation_deg, azimuth_deg=0.0):
        return cls([0.0], [elevation_deg], azimuth_deg)

    def direction(self, t, frame=None):
        """Unit vector in the launch frame. Pass the (east, north, up) frame at the rocket's
        position so the angles are measured from its local horizon; without one, the launch
        frame is used."""
        el = np.radians(np.interp(t, self.times, self.elevations_deg))
        az = np.radians(self.azimuth_deg)
        east, north, up = frame if frame is not None else (_EAST, _NORTH, _UP)
        return (np.cos(el) * np.cos(az)) * east + (np.cos(el) * np.sin(az)) * north \
            + np.sin(el) * up


class PIDAttitudeController(Block):
    """PID on the pointing error, using gyro rate for the D term.

    Output: [gimbal_pitch_cmd, gimbal_yaw_cmd] in radians.
    Roll is not controlled (a single gimballed engine has no roll authority).
    """

    def __init__(self, program, kp=0.3, ki=0.02, kd=0.08, i_limit=2.0, rate_hz=50.0):
        self.program = program
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit = i_limit
        self.gate = RateGate(rate_hz)
        self.period = 1.0 / rate_hz
        self.reset()

    def reset(self):
        self.gate.reset()
        self.integral = np.zeros(2)

    def due(self, t):
        return self.gate.ready(t)

    def update(self, t, est):
        frame = earth.local_frame(est.r)
        d_body = q_to_R(est.q).T @ self.program.direction(t, frame)
        # Small-angle error about body y and z (cross product of x-axis with d).
        e = np.array([-d_body[2], d_body[1]])
        self.integral = np.clip(self.integral + e * self.period,
                                -self.i_limit, self.i_limit)
        u = self.kp * e + self.ki * self.integral - self.kd * est.w[1:3]
        return -u      # thrust tilt acts opposite to the moment it creates
