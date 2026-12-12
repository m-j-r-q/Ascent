from dataclasses import dataclass

import numpy as np

from .base import Block


@dataclass
class Estimate:
    r: np.ndarray
    v: np.ndarray
    q: np.ndarray
    w: np.ndarray


class PassThroughEstimator(Block):
    """Trusts the sensors directly. A Kalman filter will replace this class
    and keep the same interface: update(measurements) -> Estimate."""

    def reset(self):
        pass

    def update(self, meas):
        return Estimate(r=meas.gps_pos.copy(), v=meas.gps_vel.copy(),
                        q=meas.q.copy(), w=meas.gyro.copy())
