from collections import deque

import numpy as np

from .base import Block


class GimbalActuator(Block):
    """Two gimbal axes: dead time -> angle limit -> first-order lag -> rate limit."""

    def __init__(self, limit_deg=8.0, rate_limit_deg_s=60.0, tau=0.05, delay=0.0):
        self.limit = np.radians(limit_deg)
        self.rate_limit = np.radians(rate_limit_deg_s)
        self.tau = tau
        self.delay = delay                      # s, pure command latency
        self.reset()

    def reset(self):
        self.angles = np.zeros(2)
        self._queue = deque()

    def step(self, cmd, h):
        n = int(round(self.delay / h))          # dead time in whole physics steps
        self._queue.append(np.array(cmd, dtype=float))
        while len(self._queue) > n + 1:
            self._queue.popleft()
        if len(self._queue) == n + 1:
            delayed = self._queue.popleft()
        else:
            delayed = np.zeros(2)               # nothing has arrived yet
        target = np.clip(delayed, -self.limit, self.limit)
        delta = (target - self.angles) * (1.0 - np.exp(-h / self.tau))
        max_delta = self.rate_limit * h
        self.angles = self.angles + np.clip(delta, -max_delta, max_delta)
        return self.angles.copy()
