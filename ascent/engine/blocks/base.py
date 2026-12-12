from abc import ABC, abstractmethod


class RateGate:
    """Lets a block run at its own rate inside a faster simulation loop."""

    def __init__(self, rate_hz):
        self.period = 1.0 / rate_hz
        self.reset()

    def reset(self):
        self.next_time = 0.0

    def ready(self, t):
        """True once per period. Call exactly once per physics step."""
        if t + 1e-9 >= self.next_time:
            self.next_time += self.period
            if self.next_time <= t:        # fell behind: do not try to catch up
                self.next_time = t + self.period
            return True
        return False


class Block(ABC):
    """Common interface: every block can return to its initial condition."""

    @abstractmethod
    def reset(self):
        ...
