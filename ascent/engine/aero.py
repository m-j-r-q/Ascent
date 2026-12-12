"""Aerodynamic coefficients as functions of Mach number."""
import numpy as np


class AeroTable:
    """Drag coefficient, normal-force slope [1/rad] and CP position (from the nose, m)
    tabulated against Mach number, with linear interpolation. Outside the table the
    end values are held."""

    def __init__(self, mach, cd, cn_alpha, x_cp):
        self.mach = np.asarray(mach, dtype=float)
        self.cd = np.asarray(cd, dtype=float)
        self.cn_alpha = np.asarray(cn_alpha, dtype=float)
        self.x_cp = np.asarray(x_cp, dtype=float)
        n = len(self.mach)
        if n < 2 or not (len(self.cd) == len(self.cn_alpha) == len(self.x_cp) == n):
            raise ValueError("the aerodynamic table needs at least two rows, with equal "
                             "numbers of Mach, Cd, CN alpha and CP values")
        if self.mach[0] < 0.0 or np.any(np.diff(self.mach) <= 0.0):
            raise ValueError("Mach numbers must be non-negative and strictly increasing")
        if np.any(self.cd <= 0.0) or np.any(self.cn_alpha <= 0.0) or np.any(self.x_cp < 0.0):
            raise ValueError("Cd and CN alpha must be positive and CP must not be negative")

    @classmethod
    def constant(cls, cd, cn_alpha, x_cp):
        return cls([0.0, 10.0], [cd, cd], [cn_alpha, cn_alpha], [x_cp, x_cp])

    def __call__(self, mach):
        """(cd, cn_alpha, x_cp) at this Mach number."""
        return (float(np.interp(mach, self.mach, self.cd)),
                float(np.interp(mach, self.mach, self.cn_alpha)),
                float(np.interp(mach, self.mach, self.x_cp)))

    def to_dict(self):
        return {"mach": self.mach.tolist(), "cd": self.cd.tolist(),
                "cn_alpha": self.cn_alpha.tolist(), "x_cp": self.x_cp.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mach"], d["cd"], d["cn_alpha"], d["x_cp"])
