"""Rocket description and environment settings."""
from dataclasses import dataclass, field

import numpy as np

from .atmosphere import G0
from .massmodel import MassModel
from .aero import AeroTable


class ThrustCurve:
    """Thrust [N] as a function of time since ignition (linear interpolation)."""

    def __init__(self, times, thrusts):
        self.times = np.asarray(times, dtype=float)
        self.thrusts = np.asarray(thrusts, dtype=float)
        if len(self.times) != len(self.thrusts) or len(self.times) < 2:
            raise ValueError("need at least two (time, thrust) points")
        if np.any(np.diff(self.times) <= 0):
            raise ValueError("times must be strictly increasing")

    @classmethod
    def constant(cls, thrust, burn_time):
        return cls([0.0, burn_time], [thrust, thrust])

    def __call__(self, t):
        return float(np.interp(t, self.times, self.thrusts, left=0.0, right=0.0))

    @property
    def burn_time(self):
        return float(self.times[-1])

    @property
    def total_impulse(self):
        dt = np.diff(self.times)
        return float(np.sum(0.5 * (self.thrusts[:-1] + self.thrusts[1:]) * dt))


@dataclass
class RocketParams:
    """Rocket parameters. Defaults are illustrative placeholders, not a real vehicle.

    With a mass_model, the dry mass, CG and inertia come from its components and the
    propellant grain (and change as propellant burns). Without one, the rocket is a
    uniform cylinder with a fixed CG (x_cg).
    """
    dry_mass: float = 20.0
    isp: float = 220.0              # s, specific impulse
    thrust_curve: ThrustCurve = field(
        default_factory=lambda: ThrustCurve.constant(1200.0, 6.0))
    diameter: float = 0.15          # m
    length: float = 2.5             # m
    x_cg: float = 1.4               # m from the nose, used only without a mass_model
    x_cp: float = 1.9               # m from the nose, held fixed (simplification)
    cd: float = 0.5                 # drag coefficient, constant (no Mach effects)
    cn_alpha: float = 12.0          # normal-force slope [1/rad]
    cmq: float = 10.0               # pitch/yaw damping coefficient
    mass_model: "MassModel | None" = None
    aero_table: "AeroTable | None" = None
    prop_mass: "float | None" = None        # propellant mass [kg]; None -> impulse / (Isp g0)
    thrust_vac_gain: float = 0.0            # thrust rises by this fraction from sea level to vacuum
    isp_vac_gain: float = 0.0               # so does specific impulse
    max_accel_g: "float | None" = None      # throttle down to hold this proper acceleration
    hold_until: float = 0.0                 # s: the rocket is held down until at least this time

    def __post_init__(self):
        if self.mass_model is not None:
            self.dry_mass = self.mass_model.dry_mass

    @property
    def ref_area(self):
        return np.pi * (self.diameter / 2.0) ** 2

    @property
    def propellant_mass(self):
        if self.prop_mass is not None:
            return self.prop_mass
        return self.thrust_curve.total_impulse / (self.isp * G0)

    @property
    def initial_mass(self):
        return self.dry_mass + self.propellant_mass

    @property
    def engine_arm(self):
        """CG-to-nozzle distance with the fixed CG [m] (see mass_properties for the live value)."""
        return self.length - self.x_cg

    @property
    def cp_arm(self):
        """CG-to-CP distance with the fixed CG [m]. Positive = stable."""
        return self.x_cp - self.x_cg

    def aero_at(self, mach):
        """(cd, cn_alpha, x_cp) at this Mach number: from the table if there is one,
        otherwise the constants."""
        if self.aero_table is not None:
            return self.aero_table(mach)
        return self.cd, self.cn_alpha, self.x_cp

    def mass_properties(self, m):
        """(CG distance from the nose [m], 3x3 inertia about the CG in body axes)
        for total mass m."""
        if self.mass_model is not None:
            propellant_left = max(m - self.dry_mass, 0.0)
            return self.mass_model.properties(propellant_left, self.propellant_mass)
        r, L = self.diameter / 2.0, self.length
        Iyy = m * (3.0 * r * r + L * L) / 12.0
        return self.x_cg, np.diag([0.5 * m * r * r, Iyy, Iyy])

    def inertia(self, m):
        return self.mass_properties(m)[1]


@dataclass
class Environment:
    """Settings the user can change while the simulation runs."""
    use_isa: bool = True                 # False -> constant air density
    aero_enabled: bool = True
    wind: np.ndarray = field(default_factory=lambda: np.zeros(3))  # inertial, m/s
    rho_const: float = 1.225
    a_const: float = 340.29
