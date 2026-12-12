"""The rocket as a single block: state, inputs (gimbal angles) -> derivatives."""
import numpy as np

from . import earth
from .atmosphere import G0
from .forces import (aero_force_moment, air_properties, ambient_pressure,
                     thrust_force_moment)
from .quaternion import q_normalize, q_to_R
from .rigidbody import rigid_body_derivative, unpack
from .rocket import Environment, RocketParams

SEA_LEVEL_PRESSURE = 101325.0


def _vacuum_fraction(p_ambient):
    """0 at sea level, 1 in vacuum."""
    return 1.0 - min(max(p_ambient / SEA_LEVEL_PRESSURE, 0.0), 1.0)


class Plant:
    def __init__(self, params=None, env=None):
        self.params = params or RocketParams()
        self.env = env or Environment()

    def thrust(self, t, m, p_ambient=SEA_LEVEL_PRESSURE):
        """Thrust [N] at time t, mass m and ambient pressure. Zero once propellant is gone."""
        p = self.params
        if m <= p.dry_mass:
            return 0.0
        T = p.thrust_curve(t) * (1.0 + p.thrust_vac_gain * _vacuum_fraction(p_ambient))
        if p.max_accel_g is not None:                 # throttle down to limit the g-load
            T = min(T, p.max_accel_g * G0 * m)
        return T

    def specific_impulse(self, p_ambient=SEA_LEVEL_PRESSURE):
        p = self.params
        return p.isp * (1.0 + p.isp_vac_gain * _vacuum_fraction(p_ambient))

    def derivatives(self, t, x, u):
        """u = [gimbal_pitch, gimbal_yaw] in radians."""
        p = self.params
        r, v, q, w, m = unpack(x)
        R = q_to_R(q_normalize(q))
        x_cg, inertia = p.mass_properties(m)        # both change as propellant burns
        engine_arm = p.length - x_cg

        h = earth.altitude(r)                       # height above the curved ground
        p_amb = ambient_pressure(h, self.env)
        T = self.thrust(t, m, p_amb)
        mdot = -T / (self.specific_impulse(p_amb) * G0)
        F_t, M_t = thrust_force_moment(T, u[0], u[1], engine_arm)

        if self.env.aero_enabled:
            rho, a_sound = air_properties(h, self.env)
            v_body = R.T @ (v - self.env.wind)
            mach = np.linalg.norm(v_body) / a_sound
            cd, cn_alpha, x_cp = p.aero_at(mach)    # coefficients change with Mach number
            F_a, M_a = aero_force_moment(v_body, w, rho, p, cp_arm=x_cp - x_cg,
                                         cd=cd, cn_alpha=cn_alpha)
        else:
            F_a, M_a = np.zeros(3), np.zeros(3)

        return rigid_body_derivative(x, F_t + F_a, M_t + M_a, inertia, mdot,
                                     earth.gravity_vector(r))

    def telemetry(self, t, x, u):
        """Readable quantities for plots and the GUI."""
        p = self.params
        r, v, q, w, m = unpack(x)
        R = q_to_R(q_normalize(q))
        h = earth.altitude(r)
        rho, a = air_properties(h, self.env)
        v_rel = v - self.env.wind
        V = float(np.linalg.norm(v_rel))
        v_body = R.T @ v_rel
        alpha = (np.degrees(np.arctan2(np.hypot(v_body[1], v_body[2]), v_body[0]))
                 if V > 1e-3 else 0.0)
        mach = V / a
        cd, _, x_cp = p.aero_at(mach)
        x_cg, inertia = p.mass_properties(m)
        p_amb = ambient_pressure(h, self.env)
        return {
            "altitude": float(h),
            "downrange": earth.ground_range(r),
            "speed": float(np.linalg.norm(v)),
            "airspeed": V,
            "mach": mach,
            "dyn_pressure": 0.5 * rho * V * V,
            "pressure": float(p_amb),
            "density": float(rho),
            "alpha_deg": float(alpha),
            "thrust": self.thrust(t, m, p_amb),
            "mass": float(m),
            # Elevation of the rocket's axis above the LOCAL horizon.
            "elevation_deg": float(np.degrees(np.arcsin(np.clip(
                np.dot(R[:, 0], earth.up(r)), -1.0, 1.0)))),
            "cg_x": float(x_cg),                                    # from the nose [m]
            "cd": float(cd),
            "x_cp": float(x_cp),                                    # from the nose [m]
            "static_margin": float((x_cp - x_cg) / p.diameter),     # calibers
            "inertia_pitch": float(inertia[1, 1]),
        }
