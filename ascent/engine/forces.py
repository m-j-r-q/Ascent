"""Gravity, thrust and aerodynamic forces. Body frame: x forward, y, z right-handed."""
import numpy as np

from .atmosphere import G0, isa

R_GRAV = 6371000.0   # m, mean Earth radius for the gravity model


def gravity_accel(h):
    h = max(h, 0.0)
    return G0 * (R_GRAV / (R_GRAV + h)) ** 2


def air_properties(h, env):
    """(density, speed of sound) at altitude h for the chosen atmosphere model."""
    if env.use_isa:
        atm = isa(h)
        return atm.rho, atm.a
    return env.rho_const, env.a_const


def thrust_force_moment(T, gimbal_pitch, gimbal_yaw, engine_arm):
    """Thrust force and moment about the CG, both in the body frame.

    The thrust direction is the body x-axis rotated by gimbal_pitch about y,
    then by gimbal_yaw about z. The nozzle sits engine_arm behind the CG.
    """
    d = np.array([
        np.cos(gimbal_pitch) * np.cos(gimbal_yaw),
        np.cos(gimbal_pitch) * np.sin(gimbal_yaw),
        -np.sin(gimbal_pitch),
    ])
    F = T * d
    r = np.array([-engine_arm, 0.0, 0.0])
    return F, np.cross(r, F)


def aero_force_moment(v_body, omega_body, rho, params, cp_arm=None, cd=None, cn_alpha=None):
    """Aerodynamic force and moment about the CG, in the body frame.

    v_body: velocity of the rocket relative to the air, in body axes.
    cp_arm: CG-to-CP distance [m]; cd and cn_alpha: coefficients at the current Mach number.
    Each defaults to the constant value stored in params.
    """
    cp_arm = params.cp_arm if cp_arm is None else cp_arm
    cd = params.cd if cd is None else cd
    cn_alpha = params.cn_alpha if cn_alpha is None else cn_alpha
    V = np.linalg.norm(v_body)
    if V < 1e-3:
        return np.zeros(3), np.zeros(3)
    qbar = 0.5 * rho * V * V
    S = params.ref_area
    lateral = np.array([0.0, v_body[1], v_body[2]])
    F = -qbar * S * (cd * v_body + cn_alpha * lateral) / V
    r_cp = np.array([-cp_arm, 0.0, 0.0])
    M = np.cross(r_cp, F)
    damp = -params.cmq * qbar * S * params.length ** 2 / (2.0 * max(V, 1.0))
    M = M + damp * np.array([0.0, omega_body[1], omega_body[2]])
    return F, M


def ambient_pressure(h, env):
    """Air pressure [Pa] at altitude h for the chosen atmosphere model."""
    return isa(h).p if env.use_isa else 101325.0
