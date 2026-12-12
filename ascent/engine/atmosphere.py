"""International Standard Atmosphere (1976), valid up to ~85 km."""
from collections import namedtuple

import numpy as np

G0 = 9.80665           # m/s^2, standard gravity
R_AIR = 287.05287      # J/(kg K), specific gas constant of dry air
GAMMA = 1.4            # ratio of specific heats
R_GEOPOT = 6356766.0   # m, radius used to convert geometric -> geopotential altitude
H_MAX = 84852.0        # m (geopotential), top of the model

Atmosphere = namedtuple("Atmosphere", "T p rho a")

# (base altitude [m geopotential], base temperature [K], lapse rate [K/m])
_LAYERS = (
    (0.0,      288.15, -0.0065),
    (11000.0,  216.65,  0.0),
    (20000.0,  216.65,  0.0010),
    (32000.0,  228.65,  0.0028),
    (47000.0,  270.65,  0.0),
    (51000.0,  270.65, -0.0028),
    (71000.0,  214.65, -0.0020),
)


def _pressure(p_base, T_base, lapse, dh):
    """Pressure a height dh above the base of a layer."""
    if lapse == 0.0:
        return p_base * np.exp(-G0 * dh / (R_AIR * T_base))
    T = T_base + lapse * dh
    return p_base * (T / T_base) ** (-G0 / (R_AIR * lapse))


# Base pressure of every layer, built up from sea level.
_P_BASE = [101325.0]
for _k in range(1, len(_LAYERS)):
    _h0, _T0, _L0 = _LAYERS[_k - 1]
    _P_BASE.append(_pressure(_P_BASE[-1], _T0, _L0, _LAYERS[_k][0] - _h0))


def isa_geopotential(H):
    """Atmosphere at geopotential altitude H [m]."""
    H = min(max(H, 0.0), H_MAX)
    k = 0
    for i, layer in enumerate(_LAYERS):
        if H >= layer[0]:
            k = i
    h_b, T_b, lapse = _LAYERS[k]
    dh = H - h_b
    T = T_b + lapse * dh
    p = _pressure(_P_BASE[k], T_b, lapse, dh)
    rho = p / (R_AIR * T)
    a = float(np.sqrt(GAMMA * R_AIR * T))
    return Atmosphere(T, p, rho, a)


def isa(h):
    """Atmosphere at geometric altitude h [m] (what the simulation uses)."""
    H = R_GEOPOT * h / (R_GEOPOT + h)
    return isa_geopotential(H)
