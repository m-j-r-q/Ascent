"""Camera presets and grid sizes, scaled to the rocket's length."""
from ..visuals import GRID_SPECS

REFERENCE_LENGTH = 2.5      # m: the small rocket the original numbers were tuned for

# Half-size of the reference-dot box as a multiple of camera distance, and streak length [s].
# None = no dots (they make no sense from 3,000 km away).
REFERENCE_BOX = {"Close follow": (2.1, 0.05), "Wide follow": (0.75, 0.4),
                 "Overview (fixed)": (0.75, 3.0), "Earth view": None}

EARTH_VIEW_DISTANCE = 3.0e6      # m: far enough to see the curvature of the Earth
EARTH_VIEW_ROCKET_SIZE = 9.0e4   # m: the rocket is drawn about this long from there


def camera_modes(length):
    L = float(length)
    return {
        "Close follow": {"distance": 2.8 * L, "elevation": 12.0, "azimuth": -60.0,
                         "scale": 1.0, "follow": True},
        "Wide follow": {"distance": 160.0 * L, "elevation": 18.0, "azimuth": -60.0,
                        "scale": 20.0, "follow": True},
        "Overview (fixed)": {"distance": 1600.0 * L, "elevation": 18.0, "azimuth": -60.0,
                             "scale": 60.0, "follow": False,
                             "center": (0.0, 0.0, 440.0 * L)},
        "Earth view": {"distance": EARTH_VIEW_DISTANCE, "elevation": 25.0, "azimuth": -60.0,
                       "scale": EARTH_VIEW_ROCKET_SIZE / L, "follow": True},
    }


def grid_specs(length):
    """GRID_SPECS grown with the rocket (more slowly than linearly)."""
    k = (float(length) / REFERENCE_LENGTH) ** 0.6
    return {name: tuple((spacing * k, half * k) for spacing, half in layers)
            for name, layers in GRID_SPECS.items()}
