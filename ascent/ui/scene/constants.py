"""Shared scene constants."""
import numpy as np

EARTH_RADIUS = 6_371_000.0
GROUND_Z_OFFSET = -0.05
MAX_GROUND_EXTENT = 2.0e6        # m; keeps the curved ground patch well inside the Earth
MAX_TRAIL_POINTS = 20000

# World-space direction toward the sun. Change these values to reposition the sun.
SUN_DIRECTION = np.array([-0.45, -0.55, 0.20], dtype=float)
SUN_DIRECTION /= np.linalg.norm(SUN_DIRECTION)

SUN_GLOW_SIZE = 400.0
SUN_GLOW_TEXTURE_SIZE = 356
SUN_COLOR = (1.0, 0.88, 0.68, 1.0)
SUN_SIZE = 24.0
