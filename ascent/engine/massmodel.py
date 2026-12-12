"""Mass, centre of gravity and inertia from components and propellant tanks.

All positions are distances from the nose tip along the rocket axis [m].
"""
from dataclasses import dataclass

import numpy as np

SHAPES = ("point", "solid", "shell")
BURNS = ("radial", "end", "drain")


@dataclass
class Component:
    name: str
    mass: float
    x: float                  # position of the component's centre from the nose [m]
    shape: str = "point"      # "point" mass, "solid" cylinder, or thin "shell" tube
    length: float = 0.0
    radius: float = 0.0

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError(f"{self.name}: shape must be one of {SHAPES}")
        if self.mass < 0.0 or self.length < 0.0 or self.radius < 0.0:
            raise ValueError(f"{self.name}: mass, length and radius cannot be negative")

    def own_inertia(self):
        """(Ixx, Iyy) about the component's own centre; Ixx is about the rocket axis."""
        m, L, r = self.mass, self.length, self.radius
        if self.shape == "solid":
            return 0.5 * m * r * r, m * (3.0 * r * r + L * L) / 12.0
        if self.shape == "shell":
            return m * r * r, m * (6.0 * r * r + L * L) / 12.0
        return 0.0, 0.0


@dataclass
class Grain:
    """A propellant store. burn: 'radial' (solid grain, core widens), 'end' (burns from the
    aft end forward) or 'drain' (liquid pressed to the aft end of its tank by acceleration).
    share is this tank's fraction of the total propellant."""
    x_front: float              # forward end [m]
    length: float
    outer_radius: float
    inner_radius: float = 0.0
    burn: str = "radial"
    share: float = 1.0

    def __post_init__(self):
        if self.burn not in BURNS:
            raise ValueError(f"grain burn must be one of {BURNS}")
        if self.length <= 0.0 or self.outer_radius <= 0.0:
            raise ValueError("grain length and outer radius must be positive")
        if not 0.0 <= self.inner_radius < self.outer_radius:
            raise ValueError("grain inner radius must be between 0 and the outer radius")
        if self.share <= 0.0:
            raise ValueError("a tank's share of the propellant must be positive")

    def remaining(self, mass, fraction):
        """(centre position, Ixx, Iyy about its own centre) for `mass` kg left,
        which is `fraction` of the original."""
        ro2 = self.outer_radius ** 2
        ri02 = self.inner_radius ** 2
        if self.burn == "radial":
            length = self.length
            ri2 = max(ro2 - fraction * (ro2 - ri02), 0.0)
            centre = self.x_front + length / 2.0
        else:                                     # "end" and "drain" both shorten the column
            length = self.length * fraction
            ri2 = ri02
            if self.burn == "end":
                centre = self.x_front + length / 2.0                       # forward part stays
            else:
                centre = self.x_front + self.length - length / 2.0         # aft part stays
        Ixx = 0.5 * mass * (ro2 + ri2)
        Iyy = mass * (3.0 * (ro2 + ri2) + length * length) / 12.0
        return centre, Ixx, Iyy


class MassModel:
    def __init__(self, components, grains):
        if not components:
            raise ValueError("the rocket needs at least one component")
        self.components = list(components)
        self.grains = [grains] if isinstance(grains, Grain) else list(grains)
        if not self.grains:
            raise ValueError("the rocket needs at least one propellant store")
        self.grain = self.grains[0]               # kept for older code
        shares = np.array([g.share for g in self.grains], dtype=float)
        self._shares = shares / shares.sum()
        self._m = np.array([c.mass for c in self.components], dtype=float)
        self._x = np.array([c.x for c in self.components], dtype=float)
        own = np.array([c.own_inertia() for c in self.components], dtype=float)
        self._ixx = own[:, 0].sum()
        self._iyy = own[:, 1]
        if self._m.sum() <= 0.0:
            raise ValueError("total dry mass must be positive")

    @property
    def dry_mass(self):
        return float(self._m.sum())

    def properties(self, prop_mass, prop_mass0):
        """(CG position from the nose [m], 3x3 inertia about the CG in body axes)
        with prop_mass kg of propellant left out of prop_mass0 at launch."""
        masses, pos, iyy, ixx = self._m, self._x, self._iyy, self._ixx
        if prop_mass > 0.0 and prop_mass0 > 0.0:
            frac = min(prop_mass / prop_mass0, 1.0)
            for grain, share in zip(self.grains, self._shares):
                m = prop_mass * share
                xc, gxx, gyy = grain.remaining(m, frac)
                masses = np.append(masses, m)
                pos = np.append(pos, xc)
                iyy = np.append(iyy, gyy)
                ixx = ixx + gxx
        total = masses.sum()
        x_cg = (masses * pos).sum() / total
        Iyy = (iyy + masses * (pos - x_cg) ** 2).sum()      # parallel-axis theorem
        return float(x_cg), np.diag([ixx, Iyy, Iyy])
