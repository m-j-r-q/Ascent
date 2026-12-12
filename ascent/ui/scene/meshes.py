"""Mesh generators for the sky, ground, shadow and sun glow (moved unchanged from scene3d.py)."""
from math import ceil, pi, sqrt

import numpy as np

from .constants import EARTH_RADIUS, SUN_GLOW_TEXTURE_SIZE


def make_sun_glow_image(size=SUN_GLOW_TEXTURE_SIZE):
    """Create a bright, boundary-free solar disc and atmospheric bloom."""

    axis = np.linspace(-1.0, 1.0, int(size), dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)

    radius = np.sqrt(xx * xx + yy * yy)

    # Bright solar core.
    core = np.exp(-((radius / 0.205) ** 4))

    # Gradual transition around the core.
    inner_halo = np.exp(-((radius / 0.48) ** 2))

    # Broad atmospheric glow.
    outer_halo = np.exp(-((radius / 0.92) ** 2))

    # Combine the three components into one continuous gradient.
    alpha = (
        0.96 * core
        + 0.34 * inner_halo
        + 0.13 * outer_halo
    )

    # Smoothly fade the glow into the sky.
    alpha *= np.clip(
        1.0 - (radius / 1.42) ** 2,
        0.0,
        1.0
    ) ** 1.4

    # Near-white centre transitioning to warm yellow/orange.
    warmth = np.clip(radius / 0.95, 0.0, 1.0)

    red = np.full_like(radius, 255.0)
    green = 255.0 - 105.0 * warmth
    blue = 238.0 - 205.0 * warmth

    image = np.empty((int(size), int(size), 4), dtype=np.uint8)

    image[..., 0] = np.clip(red, 0, 255).astype(np.uint8)
    image[..., 1] = np.clip(green, 0, 255).astype(np.uint8)
    image[..., 2] = np.clip(blue, 0, 255).astype(np.uint8)
    image[..., 3] = np.clip(
        alpha * 255.0, 0.0, 255.0
    ).astype(np.uint8)

    return image


def curved_ground_mesh(extent, earth_radius=EARTH_RADIUS):
    """Create a triangulated circular patch of a sphere tangent to the launch plane.

    ``extent`` is the patch radius in the local horizontal (x-y) plane. The
    launch point is at (0, 0, 0); the spherical surface falls below that tangent
    plane with increasing horizontal distance.
    """
    extent = float(extent)
    if extent <= 0.0 or extent >= earth_radius:
        raise ValueError("Ground extent must be positive and smaller than Earth radius")

    # Keep the mesh reasonably smooth in close view without making overview
    # meshes unnecessarily expensive. A circular patch is used to avoid the
    # square silhouette of the previous four-vertex ground plane.
    radial_segments = int(np.clip(ceil(extent / 25.0), 96, 256))
    angular_segments = int(np.clip(ceil(2.0 * pi * extent / 50.0), 192, 512))

    radii = np.concatenate(([0.0], np.geomspace(max(1.0, extent / 4.0e4), extent,
                                                radial_segments)))
    angles = np.linspace(0.0, 2.0 * pi, angular_segments, endpoint=False)
    rr, aa = np.meshgrid(radii, angles, indexing="ij")

    x = rr * np.cos(aa)
    y = rr * np.sin(aa)
    # Exact spherical sag relative to the tangent plane at the launch point.
    z = np.sqrt(earth_radius * earth_radius - rr * rr) - earth_radius
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))

    faces = []
    for i in range(radial_segments):
        inner = i * angular_segments
        outer = (i + 1) * angular_segments
        for j in range(angular_segments):
            j_next = (j + 1) % angular_segments
            a = inner + j
            b = inner + j_next
            c = outer + j
            d = outer + j_next
            # Counter-clockwise winding as viewed from above (+z).
            faces.append((a, c, b))
            faces.append((b, c, d))

    return vertices, np.asarray(faces, dtype=np.int32), float(
        earth_radius - sqrt(earth_radius * earth_radius - extent * extent)
    )


def make_shadow_mesh(
    cx,
    cy,
    floor_z,
    radius_along,
    radius_cross,
    direction_xy,
    opacity,
    segments=64,
    rings=10,
):
    """Create a soft elliptical shadow conforming to the curved ground."""

    direction = np.asarray(direction_xy, dtype=float)
    norm = np.linalg.norm(direction)

    if norm < 1e-9:
        direction = np.array([1.0, 0.0])
    else:
        direction /= norm

    perpendicular = np.array([-direction[1], direction[0]])

    vertices = [[cx, cy, floor_z]]
    colors = [[0.015, 0.020, 0.035, float(opacity)]]

    angles = np.linspace(0.0, 2.0 * pi, segments, endpoint=False)

    for ring in range(1, rings + 1):
        t = ring / rings

        for angle in angles:
            along = np.cos(angle) * radius_along * t
            across = np.sin(angle) * radius_cross * t

            offset = direction * along + perpendicular * across

            x = cx + offset[0]
            y = cy + offset[1]

            # Conform the shadow to the curved spherical ground.
            radial_distance_sq = x * x + y * y

            if radial_distance_sq < EARTH_RADIUS ** 2:
                z = (
                    floor_z
                    + sqrt(EARTH_RADIUS ** 2 - radial_distance_sq)
                    - EARTH_RADIUS
                )
            else:
                z = floor_z

            vertices.append([x, y, z])

            # Quadratic alpha falloff produces a soft outer boundary.
            alpha = opacity * (1.0 - t) ** 2

            colors.append([
                0.015,
                0.020,
                0.035,
                alpha
            ])

    faces = []

    # Centre fan.
    for j in range(segments):
        j_next = (j + 1) % segments
        faces.append((0, 1 + j, 1 + j_next))

    # Connect successive rings.
    for ring in range(1, rings):
        inner_start = 1 + (ring - 1) * segments
        outer_start = 1 + ring * segments

        for j in range(segments):
            j_next = (j + 1) % segments

            a = inner_start + j
            b = outer_start + j
            c = inner_start + j_next
            d = outer_start + j_next

            faces.append((a, b, c))
            faces.append((c, b, d))

    return (
        np.asarray(vertices, dtype=float),
        np.asarray(faces, dtype=np.int32),
        np.asarray(colors, dtype=float),
    )


def sky_sphere_mesh(lat_segments=48, lon_segments=96):
    """Return a unit sphere mesh used as a camera-centred sky backdrop."""
    latitudes = np.linspace(-0.5 * pi, 0.5 * pi, lat_segments + 1)
    longitudes = np.linspace(0.0, 2.0 * pi, lon_segments, endpoint=False)
    lat, lon = np.meshgrid(latitudes, longitudes, indexing="ij")
    cos_lat = np.cos(lat)
    vertices = np.column_stack((
        (cos_lat * np.cos(lon)).ravel(),
        (cos_lat * np.sin(lon)).ravel(),
        np.sin(lat).ravel(),
    ))

    faces = []
    for i in range(lat_segments):
        lower = i * lon_segments
        upper = (i + 1) * lon_segments
        for j in range(lon_segments):
            j_next = (j + 1) % lon_segments
            a = lower + j
            b = lower + j_next
            c = upper + j
            d = upper + j_next
            faces.append((a, b, c))
            faces.append((b, d, c))

    return vertices, np.asarray(faces, dtype=np.int32)


def earth_cap_mesh(theta_max, rings=150, around=144, radius=EARTH_RADIUS):
    """A cap of the spherical Earth, in LOCAL coordinates: the cap's centre is the origin and
    the surface falls away below it. theta_max is the cap's angular radius [rad].

    Positions are computed relative to the centre (not the Earth's centre), so they stay
    small, and precise, near the camera. Rings are dense near the centre. Faces wind
    counter-clockwise seen from outside: use with back-face culling."""
    i = np.arange(1, rings + 1)
    theta = theta_max * (i / rings) ** 2
    phi = np.linspace(0.0, 2.0 * pi, around, endpoint=False)
    rho = radius * np.sin(theta)
    drop = 2.0 * radius * np.sin(theta / 2.0) ** 2           # = R (1 - cos theta), accurately
    x = rho[:, None] * np.cos(phi)[None, :]
    y = rho[:, None] * np.sin(phi)[None, :]
    z = -np.repeat(drop[:, None], around, axis=1)
    vertices = np.vstack([[0.0, 0.0, 0.0],
                          np.column_stack([x.ravel(), y.ravel(), z.ravel()])])
    j = np.arange(around)
    j2 = (j + 1) % around
    faces = [np.column_stack([np.zeros(around, dtype=int), 1 + j, 1 + j2])]
    for k in range(rings - 1):
        a, b = 1 + k * around + j, 1 + k * around + j2
        c, d = 1 + (k + 1) * around + j, 1 + (k + 1) * around + j2
        faces.append(np.column_stack([a, c, b]))
        faces.append(np.column_stack([b, c, d]))
    return vertices, np.vstack(faces).astype(np.int32)


def sky_vertex_colors(vertices, base_rgb, altitude=0.0):
    """Sky gradient colours. From altitude, a thin bright band of atmosphere (the limb)
    appears just above the true horizon, which dips below the horizontal as you climb."""
    vertices = np.asarray(vertices, dtype=float)

    zenith = np.array([12, 25, 55], dtype=float)
    horizon = np.array([135, 190, 225], dtype=float)

    z = vertices[:, 2]
    z_min, z_max = np.min(z), np.max(z)
    if z_max - z_min < 1e-9:
        t = np.zeros_like(z)
    else:
        t = (z - z_min) / (z_max - z_min)
    t = np.clip(t, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)

    colors = horizon[None, :] * (1.0 - t[:, None]) + zenith[None, :] * t[:, None]
    brightness = np.asarray(base_rgb, dtype=float) / 135.0
    colors = np.clip(colors * brightness[None, :], 0, 255)

    rgba = np.ones((len(vertices), 4), dtype=float)
    rgba[:, :3] = colors / 255.0

    if altitude > 3000.0:
        h = float(altitude)
        dip = np.arccos(EARTH_RADIUS / (EARTH_RADIUS + h))       # horizon below horizontal
        reach = sqrt(2.0 * EARTH_RADIUS * h + h * h)             # distance to the horizon
        width = float(np.clip(100e3 / reach, 0.004, 0.10))       # atmosphere thickness seen
        above = np.arcsin(np.clip(z, -1.0, 1.0)) + dip           # angle above the true horizon
        g = np.where(above > 0.0, np.exp(-above / width), 0.0)
        g = g * 0.9 * float(np.clip((h - 3000.0) / 30000.0, 0.0, 1.0))
        glow = np.array([0.42, 0.66, 1.0])
        rgba[:, :3] = rgba[:, :3] * (1.0 - g[:, None]) + glow[None, :] * g[:, None]
    return rgba
