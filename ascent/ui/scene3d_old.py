"""The 3D view: sky and ground, rocket, plume, explosion, speed references, camera."""
from math import ceil, pi, radians, sqrt, tan

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.opengl import shaders
from PySide6 import QtCore, QtGui, QtWidgets

from .exhaust import Plume
from .explosion import Explosion
from .geometry import (CAMERA_MODES, flame_matrix, make_rocket_geometry,
                       pose_matrix)
from .visuals import (GRID_SPECS, GROUND_KINDS, AppearanceSettings, ReferenceField,
                      altitude_mast_segments, pole_segments, sky_rgb, snap)

try:
    from OpenGL import GL
    from pyqtgraph.opengl.GLGraphicsItem import GLOptions
except ImportError:                                  # fall back to the stock presets
    GL = None
    GLOptions = None

MAX_TRAIL_POINTS = 20000
EARTH_RADIUS = 6_371_000.0
GROUND_Z_OFFSET = -0.05
# World-space direction toward the sun.
# Change these values to reposition the sun.
SUN_DIRECTION = np.array([-0.45, -0.55, 0.20], dtype=float)
SUN_DIRECTION /= np.linalg.norm(SUN_DIRECTION)

SUN_GLOW_SIZE = 220.0
SUN_GLOW_TEXTURE_SIZE = 256

SUN_COLOR = (1.0, 0.88, 0.68, 1.0)
SUN_SIZE = 24.0
# camera mode -> (half-size of the reference-point box [m], streak length [s])
REFERENCE_SCALE = {"Close follow": (30.0, 0.05), "Wide follow": (300.0, 0.4),
                   "Overview (fixed)": (3000.0, 3.0)}


def _make_sunlit_shader(specular_strength=0.4, shininess=48.0, ambient_strength=0.48):
    """Directional sunlight with diffuse, ambient and Blinn-Phong specular."""

    return shaders.ShaderProgram(
        "sunlit_rocket",
        [
            shaders.VertexShader("""
                uniform mat4 u_mvp;
                uniform mat3 u_normal;

                attribute vec4 a_position;
                attribute vec3 a_normal;
                attribute vec4 a_color;

                varying vec4 v_color;
                varying vec3 v_normal;

                void main() {
                    v_normal = normalize(u_normal * a_normal);
                    v_color = a_color;
                    gl_Position = u_mvp * a_position;
                }
            """),

            shaders.FragmentShader("""
                #ifdef GL_ES
                precision mediump float;
                #endif

                uniform float u_light_x;
                uniform float u_light_y;
                uniform float u_light_z;

                uniform float u_specular_strength;
                uniform float u_shininess;
                uniform float u_ambient_strength;

                varying vec4 v_color;
                varying vec3 v_normal;

                void main() {
                    vec3 N = normalize(v_normal);

                    // Direction from the surface towards the sun.
                    vec3 L = normalize(vec3(
                        u_light_x,
                        u_light_y,
                        u_light_z
                    ));

                    // Approximate viewing direction in camera coordinates.
                    vec3 V = vec3(0.0, 0.0, 1.0);

                    // Diffuse illumination.
                    float diffuse = max(dot(N, L), 0.0);

                    // Blinn-Phong specular reflection.
                    vec3 H = normalize(L + V);
                    float specular = 0.0;

                    if (diffuse > 0.0) {
                        specular = pow(
                            max(dot(N, H), 0.0),
                            u_shininess
                        );
                    }

                    // Ambient + directional sunlight.
                    // General atmospheric illumination
                    vec3 ambient = v_color.rgb * u_ambient_strength;

                    // Additional blue illumination from the sky.
                    // Upward-facing surfaces receive more of this contribution.
                    float sky_factor = max(N.z, 0.0);
                    vec3 sky_light = vec3(0.18, 0.24, 0.34)
                                    * sky_factor * 0.30;

                    // Direct sunlight
                    vec3 direct = v_color.rgb * diffuse * 0.58;

                    // Warm specular reflection
                    vec3 highlight = vec3(1.0, 0.88, 0.72)
                                    * specular * u_specular_strength;

                    // Combine illumination
                    vec3 final_color = ambient + sky_light
                                    + direct + highlight;

                    gl_FragColor = vec4(final_color, v_color.a);
                }
            """)
        ],
        uniforms={
            "u_light_x": [0.0],
            "u_light_y": [0.0],
            "u_light_z": [1.0],
            "u_specular_strength": [float(specular_strength)],
            "u_shininess": [float(shininess)],
            "u_ambient_strength": [float(ambient_strength)],
        }
    )



def _make_sun_glow_image(size=SUN_GLOW_TEXTURE_SIZE):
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

def _transform(M):
    return pg.Transform3D(M.tolist())


def _curved_ground_mesh(extent, earth_radius=EARTH_RADIUS):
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

    radii = np.linspace(0.0, extent, radial_segments + 1)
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

def _make_shadow_mesh(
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

def _sky_sphere_mesh(lat_segments=48, lon_segments=96):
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


def _sky_vertex_colors(vertices, base_rgb):
    vertices = np.asarray(vertices, dtype=float)

    # Darker colour toward the zenith.
    zenith = np.array([12, 25, 55], dtype=float)

    # Much lighter colour near the horizon.
    horizon = np.array([135, 190, 225], dtype=float)

    # Normalize vertical coordinates.
    z = vertices[:, 2]
    z_min = np.min(z)
    z_max = np.max(z)

    if z_max - z_min < 1e-9:
        t = np.zeros_like(z)
    else:
        t = (z - z_min) / (z_max - z_min)

    # Smooth transition from horizon to zenith.
    t = np.clip(t, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)

    colors = (
        horizon[None, :] * (1.0 - t[:, None])
        + zenith[None, :] * t[:, None]
    )

    # Apply the existing sky brightness adjustment.
    brightness = np.asarray(base_rgb, dtype=float) / 135.0
    colors *= brightness[None, :]

    colors = np.clip(colors, 0, 255)

    rgba = np.ones((len(vertices), 4), dtype=float)
    rgba[:, :3] = colors / 255.0

    return rgba

def _background_layer_options(blend):
    """OpenGL state for the ground and grid: NO depth test. They are drawn first (low depth
    value) and everything else draws on top, so they can never fight in the depth buffer."""
    try:
        opts = dict(GLOptions["translucent" if blend else "opaque"])
        opts[GL.GL_DEPTH_TEST] = False
        return opts
    except (TypeError, KeyError, AttributeError):
        return "translucent" if blend else "opaque"



class SceneView(gl.GLViewWidget):
    """GL view with a far plane that includes the fixed, curved ground patch.

    PyQtGraph 0.14 scales its far clip plane directly with camera distance.
    The ground patch can therefore extend beyond the default far plane when
    zoomed in. This view conservatively includes the complete spherical patch
    in the projection's far clipping distance.

    The view also preserves manual pan as an offset from the follow target.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._ground_center = None
        self._ground_radius = 0.0
        self._ground_sag = 0.0

        self._sky_item = None
        self._sky_radius = 0.0

        self._sun_item = None
        self._sun_glow_item = None

        self._follow_enabled = False
        self._follow_target = np.zeros(3, dtype=float)
        self._follow_offset = np.zeros(3, dtype=float)

        self._lighting_callback = None

    def set_lighting_callback(self, callback):
        """Register the callback that updates directional lighting."""
        self._lighting_callback = callback

    def set_sun_item(self, item):
        """Register the central sun disc."""
        self._sun_item = item

    def set_sun_glow_item(self, item):
        """Register the textured billboard used to render the sun's glow."""
        self._sun_glow_item = item

    def _position_sun(self):
        """Keep the sun disc and its glow layers together in world space."""
        if self._sun_item is None and self._sun_glow_item is None:
            return

        camera = self.cameraPosition()
        camera_xyz = np.array(
            [camera.x(), camera.y(), camera.z()],
            dtype=float
        )

        # Place the sun along its fixed world-space direction.
        radius = max(self._sky_radius * 0.80, 1000.0)
        sun_position = camera_xyz + SUN_DIRECTION * radius
        sun_pos = np.asarray([sun_position], dtype=float)

        # Main sun disc.
        if self._sun_item is not None:
            self._sun_item.setData(
                pos=sun_pos,
                color=np.asarray([SUN_COLOR], dtype=float),
                size=np.asarray([SUN_SIZE], dtype=float),
            )

        # Keep the radial-gradient texture facing the camera. Its world-space
        # dimensions are derived from the camera projection so the glow remains
        # approximately constant in screen pixels as the camera moves.
        if self._sun_glow_item is not None:
            view_matrix = self.viewMatrix()
            inverse_view, invertible = view_matrix.inverted()
            if invertible:
                right_q = inverse_view.mapVector(
                    QtGui.QVector3D(1.0, 0.0, 0.0)
                ).normalized()
                up_q = inverse_view.mapVector(
                    QtGui.QVector3D(0.0, 1.0, 0.0)
                ).normalized()
                forward_q = inverse_view.mapVector(
                    QtGui.QVector3D(0.0, 0.0, 1.0)
                ).normalized()

                right = np.array(
                    [right_q.x(), right_q.y(), right_q.z()], dtype=float
                )
                up = np.array(
                    [up_q.x(), up_q.y(), up_q.z()], dtype=float
                )
                forward = np.array(
                    [forward_q.x(), forward_q.y(), forward_q.z()], dtype=float
                )

                viewport_height = max(float(self.height()), 1.0)
                fov = radians(float(self.opts["fov"]))
                world_per_pixel = (
                    2.0 * radius * tan(0.5 * fov) / viewport_height
                )
                texture_size = float(SUN_GLOW_TEXTURE_SIZE)
                world_per_texel = (
                    world_per_pixel * SUN_GLOW_SIZE / texture_size
                )

                transform = np.eye(4, dtype=float)
                transform[:3, 0] = right * world_per_texel
                transform[:3, 1] = up * world_per_texel
                transform[:3, 2] = forward * world_per_texel
                half_width = 0.5 * texture_size * world_per_texel
                half_height = half_width
                transform[:3, 3] = (
                    sun_position - right * half_width - up * half_height
                )
                self._sun_glow_item.setTransform(_transform(transform))

    def set_ground_bounds(self, cx, cy, cz, radius, sag):
        """Register the world-space bounds of the curved ground patch."""
        self._ground_center = np.array(
            [cx, cy, cz],
            dtype=float
        )
        self._ground_radius = float(radius)
        self._ground_sag = float(sag)

    def set_sky_item(self, item):
        """Register the sky backdrop mesh."""
        self._sky_item = item

    def _position_sky(self):
        """Keep the sky shell centred on the camera so it behaves like a backdrop."""
        if self._sky_item is None:
            return

        cam = self.cameraPosition()
        camera_xyz = np.array(
            [cam.x(), cam.y(), cam.z()],
            dtype=float
        )

        dist = max(float(self.opts["distance"]), 1.0)

        if self._ground_center is not None:
            ground_distance = float(
                np.linalg.norm(camera_xyz - self._ground_center)
            )
        else:
            ground_distance = 0.0

        radius = max(
            self._ground_radius
            + ground_distance
            + max(1000.0, 0.1 * self._ground_radius),
            dist * 100.0,
        )

        self._sky_radius = radius

        transform = np.eye(4)
        transform[0, 0] = radius
        transform[1, 1] = radius
        transform[2, 2] = radius
        transform[:3, 3] = camera_xyz

        self._sky_item.setTransform(_transform(transform))

    def paintGL(self, *args, **kwargs):
        """Update camera-relative scene elements before rendering."""
        self._position_sky()
        self._position_sun()

        if self._lighting_callback is not None:
            self._lighting_callback()

        return super().paintGL(*args, **kwargs)

    def projectionMatrix(self, region, viewport):
        """Extend the far clipping plane to include the complete ground and sky."""
        x0, y0, w, h = viewport

        if w <= 0 or h <= 0:
            return super().projectionMatrix(region, viewport)

        dist = max(float(self.opts["distance"]), 1.0e-6)
        fov = float(self.opts["fov"])

        near_clip = dist * 0.001
        far_clip = dist * 1000.0

        if self._ground_center is not None and self._ground_radius > 0.0:
            cam = self.cameraPosition()
            camera_xyz = np.array(
                [cam.x(), cam.y(), cam.z()],
                dtype=float
            )

            cx, cy, cz = self._ground_center

            # Maximum horizontal distance to the edge of the ground patch.
            horizontal = (
                np.hypot(camera_xyz[0] - cx, camera_xyz[1] - cy)
                + self._ground_radius
            )

            # Maximum vertical distance, including the ground sag.
            vertical = max(
                abs(camera_xyz[2] - cz),
                abs(camera_xyz[2] - (cz - self._ground_sag))
            )

            ground_far = float(np.hypot(horizontal, vertical))
            far_clip = max(far_clip, ground_far * 1.05 + 1.0)

        if self._sky_radius > 0.0:
            far_clip = max(
                far_clip,
                self._sky_radius * 1.05 + 1.0
            )

        r = near_clip * tan(0.5 * radians(fov))
        t = r * h / w

        left = r * (
            (region[0] - x0) * (2.0 / w) - 1.0
        )
        right = r * (
            (region[0] + region[2] - x0) * (2.0 / w) - 1.0
        )
        bottom = t * (
            (region[1] - y0) * (2.0 / h) - 1.0
        )
        top = t * (
            (region[1] + region[3] - y0) * (2.0 / h) - 1.0
        )

        matrix = QtGui.QMatrix4x4()
        matrix.frustum(
            left,
            right,
            bottom,
            top,
            near_clip,
            far_clip
        )

        return matrix

    def set_follow_mode(self, enabled):
        """Enable or disable camera following."""
        enabled = bool(enabled)

        if enabled != self._follow_enabled:
            self._follow_offset[:] = 0.0

        self._follow_enabled = enabled

    def set_follow_target(self, target):
        """Update the follow target while preserving manual pan offset."""
        self._follow_target = np.asarray(
            target,
            dtype=float
        ).copy()

        if self._follow_enabled:
            center = self._follow_target + self._follow_offset
            self.opts["center"] = pg.Vector(*center.tolist())

    def pan(self, dx, dy, dz, relative="global"):
        """Pan the camera and preserve the offset from the follow target."""
        before = self.opts["center"]

        before_xyz = np.array(
            [before.x(), before.y(), before.z()],
            dtype=float
        )

        super().pan(dx, dy, dz, relative=relative)

        if self._follow_enabled:
            after = self.opts["center"]

            after_xyz = np.array(
                [after.x(), after.y(), after.z()],
                dtype=float
            )

            self._follow_offset += after_xyz - before_xyz



class Scene3D:
    def __init__(self, params):
        self.params = params
        self.view = SceneView()
        self.mode_name = "Close follow"
        self.mode = CAMERA_MODES[self.mode_name]
        self.appearance = AppearanceSettings()
        self._trail_pts = []
        self._rng = np.random.default_rng(1)
        self._rocket_visible = True
        self._markers_wanted = True
        self._last_bg = None
        self._last_altitude = 0.0

        geo = make_rocket_geometry(params)
        self._tail_x = geo["tail_x"]
        self.cg0 = params.mass_properties(params.initial_mass)[0]
        self._floor_z = geo["tail_x"]

        # ---------------------------------------------------------
        # Sky
        # ---------------------------------------------------------
        self._sky_vertices, self._sky_faces = _sky_sphere_mesh()

        self._sky = gl.GLMeshItem(
            vertexes=self._sky_vertices,
            faces=self._sky_faces,
            vertexColors=_sky_vertex_colors(
                self._sky_vertices,
                (55, 105, 160)
            ),
            smooth=True,
            shader=None,
            drawEdges=False,
        )

        self._sky.setGLOptions(_background_layer_options(False))
        self._sky.setDepthValue(-200)

        self.view.addItem(self._sky)
        self.view.set_sky_item(self._sky)

        # ---------------------------------------------------------
        # Sun glow: continuous radial-gradient texture.
        # ---------------------------------------------------------
        self._sun_glow = gl.GLImageItem(
            _make_sun_glow_image(),
            smooth=True,
            glOptions="translucent",
        )

        self._sun_glow.setDepthValue(-191)

        self.view.addItem(self._sun_glow)
        self.view.set_sun_glow_item(self._sun_glow)

        # ---------------------------------------------------------
        # Curved ground
        # ---------------------------------------------------------
        self._ground_radius = 0.0
        self._ground_sag = 0.0

        ground_extent = self._ground_extent_for_mode(self.mode)

        ground_vertices, ground_faces, self._ground_sag = (
            _curved_ground_mesh(ground_extent)
        )

        self._ground_radius = ground_extent

        self._ground = gl.GLMeshItem(
            vertexes=ground_vertices,
            faces=ground_faces,
            color=(0.17, 0.33, 0.15, 1.0),
            shader=_make_sunlit_shader(0.06, 16.0, 0.75),
            smooth=False,
            drawEdges=False,
        )

        self._ground.setGLOptions(_background_layer_options(False))
        self._ground.setDepthValue(-100)
        self._ground.translate(
            0.0,
            0.0,
            self._floor_z + GROUND_Z_OFFSET
        )

        self.view.addItem(self._ground)

        self.view.set_ground_bounds(
            0.0,
            0.0,
            self._floor_z + GROUND_Z_OFFSET,
            self._ground_radius,
            self._ground_sag
        )

        # ---------------------------------------------------------
        # Projected rocket shadow
        # ---------------------------------------------------------
        shadow_vertices, shadow_faces, shadow_colors = _make_shadow_mesh(
            0.0,
            0.0,
            self._floor_z + GROUND_Z_OFFSET,
            2.0,
            1.0,
            np.array([1.0, 0.0]),
            0.0,
        )

        self._shadow = gl.GLMeshItem(
            vertexes=shadow_vertices,
            faces=shadow_faces,
            vertexColors=shadow_colors,
            smooth=True,
            shader=None,
            drawEdges=False,
        )

        self._shadow.setGLOptions(_background_layer_options(True))
        self._shadow.setDepthValue(-85)
        self._shadow.setVisible(False)

        self.view.addItem(self._shadow)


        # ---------------------------------------------------------
        # Reference grids and axes
        # ---------------------------------------------------------
        self._grid_fine = self._grid(-90)
        self._grid_coarse = self._grid(-95)

        axes = gl.GLAxisItem()
        axes.setSize(30, 30, 30)
        axes.translate(0, 0, self._floor_z)
        axes.setDepthValue(-80)

        self.view.addItem(axes)

        # ---------------------------------------------------------
        # Altitude mast and reference poles
        # ---------------------------------------------------------
        self._mast = gl.GLLinePlotItem(
            pos=altitude_mast_segments(base_z=self._floor_z),
            mode="lines",
            color=(1.0, 1.0, 1.0, 0.45),
            width=1.0,
            antialias=True
        )

        self._poles = gl.GLLinePlotItem(
            pos=pole_segments(self._floor_z),
            mode="lines",
            color=(1.0, 1.0, 1.0, 0.35),
            width=1.0,
            antialias=True
        )

        self.view.addItem(self._mast)
        self.view.addItem(self._poles)

        # ---------------------------------------------------------
        # Reference dots and streaks
        # ---------------------------------------------------------
        self.ref = ReferenceField(160)

        self._ref_dots = gl.GLScatterPlotItem(
            pos=np.zeros((1, 3)),
            color=np.zeros((1, 4)),
            size=2.0,
            pxMode=True
        )

        self._ref_dots.setGLOptions("translucent")

        self._ref_streaks = gl.GLLinePlotItem(
            pos=np.zeros((2, 3)),
            color=np.zeros((2, 4)),
            mode="lines",
            width=1.0,
            antialias=True
        )

        self._ref_streaks.setGLOptions("translucent")

        self.view.addItem(self._ref_dots)
        self.view.addItem(self._ref_streaks)

        # ---------------------------------------------------------
        # Rocket meshes
        # ---------------------------------------------------------
        self._body = self._mesh(
            geo["body"],
            (0.90, 0.90, 0.95, 1.0),
            shader=_make_sunlit_shader(0.55, 64.0, 0.48)
        )

        self._nose = self._mesh(
            geo["nose"],
            (0.85, 0.15, 0.15, 1.0),
            shader=_make_sunlit_shader(0.45, 48.0, 0.48)
        )

        self._fins = self._mesh(
            geo["fins"],
            (0.25, 0.25, 0.32, 1.0),
            shader=_make_sunlit_shader(0.25, 32.0, 0.48)
        )

        # Flame core retains its original shader.
        self._core = self._mesh(
            geo["flame"],
            (1.00, 0.95, 0.70, 1.0)
        )

        self._rocket_items = (
            self._body,
            self._nose,
            self._fins
        )

        # Update world-fixed sunlight direction in camera coordinates.
        self.view.set_lighting_callback(
            self._update_sun_lighting
        )

        # ---------------------------------------------------------
        # Exhaust plume and explosion effects
        # ---------------------------------------------------------
        self.plume = Plume()

        self._smoke = self._particles(
            "translucent",
            depth=5
        )

        self._fire = self._particles(
            "additive",
            depth=10
        )

        self.explosion = Explosion()

        self._ex_smoke = self._particles(
            "translucent",
            depth=6
        )

        self._ex_debris = self._particles(
            "translucent",
            depth=7
        )

        self._ex_fire = self._particles(
            "additive",
            depth=12
        )

        self._ex_flash = self._particles(
            "additive",
            depth=13
        )

        self._ex_ring = gl.GLLinePlotItem(
            pos=np.zeros((2, 3)),
            color=(0.0, 0.0, 0.0, 0.0),
            width=2.0,
            antialias=True
        )

        self._ex_ring.setVisible(False)
        self.view.addItem(self._ex_ring)

        # ---------------------------------------------------------
        # Centre of gravity and centre of pressure markers
        # ---------------------------------------------------------
        self.markers = gl.GLScatterPlotItem(
            pos=np.zeros((2, 3)),
            color=np.array([
                [0.2, 1.0, 0.4, 1.0],
                [0.3, 0.6, 1.0, 1.0]
            ]),
            size=np.array([12.0, 12.0]),
            pxMode=True
        )

        self.markers.setGLOptions("translucent")
        self.markers.setDepthValue(20)

        self.view.addItem(self.markers)

        # ---------------------------------------------------------
        # Rocket trajectory trail
        # ---------------------------------------------------------
        self.trail = gl.GLLinePlotItem(
            pos=np.zeros((2, 3)),
            color=(1.0, 0.85, 0.2, 1.0),
            width=2.0,
            antialias=True
        )

        self.view.addItem(self.trail)

        # ---------------------------------------------------------
        # Heads-up display
        # ---------------------------------------------------------
        self.hud = QtWidgets.QLabel(self.view)

        self.hud.setStyleSheet(
            "color: white; "
            "background: rgba(0, 0, 0, 110); "
            "padding: 6px 10px; "
            "font-family: monospace; "
            "font-size: 14px;"
        )

        self.hud.setAttribute(
            QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents
        )

        self.hud.move(12, 12)

        # ---------------------------------------------------------
        # Initial camera and appearance
        # ---------------------------------------------------------
        self.set_camera_mode("Close follow")
        self.apply_appearance(self.appearance)

    @staticmethod
    def _ground_extent_for_mode(mode):
        """Radius that covers the former square ground's corners for this camera mode."""
        former_square_half = 300.0 * float(mode["distance"])
        return sqrt(2.0) * former_square_half

    def _grid(self, depth):
        g = gl.GLGridItem()
        g.setGLOptions(_background_layer_options(True))
        g.setDepthValue(depth)
        try:
            g.setColor((255, 255, 255, 45))               # faint lines look calmer
        except AttributeError:
            pass
        self.view.addItem(g)
        return g

    def _mesh(self, verts_faces, color, shader="shaded"):
        verts, faces = verts_faces

        item = gl.GLMeshItem(
            vertexes=verts,
            faces=faces,
            color=color,
            smooth=False,
            shader=shader,
            drawEdges=False
        )

        self.view.addItem(item)
        return item

    def _particles(self, blend_mode, depth):
        item = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), color=np.zeros((1, 4)),
                                    size=np.full(1, 0.01), pxMode=False)
        item.setGLOptions(blend_mode)
        item.setDepthValue(depth)
        self.view.addItem(item)
        return item

    # ---- appearance -----------------------------------------------------
    def apply_appearance(self, a):
        self.appearance = a
        self._grid_fine.setVisible(a.grid)
        self._grid_coarse.setVisible(a.grid)
        color = GROUND_KINDS.get(a.ground)
        self._ground.setVisible(color is not None)
        if color is not None:
            self._ground.setColor((*color, 1.0))
        self._mast.setVisible(a.mast)
        self._poles.setVisible(a.poles)
        self._ref_dots.setVisible(a.ref_field)
        self._ref_streaks.setVisible(a.ref_field and a.streaks)
        self.hud.setVisible(a.hud)
        self.plume.gain = a.plume_gain
        self.plume.smoke_enabled = a.smoke
        self.view.opts["fov"] = a.fov
        self._last_bg = None                                   # force a background refresh
        self._set_background(self._last_altitude)
        self.view.update()

    def _set_background(self, altitude):
        self._last_altitude = altitude
        a = self.appearance

        rgb = sky_rgb(
            altitude,
            a.sky_mode,
            a.solid_rgb,
            a.sky_scale
        )

        if rgb != self._last_bg:
            self._last_bg = rgb

            # Retain the solid background as a fallback.
            self.view.setBackgroundColor(QtGui.QColor(*rgb))

            # Update the sky gradient while retaining the complete mesh.
            self._sky.setMeshData(
                vertexes=self._sky_vertices,
                faces=self._sky_faces,
                vertexColors=_sky_vertex_colors(
                    self._sky_vertices,
                    rgb
                )
            )

            self.view.update()

    def _update_ground(self, cx, cy):
        """Keep the curved ground fixed; recenter only the existing grid layers."""
        for item, (spacing, _) in zip((self._grid_fine, self._grid_coarse),
                                      GRID_SPECS[self.mode_name]):
            T = np.eye(4)
            T[:3, 3] = [snap(cx, spacing), snap(cy, spacing), self._floor_z]
            item.setTransform(_transform(T))

    # ---- camera -------------------------------------------------------
    def set_camera_mode(self, name):
        self.mode_name = name
        self.mode = CAMERA_MODES[name]
        m = self.mode

        self.view.set_follow_mode(m["follow"])

        self.view.setCameraPosition(
            distance=m["distance"],
            elevation=m["elevation"],
            azimuth=m["azimuth"]
        )

        if not m["follow"]:
            self.view.opts["center"] = pg.Vector(*m["center"])

        # Regenerate the curved ground mesh for the selected camera mode.
        ground_extent = self._ground_extent_for_mode(m)

        vertices, faces, sag = _curved_ground_mesh(ground_extent)

        self._ground.setMeshData(
            vertexes=vertices,
            faces=faces
        )

        self._ground_radius = ground_extent
        self._ground_sag = sag

        self.view.set_ground_bounds(
            0.0,
            0.0,
            self._floor_z + GROUND_Z_OFFSET,
            self._ground_radius,
            self._ground_sag
        )

        # Preserve the existing grid dimensions and spacing.
        for item, (spacing, extent) in zip(
            (self._grid_fine, self._grid_coarse),
            GRID_SPECS[name]
        ):
            item.setSize(
                x=2 * extent,
                y=2 * extent,
                z=0
            )

            item.setSpacing(
                x=spacing,
                y=spacing,
                z=1
            )

        self.view.update()

    def _update_shadow(self, rocket_position):
        """Project a soft rocket shadow onto the curved ground."""

        if not self._rocket_visible:
            self._shadow.setVisible(False)
            return

        sun_z = float(SUN_DIRECTION[2])

        # A sun below the horizon cannot produce this projected shadow.
        if sun_z <= 0.01:
            self._shadow.setVisible(False)
            return

        r = np.asarray(rocket_position, dtype=float)

        altitude = max(
            0.0,
            float(r[2] - self._floor_z)
        )

        ground_z = self._floor_z + GROUND_Z_OFFSET

        # Project the rocket position along the incoming sunlight direction.
        distance = (r[2] - ground_z) / sun_z

        shadow_center = r - SUN_DIRECTION * distance

        sx = float(shadow_center[0])
        sy = float(shadow_center[1])

        # Keep the shadow inside the existing curved ground patch.
        center_distance = np.hypot(sx, sy)

        if center_distance > self._ground_radius - 150.0:
            self._shadow.setVisible(False)
            return

        # The solar angular diameter produces a growing penumbra
        # as the rocket moves farther from the ground.
        penumbra = altitude * 0.00465

        radius_along = 2.5 + penumbra
        radius_cross = 1.5 + 0.5 * penumbra

        # Reduce shadow opacity with altitude.
        opacity = 0.30 / (1.0 + altitude / 3000.0)

        # The shadow extends horizontally away from the sun.
        shadow_direction = -SUN_DIRECTION[:2]

        vertices, faces, colors = _make_shadow_mesh(
            sx,
            sy,
            ground_z,
            radius_along,
            radius_cross,
            shadow_direction,
            opacity,
        )

        self._shadow.setMeshData(
            vertexes=vertices,
            faces=faces,
            vertexColors=colors,
        )

        self._shadow.setVisible(True)

    # ---- per-frame update ----------------------------------------------
    def set_state(self, r, R, thrust, thrust_peak, dt_sim, rocket_vel, wind, cg_x, cp_x):
        s = self.mode["scale"]
        a = self.appearance
        self._set_background(float(r[2]))
        if self.mode["follow"]:
            self.view.set_follow_target(r)
        center = self.view.opts["center"]
        cx, cy = float(center.x()), float(center.y())
        self._update_ground(cx, cy)
        self._update_shadow(r)

        if self._rocket_visible:
            # The airframe slides along the body axis as the CG moves (cg_x is from the nose).
            delta = cg_x - self.cg0
            tail_now = self._tail_x + delta
            # Scale about the nozzle, not the CG, so the rocket stays on the pad when enlarged.
            offset = np.array([s * delta + (1.0 - s) * tail_now, 0.0, 0.0])
            r_draw = r + R @ offset
            nozzle = r + R @ np.array([tail_now, 0.0, 0.0])
            pose = pose_matrix(r_draw, R, s)
            M = _transform(pose)
            for item in self._rocket_items:
                item.setTransform(M)

            frac = thrust / thrust_peak if thrust_peak > 0.0 else 0.0
            if thrust > 1.0:
                length = 0.9 * frac * self._rng.uniform(0.9, 1.1)
                self._core.setTransform(_transform(
                    flame_matrix(r_draw, R, s, self._tail_x, length)))
                self._core.setVisible(True)
            else:
                self._core.setVisible(False)

            cg_world = (pose @ np.array([-delta, 0.0, 0.0, 1.0]))[:3]
            cp_world = (pose @ np.array([self.cg0 - cp_x, 0.0, 0.0, 1.0]))[:3]
            self.markers.setData(pos=np.array([cg_world, cp_world]))

            self.plume.update(dt_sim, nozzle, -R[:, 0], rocket_vel,
                              frac if thrust > 1.0 else 0.0, s, wind, self._floor_z)
            self._push_particles()

        if a.ref_field:
            half, tau = REFERENCE_SCALE[self.mode_name]
            self.ref.update(r, half)
            n = self.ref.count
            # Hide anything below the ground: the ground no longer hides it by depth.
            visible = self.ref.fade * (self.ref.pos[:, 2] > self._floor_z + 0.3)
            colors = np.ones((n, 4))
            colors[:, 3] = 0.8 * a.ref_strength * visible
            self._ref_dots.setData(pos=self.ref.pos, color=colors, size=2.0)
            if a.streaks:
                seg = self.ref.streaks(rocket_vel, tau)
                col = np.ones((2 * n, 4))
                col[0::2, 3] = 0.6 * a.ref_strength * visible
                col[1::2, 3] = 0.0
                self._ref_streaks.setData(pos=seg, color=col)

        self.view.update()

    def update_hud(self, snap_):
        if not self.appearance.hud:
            return
        lines = [f"ALT   {snap_['altitude']:>10,.0f} m",
                 f"SPEED {snap_['speed']:>10,.1f} m/s",
                 f"MACH  {snap_['mach']:>10.2f}",
                 f"T+    {snap_['t']:>10.1f} s"]
        if snap_.get("crashed"):
            lines.append(f"IMPACT{snap_['impact_speed']:>9,.0f} m/s")
        self.hud.setText("\n".join(lines))
        self.hud.adjustSize()

    def _push_particles(self):
        pos, col, size = self.plume.smoke_arrays()
        self._smoke.setData(pos=pos, color=col, size=size)
        pos, col, size = self.plume.fire_arrays()
        self._fire.setData(pos=pos, color=col, size=size)

    # ---- explosion -------------------------------------------------------
    def trigger_explosion(self, x, y, energy, length):
        """Blow the rocket up at (x, y) on the ground. energy is the impact kinetic energy [J]."""
        radius = float(np.clip(0.12 * energy ** (1.0 / 3.0), 3.0, 400.0))
        radius = max(radius, 0.5 * self.mode["scale"] * length)     # stay visible when enlarged
        self.explosion.trigger([x, y, self._floor_z], radius, self._floor_z)
        self.plume.clear()
        self._push_particles()
        self.set_rocket_visible(False)

    def update_effects(self, dt_real):
        """Advance the explosion in real time (it must play even though the simulation has stopped)."""
        e = self.explosion
        e.update(dt_real)
        for item, (pos, col, size) in ((self._ex_smoke, e.smoke_arrays()),
                                       (self._ex_debris, e.debris_arrays()),
                                       (self._ex_fire, e.fire_arrays()),
                                       (self._ex_flash, e.flash_arrays())):
            item.setData(pos=pos, color=col, size=size)
        ring = e.ring_points()
        if ring is None:
            self._ex_ring.setVisible(False)
        else:
            pts, color = ring
            self._ex_ring.setData(pos=pts, color=color)
            self._ex_ring.setVisible(True)

    def reset_effects(self):
        self.explosion.clear()
        self.update_effects(0.0)
        self.set_rocket_visible(True)

    def set_rocket_visible(self, flag):
        self._rocket_visible = flag
        self._shadow.setVisible(flag)
        for item in self._rocket_items:
            item.setVisible(flag)
        if not flag:
            self._core.setVisible(False)
        self.markers.setVisible(flag and self._markers_wanted)

    def set_markers_visible(self, flag):
        self._markers_wanted = flag
        self.markers.setVisible(flag and self._rocket_visible)

    # ---- trail -----------------------------------------------------------
    def add_trail_point(self, r):
        self._trail_pts.append([float(r[0]), float(r[1]), float(r[2])])
        if len(self._trail_pts) > MAX_TRAIL_POINTS:
            self._trail_pts.pop(0)
        if len(self._trail_pts) >= 2:
            self.trail.setData(pos=np.array(self._trail_pts))

    def clear_trail(self):
        self._trail_pts = []
        self.trail.setData(pos=np.zeros((2, 3)))

    def set_trail_visible(self, flag):
        self.trail.setVisible(flag)

    def _update_sun_lighting(self):
        """Transform the fixed world-space sun direction into camera space."""

        # SUN_DIRECTION is the normalized direction towards the sun.
        world_direction = QtGui.QVector3D(
            float(SUN_DIRECTION[0]),
            float(SUN_DIRECTION[1]),
            float(SUN_DIRECTION[2])
        )

        # Transform only the direction, not its position.
        view_matrix = self.view.viewMatrix()
        light_camera = view_matrix.mapVector(world_direction).normalized()

        lx = float(light_camera.x())
        ly = float(light_camera.y())
        lz = float(light_camera.z())

        # Update the independent shader uniforms on every illuminated mesh.
        illuminated_items = (
            self._body,
            self._nose,
            self._fins,
            self._ground,
        )

        for item in illuminated_items:
            shader = item.shader()

            shader.setUniformData("u_light_x", [lx])
            shader.setUniformData("u_light_y", [ly])
            shader.setUniformData("u_light_z", [lz])
