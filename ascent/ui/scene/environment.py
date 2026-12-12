"""Sky, sun, the curved Earth, grids, rocket shadow, altitude mast, poles and reference dots."""
import numpy as np
import pyqtgraph.opengl as gl
from PySide6 import QtGui

from ...engine import earth
from ..visuals import (GROUND_KINDS, AppearanceSettings, ReferenceField,
                       altitude_mast_segments, grid_lines, pole_segments, sky_rgb)
from .cameras import REFERENCE_BOX, camera_modes, grid_specs
from .constants import SUN_DIRECTION
from .glutil import background_layer_options, transform
from .lighting import make_sunlit_shader, set_light_uniforms
from .meshes import (earth_cap_mesh, make_shadow_mesh, make_sun_glow_image,
                     sky_sphere_mesh, sky_vertex_colors)

# Angular radius [rad] of the three ground meshes. The smallest one that reaches past the
# horizon is used (horizon angle = arccos(R / (R + camera height))).
CAP_LEVELS = (0.05, 0.35, 1.45)
GRID_ALPHA = (0.22, 0.14)            # fine, coarse


class EnvironmentLayers:
    def __init__(self, view, length):
        self.view = view
        self.length = float(length)
        self.appearance = AppearanceSettings()
        self.mode_name = "Close follow"
        self.mode = camera_modes(length)[self.mode_name]
        self._grid_specs = grid_specs(length)
        self._last_bg = None
        self._last_altitude = 0.0
        self._lod = 0
        self._ground_on = True

        # Sky and sun glow.
        self._sky_vertices, self._sky_faces = sky_sphere_mesh()
        self._sky = gl.GLMeshItem(
            vertexes=self._sky_vertices, faces=self._sky_faces,
            vertexColors=sky_vertex_colors(self._sky_vertices, (55, 105, 160)),
            smooth=True, shader=None, drawEdges=False)
        self._sky.setGLOptions(background_layer_options(False))
        self._sky.setDepthValue(-200)
        view.addItem(self._sky)
        view.set_sky_item(self._sky)
        self._sun_glow = gl.GLImageItem(make_sun_glow_image(), smooth=True,
                                        glOptions="translucent")
        self._sun_glow.setDepthValue(-191)
        view.addItem(self._sun_glow)
        view.set_sun_glow_item(self._sun_glow)

        # The Earth: three caps of increasing reach. Only one is drawn, re-centred under the
        # camera every frame. Back faces are culled, so the part beyond the horizon vanishes.
        self._caps = []
        for theta in CAP_LEVELS:
            vertices, faces = earth_cap_mesh(theta)
            item = gl.GLMeshItem(
                vertexes=vertices, faces=faces, color=(0.17, 0.33, 0.15, 1.0),
                shader=make_sunlit_shader(0.06, 16.0, 0.75), smooth=False, drawEdges=False)
            item.setGLOptions(background_layer_options(False, cull=True))
            item.setDepthValue(-100)
            item.setVisible(False)
            view.addItem(item)
            self._caps.append(item)

        # Soft projected shadow (rebuilt every frame while visible).
        sv, sf, sc = make_shadow_mesh(0.0, 0.0, 0.0, 2.0, 1.0, np.array([1.0, 0.0]), 0.0)
        self._shadow = gl.GLMeshItem(vertexes=sv, faces=sf, vertexColors=sc, smooth=True,
                                     shader=None, drawEdges=False)
        self._shadow.setGLOptions(background_layer_options(True))
        self._shadow.setDepthValue(-85)
        self._shadow.setVisible(False)
        view.addItem(self._shadow)

        # Grids that follow the curvature, the axes, the altitude mast and the poles.
        self._grid_fine = self._grid_item(-90)
        self._grid_coarse = self._grid_item(-95)
        self._axes = gl.GLAxisItem()
        self._axes.setDepthValue(-80)
        view.addItem(self._axes)
        self._mast = gl.GLLinePlotItem(pos=np.zeros((2, 3)), mode="lines",
                                       color=(1.0, 1.0, 1.0, 0.45), width=1.0, antialias=True)
        self._poles = gl.GLLinePlotItem(pos=np.zeros((2, 3)), mode="lines",
                                        color=(1.0, 1.0, 1.0, 0.35), width=1.0, antialias=True)
        view.addItem(self._mast)
        view.addItem(self._poles)

        # Reference dots and streaks.
        self.ref = ReferenceField(160)
        self._ref_dots = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), color=np.zeros((1, 4)),
                                              size=2.0, pxMode=True)
        self._ref_dots.setGLOptions("translucent")
        self._ref_streaks = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=np.zeros((2, 4)),
                                              mode="lines", width=1.0, antialias=True)
        self._ref_streaks.setGLOptions("translucent")
        view.addItem(self._ref_dots)
        view.addItem(self._ref_streaks)

        self._place_static()

    def _grid_item(self, depth):
        item = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=np.zeros((2, 4)),
                                 mode="lines", width=1.0, antialias=True)
        item.setGLOptions(background_layer_options(True))
        item.setDepthValue(depth)
        self.view.addItem(item)
        return item

    def _place_static(self):
        size = 12.0 * self.length
        self._axes.setSize(size, size, size)
        k = (self.length / 2.5) ** 0.6
        self._mast.setData(pos=altitude_mast_segments(x=25.0 * k, base_z=0.0))
        self._poles.setData(pos=pole_segments(0.0))

    # ---- configuration ---------------------------------------------------
    def set_rocket(self, length):
        self.length = float(length)
        self._grid_specs = grid_specs(length)
        self._place_static()

    def set_camera_mode(self, name, mode):
        self.mode_name = name
        self.mode = mode

    def apply_appearance(self, a):
        self.appearance = a
        color = GROUND_KINDS.get(a.ground)
        self._ground_on = color is not None
        if color is not None:
            for item in self._caps:
                item.setColor((*color, 1.0))
        self._grid_fine.setVisible(a.grid)
        self._grid_coarse.setVisible(a.grid)
        self._mast.setVisible(a.mast)
        self._poles.setVisible(a.poles)
        self._ref_dots.setVisible(a.ref_field)
        self._ref_streaks.setVisible(a.ref_field and a.streaks)
        self._last_bg = None                              # force a background refresh
        self.set_background(self._last_altitude)

    def set_background(self, altitude):
        """altitude is the CAMERA's height above the ground."""
        self._last_altitude = altitude
        a = self.appearance
        rgb = sky_rgb(altitude, a.sky_mode, a.solid_rgb, a.sky_scale)
        key = (rgb, int(altitude // 250.0) if altitude > 3000.0 else -1)
        if key != self._last_bg:
            self._last_bg = key
            self.view.setBackgroundColor(QtGui.QColor(*rgb))
            self._sky.setMeshData(
                vertexes=self._sky_vertices, faces=self._sky_faces,
                vertexColors=sky_vertex_colors(self._sky_vertices, rgb, altitude))
            self.view.update()

    def apply_light(self, lx, ly, lz):
        set_light_uniforms(self._caps, lx, ly, lz)

    # ---- per-frame -------------------------------------------------------
    def update_ground(self, cam):
        """Centre the right-sized Earth cap under the camera. The cap is built in local
        coordinates (small numbers, no jitter); this matrix places and tilts it."""
        h_cam = max(earth.altitude(cam), 2.0)
        horizon = float(np.arccos(earth.R_EARTH / (earth.R_EARTH + h_cam)))
        need = 1.1 * horizon + 0.01
        lod = next((i for i, theta in enumerate(CAP_LEVELS) if theta >= need),
                   len(CAP_LEVELS) - 1)
        east, north, up = earth.local_frame(cam)
        surface = earth.CENTER + earth.R_EARTH * up
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = east, north, up, surface
        for i, item in enumerate(self._caps):
            item.setVisible(self._ground_on and i == lod)
        self._caps[lod].setTransform(transform(M))
        theta = CAP_LEVELS[lod]
        self.view.set_ground_bounds(surface[0], surface[1], surface[2],
                                    earth.R_EARTH * np.sin(min(theta, 1.5)),
                                    earth.R_EARTH * (1.0 - np.cos(theta)))
        self._lod = lod

    def update_grid(self, cam, cx, cy):
        """Grid lines drawn ON the curved ground; they fade toward their edge and where the
        ground curves out of sight."""
        if not self.appearance.grid:
            return
        limit = 0.97 * earth.R_EARTH
        for item, (spacing, half), alpha in zip((self._grid_fine, self._grid_coarse),
                                                self._grid_specs[self.mode_name], GRID_ALPHA):
            half = min(half, limit)
            pos, dist = grid_lines(cx, cy, spacing, half)
            on_earth = np.hypot(pos[:, 0], pos[:, 1]) < limit
            normal = (pos - earth.CENTER) / earth.R_EARTH
            to_cam = cam - pos
            facing = np.einsum("ij,ij->i", normal, to_cam) / np.maximum(
                np.linalg.norm(to_cam, axis=1), 1e-9)
            visible = np.clip(facing / 0.05, 0.0, 1.0)
            fade = np.clip(1.0 - (dist / half) ** 2, 0.0, 1.0)
            col = np.ones((len(pos), 4))
            col[:, 3] = alpha * fade * visible * on_earth
            item.setData(pos=pos, color=col)

    def update_shadow(self, r, rocket_visible):
        """A soft shadow where the sun's rays through the rocket meet the curved ground."""
        hit = earth.ray_surface_hit(r, -SUN_DIRECTION) if rocket_visible else None
        if hit is None or float(np.dot(SUN_DIRECTION, earth.up(hit))) <= 0.01:
            self._shadow.setVisible(False)
            return
        altitude = max(earth.altitude(r), 0.0)
        opacity = 0.30 / (1.0 + altitude / 3000.0)
        if opacity < 0.01:
            self._shadow.setVisible(False)
            return
        penumbra = altitude * 0.00465                    # the sun's angular size
        along = 1.0 * self.length + penumbra
        across = 0.6 * self.length + 0.5 * penumbra
        vertices, faces, colors = make_shadow_mesh(hit[0], hit[1], 0.0, along, across,
                                                   -SUN_DIRECTION[:2], opacity)
        self._shadow.setMeshData(vertexes=vertices, faces=faces, vertexColors=colors)
        self._shadow.setVisible(True)

    def update_reference(self, r, rocket_vel):
        a = self.appearance
        box = REFERENCE_BOX[self.mode_name]
        self._ref_dots.setVisible(a.ref_field and box is not None)
        self._ref_streaks.setVisible(a.ref_field and a.streaks and box is not None)
        if not a.ref_field or box is None:
            return
        factor, tau = box
        self.ref.update(r, factor * self.mode["distance"])
        n = self.ref.count
        ground = earth.surface_z(self.ref.pos[:, 0], self.ref.pos[:, 1])
        visible = self.ref.fade * (self.ref.pos[:, 2] > ground + 0.3)
        colors = np.ones((n, 4))
        colors[:, 3] = 0.8 * a.ref_strength * visible
        self._ref_dots.setData(pos=self.ref.pos, color=colors, size=2.0)
        if a.streaks:
            seg = self.ref.streaks(rocket_vel, tau)
            col = np.ones((2 * n, 4))
            col[0::2, 3] = 0.6 * a.ref_strength * visible
            col[1::2, 3] = 0.0
            self._ref_streaks.setData(pos=seg, color=col)
