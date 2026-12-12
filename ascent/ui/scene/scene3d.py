"""Scene3D: coordinates the environment, rocket and effects layers."""
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PySide6 import QtCore, QtGui, QtWidgets

from ...engine import earth
from ..visuals import AppearanceSettings
from .cameras import camera_modes
from .constants import MAX_TRAIL_POINTS, SUN_DIRECTION
from .effects import ExplosionLayer
from .environment import EnvironmentLayers
from .rocket_layer import RocketLayer
from .view import SceneView


class Scene3D:
    def __init__(self, params, definition):
        self.view = SceneView()
        self.appearance = AppearanceSettings()
        self.mode_name = "Close follow"
        self.length = params.length
        self.modes = camera_modes(self.length)
        self.mode = self.modes[self.mode_name]
        self._trail_pts = []

        self.rocket = RocketLayer(self.view)
        self.rocket.build(params, definition)
        self.env = EnvironmentLayers(self.view, self.length)
        self.effects = ExplosionLayer(self.view)

        self.trail = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(1.0, 0.85, 0.2, 1.0),
                                       width=2.0, antialias=True)
        self.view.addItem(self.trail)

        self.hud = QtWidgets.QLabel(self.view)
        self.hud.setStyleSheet("color: white; background: rgba(0, 0, 0, 110); "
                               "padding: 6px 10px; font-family: monospace; font-size: 14px;")
        self.hud.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hud.move(12, 12)

        self.view.set_lighting_callback(self._update_sun_lighting)
        self.set_camera_mode(self.mode_name)
        self.apply_appearance(self.appearance)

    # ---- rocket ---------------------------------------------------------
    def set_rocket(self, params, definition):
        """Rebuild the airframe and rescale the scene for a (possibly different) rocket."""
        old_length = self.length
        self.rocket.build(params, definition)
        self.length = params.length
        self.modes = camera_modes(self.length)
        self.env.set_rocket(self.length)
        if abs(self.length - old_length) > 1e-9:
            self.set_camera_mode(self.mode_name)          # new size: reframe the camera
        else:
            self.mode = self.modes[self.mode_name]        # same size: keep the user's view
            self.env.mode = self.mode
        self.effects.clear()
        self.rocket.set_visible(True)

    # ---- appearance -----------------------------------------------------
    def apply_appearance(self, a):
        self.appearance = a
        self.env.apply_appearance(a)
        self.hud.setVisible(a.hud)
        self.rocket.plume.gain = a.plume_gain
        self.rocket.plume.smoke_enabled = a.smoke
        self.view.opts["fov"] = a.fov
        self.view.update()

    # ---- camera -------------------------------------------------------
    def set_camera_mode(self, name):
        self.mode_name = name
        self.mode = self.modes[name]
        m = self.mode
        self.view.set_follow_mode(m["follow"])
        self.view.setCameraPosition(distance=m["distance"], elevation=m["elevation"],
                                    azimuth=m["azimuth"])
        if not m["follow"]:
            self.view.opts["center"] = pg.Vector(*m["center"])
        self.env.set_camera_mode(name, m)
        self.view.update()

    def _camera_xyz(self):
        c = self.view.cameraPosition()
        return np.array([c.x(), c.y(), c.z()], dtype=float)

    # ---- per-frame update ----------------------------------------------
    def set_state(self, r, R, thrust, thrust_peak, dt_sim, rocket_vel, wind, cg_x, cp_x,
                  pressure, density):
        if self.mode["follow"]:
            self.view.set_follow_target(r)
        cam = self._camera_xyz()
        center = self.view.opts["center"]
        self.env.set_background(earth.altitude(cam))      # the sky depends on the CAMERA's height
        self.env.update_ground(cam)
        self.env.update_grid(cam, float(center.x()), float(center.y()))
        self.env.update_shadow(r, self.rocket.visible)
        self.rocket.update(r, R, thrust, thrust_peak, dt_sim, rocket_vel, wind, cg_x, cp_x,
                           self.mode["scale"], pressure, density)
        self.env.update_reference(r, rocket_vel)
        self.view.update()

    def update_hud(self, snap_):
        if not self.appearance.hud:
            return
        mt = snap_.get("mission_time", snap_["t"])
        lines = [f"ALT   {snap_['altitude']:>10,.0f} m",
                 f"RANGE {snap_.get('downrange', 0.0) / 1000.0:>10,.1f} km",
                 f"SPEED {snap_['speed']:>10,.1f} m/s",
                 f"MACH  {snap_['mach']:>10.2f}",
                 f"T{'-' if mt < 0 else '+'}    {abs(mt):>10.1f} s"]
        if snap_.get("crashed"):
            lines.append(f"IMPACT{snap_['impact_speed']:>9,.0f} m/s")
        self.hud.setText("\n".join(lines))
        self.hud.adjustSize()

    # ---- explosion -------------------------------------------------------
    def trigger_explosion(self, x, y, energy, length):
        """Blow the rocket up at ground position (x, y). energy is the impact energy [J]."""
        radius = float(np.clip(0.12 * energy ** (1.0 / 3.0), 3.0, 400.0))
        radius = max(radius, 0.5 * self.mode["scale"] * length)     # stay visible when enlarged
        floor_z = float(earth.surface_z(x, y))                      # the curved ground there
        self.effects.trigger([x, y, floor_z], radius, floor_z)
        self.rocket.clear_particles()
        self.rocket.set_visible(False)

    def update_effects(self, dt_real):
        self.effects.update(dt_real)

    def reset_effects(self):
        self.effects.clear()
        self.rocket.set_visible(True)

    def clear_exhaust(self):
        self.rocket.clear_particles()

    def set_rocket_visible(self, flag):
        self.rocket.set_visible(flag)

    def set_markers_visible(self, flag):
        self.rocket.set_markers_visible(flag)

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

    # ---- lighting --------------------------------------------------------
    def _update_sun_lighting(self):
        """Transform the fixed world-space sun direction into camera space."""
        world = QtGui.QVector3D(*[float(c) for c in SUN_DIRECTION])
        light = self.view.viewMatrix().mapVector(world).normalized()
        lx, ly, lz = float(light.x()), float(light.y()), float(light.z())
        self.rocket.apply_light(lx, ly, lz)
        self.env.apply_light(lx, ly, lz)
