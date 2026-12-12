"""The rocket: airframe, engine plume (volume, shock diamonds, ground glow), exhaust gases,
launch-pad steam and dust, and the CG/CP markers."""
import numpy as np
import pyqtgraph.opengl as gl

from ...engine import earth
from ..exhaust import Plume, _empty
from ..geometry import pose_matrix
from ..padfx import PadEffects
from ..plume_mesh import (SEA_LEVEL, build_plume, engine_layout, flatten_at_ground,
                          plume_shape)
from ..rocket_mesh import build_parts
from .glutil import transform
from .lighting import set_light_uniforms, shader_for


class RocketLayer:
    def __init__(self, view):
        self.view = view
        self.items = []
        self.plume_item = None
        self.layout = None
        self._plume_faces = None
        self.visible = True
        self._markers_wanted = True
        self._rng = np.random.default_rng(1)
        self.cg0 = 0.0
        self.tail_x = 0.0
        self.size_factor = 1.0
        self.body_radius = 1.0

        self.plume = Plume()                      # sparks and exhaust gases
        self.padfx = PadEffects()                 # steam and dust at the pad
        self._dust = self._particles("translucent", 2)
        self._steam = self._particles("translucent", 3)
        self._glow = self._particles("additive", 4)
        self._smoke = self._particles("translucent", 5)
        self._fire = self._particles("additive", 10)
        self._diamonds = self._particles("additive", 11)

        # Green = centre of gravity, blue = centre of pressure (drawn in screen pixels).
        self.markers = gl.GLScatterPlotItem(
            pos=np.zeros((2, 3)),
            color=np.array([[0.2, 1.0, 0.4, 1.0], [0.3, 0.6, 1.0, 1.0]]),
            size=np.array([12.0, 12.0]), pxMode=True)
        self.markers.setGLOptions("translucent")
        self.markers.setDepthValue(20)
        view.addItem(self.markers)

    def _particles(self, blend_mode, depth):
        item = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), color=np.zeros((1, 4)),
                                    size=np.full(1, 0.01), pxMode=False)
        item.setGLOptions(blend_mode)
        item.setDepthValue(depth)
        self.view.addItem(item)
        return item

    def build(self, params, definition):
        """(Re)create the airframe and plume for these parameters."""
        for item in self.items:
            self.view.removeItem(item)
        if self.plume_item is not None:
            self.view.removeItem(self.plume_item)
        self.items = []
        self.cg0 = params.mass_properties(params.initial_mass)[0]
        self.tail_x = self.cg0 - params.length
        self.size_factor = params.diameter / 0.15          # sparks and gases scale with the engines
        self.body_radius = params.diameter / 2.0
        for part in build_parts(definition, self.cg0):
            item = gl.GLMeshItem(vertexes=part.vertices, faces=part.faces, color=part.color,
                                 smooth=False, drawEdges=False,
                                 shader=shader_for(part.specular, part.shininess))
            self.view.addItem(item)
            self.items.append(item)

        self.layout = engine_layout(definition)
        V, F, C, _ = build_plume(plume_shape(SEA_LEVEL, 1.0, self.layout), self.layout)
        self._plume_faces = F
        self.plume_item = gl.GLMeshItem(vertexes=V, faces=F, vertexColors=C, smooth=False,
                                        shader=None, drawEdges=False)
        self.plume_item.setGLOptions("additive")
        self.plume_item.setDepthValue(9)
        self.plume_item.setVisible(False)
        self.view.addItem(self.plume_item)
        self.clear_particles()
        self.set_visible(True)

    def update(self, r, R, thrust, thrust_peak, dt_sim, rocket_vel, wind, cg_x, cp_x,
               s, pressure, density):
        """s is the camera preset's drawing scale."""
        if not self.visible:
            return
        # The airframe slides along the body axis as the CG moves (cg_x is from the nose).
        delta = cg_x - self.cg0
        tail_now = self.tail_x + delta
        # Scale about the nozzle, not the CG, so the rocket stays on the pad when enlarged.
        offset = np.array([s * delta + (1.0 - s) * tail_now, 0.0, 0.0])
        r_draw = r + R @ offset
        nozzle = r + R @ np.array([tail_now, 0.0, 0.0])
        pose = pose_matrix(r_draw, R, s)
        M = transform(pose)
        for item in self.items:
            item.setTransform(M)

        frac = (float(np.clip(thrust / thrust_peak, 0.0, 1.2))
                if thrust > 1.0 and thrust_peak > 0.0 else 0.0)
        ground = float(earth.surface_z(nozzle[0], nozzle[1]))
        height = float(nozzle[2] - ground)
        unit_env = s * self.layout.r_env

        shape = None
        if frac > 0.01:
            shape = plume_shape(pressure, frac, self.layout,
                                flicker=self._rng.uniform(0.94, 1.06))
            V, _, C, (dpos, dsize, dalpha) = build_plume(shape, self.layout)
            Vw = flatten_at_ground(nozzle + s * (V @ R.T), nozzle[:2], unit_env)
            self.plume_item.setMeshData(vertexes=Vw, faces=self._plume_faces, vertexColors=C)
            self.plume_item.setVisible(True)
            self._push_diamonds(nozzle, R, s, dpos, dsize, dalpha)
        else:
            self.plume_item.setVisible(False)
            self._push_diamonds(nozzle, R, s, np.zeros((0, 3)), np.zeros(0), np.zeros(0))

        # Orange glow on the ground under the engines, fading as the rocket climbs away.
        reach = s * (shape.length if shape is not None else 20.0 * self.layout.r_env)
        near = 1.0 / (1.0 + (height / (2.5 * reach)) ** 2) if height < 10.0 * reach else 0.0
        glow_alpha = 0.45 * min(frac, 1.0) * near
        if glow_alpha > 0.005:
            self._glow.setData(
                pos=np.array([[nozzle[0], nozzle[1], ground + 0.1 * unit_env]]),
                color=np.array([[1.0, 0.62, 0.28, glow_alpha]]),
                size=np.array([9.0 * unit_env]))
        else:
            self._set_empty(self._glow)

        cg_world = (pose @ np.array([-delta, 0.0, 0.0, 1.0]))[:3]
        cp_world = (pose @ np.array([self.cg0 - cp_x, 0.0, 0.0, 1.0]))[:3]
        self.markers.setData(pos=np.array([cg_world, cp_world]))

        self.plume.update(dt_sim, nozzle, -R[:, 0], rocket_vel, frac,
                          s * 10.4 * self.layout.r_env, wind, ground,
                          density_ratio=density / 1.225)
        closeness = float(np.clip(1.0 - height / max(4.0 * reach, 1e-6), 0.0, 1.0))
        self.padfx.update(dt_sim, min(frac, 1.0) * closeness, s * self.body_radius,
                          wind, 0.0)
        self._push_particles()

    def _push_diamonds(self, nozzle, R, s, dpos, dsize, dalpha):
        if len(dpos) == 0:
            self._set_empty(self._diamonds)
            return
        world = nozzle + s * (dpos @ R.T)
        color = np.column_stack([np.ones(len(dpos)), np.full(len(dpos), 0.93),
                                 np.full(len(dpos), 0.75), dalpha])
        self._diamonds.setData(pos=world, color=color, size=s * dsize)

    @staticmethod
    def _set_empty(item):
        pos, col, size = _empty()
        item.setData(pos=pos, color=col, size=size)

    def _push_particles(self):
        for item, arrays in ((self._smoke, self.plume.smoke_arrays()),
                             (self._fire, self.plume.fire_arrays()),
                             (self._steam, self.padfx.steam_arrays()),
                             (self._dust, self.padfx.dust_arrays())):
            pos, col, size = arrays
            item.setData(pos=pos, color=col, size=size)

    def clear_particles(self):
        self.plume.clear()
        self.padfx.clear()
        self._push_particles()
        for item in (self._glow, self._diamonds):
            self._set_empty(item)
        if self.plume_item is not None:
            self.plume_item.setVisible(False)

    def set_visible(self, flag):
        self.visible = flag
        for item in self.items:
            item.setVisible(flag)
        if not flag and self.plume_item is not None:
            self.plume_item.setVisible(False)
        self.markers.setVisible(flag and self._markers_wanted)

    def set_markers_visible(self, flag):
        self._markers_wanted = flag
        self.markers.setVisible(flag and self.visible)

    def apply_light(self, lx, ly, lz):
        set_light_uniforms(self.items, lx, ly, lz)
