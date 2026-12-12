"""The impact explosion layer."""
import numpy as np
import pyqtgraph.opengl as gl

from ..explosion import Explosion


class ExplosionLayer:
    def __init__(self, view):
        self.view = view
        self.explosion = Explosion()
        self._smoke = self._particles("translucent", 6)
        self._debris = self._particles("translucent", 7)
        self._fire = self._particles("additive", 12)
        self._flash = self._particles("additive", 13)
        self._ring = gl.GLLinePlotItem(pos=np.zeros((2, 3)), color=(0.0, 0.0, 0.0, 0.0),
                                       width=2.0, antialias=True)
        self._ring.setVisible(False)
        view.addItem(self._ring)

    def _particles(self, blend_mode, depth):
        item = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), color=np.zeros((1, 4)),
                                    size=np.full(1, 0.01), pxMode=False)
        item.setGLOptions(blend_mode)
        item.setDepthValue(depth)
        self.view.addItem(item)
        return item

    def trigger(self, origin, radius, floor_z):
        self.explosion.trigger(origin, radius, floor_z)

    def update(self, dt_real):
        """Advance in real time (it must play even though the simulation has stopped)."""
        e = self.explosion
        e.update(dt_real)
        for item, (pos, col, size) in ((self._smoke, e.smoke_arrays()),
                                       (self._debris, e.debris_arrays()),
                                       (self._fire, e.fire_arrays()),
                                       (self._flash, e.flash_arrays())):
            item.setData(pos=pos, color=col, size=size)
        ring = e.ring_points()
        if ring is None:
            self._ring.setVisible(False)
        else:
            pts, color = ring
            self._ring.setData(pos=pts, color=color)
            self._ring.setVisible(True)

    def clear(self):
        self.explosion.clear()
        self.update(0.0)
