"""Small OpenGL helpers."""
import pyqtgraph as pg

try:
    from OpenGL import GL
    from pyqtgraph.opengl.GLGraphicsItem import GLOptions
except ImportError:                                  # fall back to the stock presets
    GL = None
    GLOptions = None


def transform(M):
    return pg.Transform3D(M.tolist())


def background_layer_options(blend, cull=False):
    """OpenGL state for the sky, ground and grid: NO depth test. They are drawn first (low
    depth value) and everything else draws on top, so they can never fight in the depth
    buffer. cull=True hides back-facing triangles (used so the far side of the Earth
    disappears exactly at the horizon)."""
    try:
        opts = dict(GLOptions["translucent" if blend else "opaque"])
        opts[GL.GL_DEPTH_TEST] = False
        opts[GL.GL_CULL_FACE] = bool(cull)
        return opts
    except (TypeError, KeyError, AttributeError):
        return "translucent" if blend else "opaque"
