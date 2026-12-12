"""The GL view with the extended far plane, sky/sun positioning and follow-camera panning."""
from math import radians, tan

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PySide6 import QtGui

from .constants import (SUN_COLOR, SUN_DIRECTION, SUN_GLOW_SIZE, SUN_GLOW_TEXTURE_SIZE,
                        SUN_SIZE)

from .glutil import transform as _transform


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
