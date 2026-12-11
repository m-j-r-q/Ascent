"""Live telemetry plots. True, estimated and programmed values are drawn separately."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore

# (row, column, title, unit, [(data key, legend label, colour, line style)])
SPECS = [
    (0, 0, "Altitude", "m", [("alt", "true", "#4fc3f7", None),
                             ("alt_est", "estimated", "#ffb74d", "dash")]),
    (0, 1, "Speed", "m/s", [("speed", "true", "#4fc3f7", None)]),
    (1, 0, "Elevation", "deg", [("elev", "true", "#4fc3f7", None),
                                ("elev_est", "estimated", "#ffb74d", "dash"),
                                ("elev_prog", "program", "#81c784", "dot")]),
    (1, 1, "Gimbal angle", "deg", [("gp", "pitch", "#4fc3f7", None),
                                   ("gy", "yaw", "#ffb74d", None)]),
    (2, 0, "Angle of attack", "deg", [("alpha", "alpha", "#4fc3f7", None)]),
    (2, 1, "Body rates", "deg/s", [("wq", "pitch rate", "#4fc3f7", None),
                                   ("wr", "yaw rate", "#ffb74d", None)]),
    (3, 0, "Thrust", "N", [("thrust", "thrust", "#ff8a65", None)]),
    (3, 1, "Mass", "kg", [("mass", "mass", "#4fc3f7", None)]),
    (4, 0, "CG from nose", "m", [("cg", "CG", "#81c784", None)]),
    (4, 1, "Static margin", "cal", [("margin", "margin", "#ffb74d", None)]),
    (5, 0, "Drag coefficient", "-", [("cd", "Cd", "#ff8a65", None)]),
    (5, 1, "Mach number", "-", [("mach", "Mach", "#4fc3f7", None)]),
]

STYLES = {"dash": QtCore.Qt.PenStyle.DashLine, "dot": QtCore.Qt.PenStyle.DotLine}


class TelemetryPanel(pg.GraphicsLayoutWidget):
    def __init__(self):
        super().__init__()

        pg.setConfigOption("foreground", "#181818")
        self.setBackground("#E9E9E9")

        self.curves = {}

        for row, col, title, unit, series in SPECS:
            plot = self.addPlot(row=row, col=col, title=title)

            for axis_name in ("bottom", "left"):
                axis = plot.getAxis(axis_name)
                axis.setPen(pg.mkPen("#181818"))
                axis.setTextPen(pg.mkPen("#181818"))

            plot.setLabel("left", f"{title} [{unit}]", color="#181818")
            plot.setLabel("bottom", "time [s]", color="#181818")

            plot.showGrid(x=True, y=True, alpha=0.25)
            plot.addLegend(offset=(5, 5))

            for key, label, color, style in series:
                pen = pg.mkPen(color, width=2)

                if style:
                    pen.setStyle(STYLES[style])

                self.curves[key] = plot.plot(
                    pen=pen,
                    name=label
                )

        self.keys = list(self.curves)
        self.clear_data()

    def clear_data(self):
        self.data = {k: [] for k in ["t"] + self.keys}
        for curve in self.curves.values():
            curve.setData([], [])

    def add_point(self, row):
        for key in self.data:
            self.data[key].append(row[key])

    def refresh(self):
        t = self.data["t"]
        for key, curve in self.curves.items():
            curve.setData(t, self.data[key], connect="finite")