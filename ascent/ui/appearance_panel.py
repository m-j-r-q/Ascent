"""The Appearance tab: background, ground, speed references, plume density."""
from PySide6 import QtCore, QtGui, QtWidgets

from .visuals import GROUND_KINDS, SKY_MODES, AppearanceSettings


class AppearancePanel(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self._solid = (20, 24, 33)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._background_group())
        layout.addWidget(self._reference_group())
        layout.addWidget(self._plume_group())
        layout.addStretch(1)

    def _emit(self, *_):
        self.changed.emit()

    def _check(self, text, checked):
        box = QtWidgets.QCheckBox(text)
        box.setChecked(checked)
        box.toggled.connect(self._emit)
        return box

    def _spin(self, lo, hi, step, value, suffix=""):
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setValue(value)
        box.setSuffix(suffix)
        box.valueChanged.connect(self._emit)
        return box

    def _background_group(self):
        box = QtWidgets.QGroupBox("Background and ground")
        f = QtWidgets.QFormLayout(box)
        self.sky = QtWidgets.QComboBox()
        self.sky.addItems(list(SKY_MODES))
        self.sky.currentTextChanged.connect(self._emit)
        self.sky_scale = self._spin(0.25, 8.0, 0.25, 4.0, " x")
        self.btn_color = QtWidgets.QPushButton("Pick solid colour...")
        self.btn_color.clicked.connect(self._pick_color)
        self._paint_button()
        self.ground = QtWidgets.QComboBox()
        self.ground.addItems(list(GROUND_KINDS))
        self.ground.currentTextChanged.connect(self._emit)
        self.grid = self._check("Show grid", True)
        self.fov = self._spin(25.0, 100.0, 5.0, 60.0, " deg")
        f.addRow("Sky", self.sky)
        f.addRow("Sky darkening speed", self.sky_scale)
        f.addRow("Solid colour", self.btn_color)
        f.addRow("Ground", self.ground)
        f.addRow(self.grid)
        f.addRow("Field of view", self.fov)
        return box

    def _reference_group(self):
        box = QtWidgets.QGroupBox("Speed and distance references")
        f = QtWidgets.QVBoxLayout(box)
        self.ref_field = self._check("Reference dots around the rocket", True)
        self.ref_strength = self._spin(0.0, 1.0, 0.1, 0.4)
        self.streaks = self._check("Speed streaks on the dots", False)
        self.mast = self._check("Altitude mast beside the pad", True)
        self.poles = self._check("Distance poles around the pad", False)
        self.hud = self._check("Heads-up display (altitude, speed, Mach)", True)
        row = QtWidgets.QFormLayout()
        row.addRow("Reference strength", self.ref_strength)
        for w in (self.ref_field,):
            f.addWidget(w)
        f.addLayout(row)
        for w in (self.streaks, self.mast, self.poles, self.hud):
            f.addWidget(w)
        return box

    def _plume_group(self):
        box = QtWidgets.QGroupBox("Exhaust")
        f = QtWidgets.QFormLayout(box)
        self.smoke = self._check("Smoke trail", True)
        self.gain = self._spin(0.2, 2.0, 0.1, 1.0)
        f.addRow(self.smoke)
        f.addRow("Plume density", self.gain)
        return box

    def _paint_button(self):
        r, g, b = self._solid
        text = "#000000" if (r * 0.3 + g * 0.6 + b * 0.1) > 140 else "#ffffff"
        self.btn_color.setStyleSheet(f"background-color: rgb({r},{g},{b}); color: {text};")

    def _pick_color(self):
        color = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self._solid), self,
                                                "Background colour")
        if color.isValid():
            self._solid = (color.red(), color.green(), color.blue())
            self._paint_button()
            self.sky.setCurrentText("Solid colour")
            self.changed.emit()

    def settings(self):
        return AppearanceSettings(
            sky_mode=self.sky.currentText(), solid_rgb=self._solid,
            sky_scale=self.sky_scale.value(), ground=self.ground.currentText(),
            grid=self.grid.isChecked(), ref_field=self.ref_field.isChecked(),
            ref_strength=self.ref_strength.value(), streaks=self.streaks.isChecked(),
            mast=self.mast.isChecked(), poles=self.poles.isChecked(),
            hud=self.hud.isChecked(), smoke=self.smoke.isChecked(),
            plume_gain=self.gain.value(), fov=self.fov.value())
