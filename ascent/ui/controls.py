"""Control panel (buttons, toggles, input boxes) and the numeric readouts."""
from PySide6 import QtCore, QtWidgets

from .geometry import CAMERA_MODES


def _spin(lo, hi, value, step, decimals=2, suffix=""):
    box = QtWidgets.QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(suffix)
    return box


class ControlPanel(QtWidgets.QWidget):
    startPauseToggled = QtCore.Signal(bool)
    stepClicked = QtCore.Signal()
    resetClicked = QtCore.Signal()
    exportClicked = QtCore.Signal()
    loadMotorClicked = QtCore.Signal()
    clearMotorClicked = QtCore.Signal()
    liveChanged = QtCore.Signal()          # any live setting changed
    cameraChanged = QtCore.Signal(str)
    trailToggled = QtCore.Signal(bool)
    markersToggled = QtCore.Signal(bool)

    def __init__(self):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._run_group())
        layout.addWidget(self._motor_group())
        layout.addWidget(self._rocket_group())
        layout.addWidget(self._control_group())
        layout.addWidget(self._actuator_group())
        layout.addWidget(self._environment_group())
        layout.addWidget(self._view_group())
        layout.addStretch(1)
        self._connect_live()

    # ---- groups ----------------------------------------------------------
    def _run_group(self):
        box = QtWidgets.QGroupBox("Run")
        v = QtWidgets.QVBoxLayout(box)
        row = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("Start")
        self.btn_start.setCheckable(True)
        self.btn_step = QtWidgets.QPushButton("Step 0.1 s")
        self.btn_reset = QtWidgets.QPushButton("Reset")
        for b in (self.btn_start, self.btn_step, self.btn_reset):
            row.addWidget(b)
        v.addLayout(row)
        self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.speed_slider.setRange(0, 40)
        self.speed_slider.setValue(20)
        self.speed_label = QtWidgets.QLabel("Speed 1.00x")
        v.addWidget(self.speed_label)
        v.addWidget(self.speed_slider)
        self.btn_export = QtWidgets.QPushButton("Export CSV...")
        v.addWidget(self.btn_export)

        self.btn_start.toggled.connect(self._on_start_toggled)
        self.btn_step.clicked.connect(lambda *_: self.stepClicked.emit())
        self.btn_reset.clicked.connect(lambda *_: self.resetClicked.emit())
        self.btn_export.clicked.connect(lambda *_: self.exportClicked.emit())
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        return box

    def _motor_group(self):
        box = QtWidgets.QGroupBox("Motor thrust curve (applies on Reset)")
        v = QtWidgets.QVBoxLayout(box)
        self.motor_label = QtWidgets.QLabel("Constant thrust (set under Rocket)")
        self.motor_label.setWordWrap(True)
        row = QtWidgets.QHBoxLayout()
        self.btn_load_motor = QtWidgets.QPushButton("Load .eng / .csv...")
        self.btn_clear_motor = QtWidgets.QPushButton("Use constant thrust")
        row.addWidget(self.btn_load_motor)
        row.addWidget(self.btn_clear_motor)
        v.addWidget(self.motor_label)
        v.addLayout(row)
        self.btn_load_motor.clicked.connect(lambda *_: self.loadMotorClicked.emit())
        self.btn_clear_motor.clicked.connect(lambda *_: self.clearMotorClicked.emit())
        return box

    def _rocket_group(self):
        box = QtWidgets.QGroupBox("Launch and constant motor (applies on Reset)")
        f = QtWidgets.QFormLayout(box)
        self.thrust = _spin(5.0, 20000.0, 1200.0, 50.0, 0, " N")
        self.burn_time = _spin(0.2, 60.0, 6.0, 0.5, 1, " s")
        self.isp = _spin(30.0, 400.0, 220.0, 5.0, 0, " s")
        self.elevation = _spin(10.0, 90.0, 90.0, 1.0, 1, " deg")
        self.azimuth = _spin(-180.0, 180.0, 0.0, 5.0, 0, " deg")
        for label, w in (("Thrust", self.thrust), ("Burn time", self.burn_time),
                         ("Specific impulse", self.isp),
                         ("Launch elevation", self.elevation),
                         ("Launch azimuth", self.azimuth)):
            f.addRow(label, w)
        return box

    def _control_group(self):
        box = QtWidgets.QGroupBox("Guidance and control (live)")
        f = QtWidgets.QFormLayout(box)
        self.ctrl_on = QtWidgets.QCheckBox("Controller on")
        self.ctrl_on.setChecked(True)
        self.kp = _spin(0.0, 5.0, 0.30, 0.05, 2)
        self.ki = _spin(0.0, 1.0, 0.02, 0.01, 3)
        self.kd = _spin(0.0, 2.0, 0.08, 0.01, 3)
        self.po_start = _spin(0.0, 60.0, 1.0, 0.5, 1, " s")
        self.po_end = _spin(0.1, 600.0, 5.0, 0.5, 1, " s")
        self.po_final = _spin(5.0, 90.0, 80.0, 1.0, 1, " deg")
        f.addRow(self.ctrl_on)
        for label, w in (("Kp", self.kp), ("Ki", self.ki), ("Kd", self.kd),
                         ("Pitch-over start", self.po_start),
                         ("Pitch-over end", self.po_end),
                         ("Final elevation", self.po_final)):
            f.addRow(label, w)
        return box

    def _actuator_group(self):
        box = QtWidgets.QGroupBox("Gimbal actuator (live)")
        f = QtWidgets.QFormLayout(box)
        self.g_limit = _spin(1.0, 30.0, 8.0, 0.5, 1, " deg")
        self.g_rate = _spin(10.0, 500.0, 60.0, 5.0, 0, " deg/s")
        self.g_tau = _spin(1.0, 500.0, 50.0, 5.0, 0, " ms")
        self.g_delay = _spin(0.0, 200.0, 20.0, 5.0, 0, " ms")
        f.addRow("Angle limit", self.g_limit)
        f.addRow("Rate limit", self.g_rate)
        f.addRow("Lag time constant", self.g_tau)
        f.addRow("Dead time (5 ms steps)", self.g_delay)
        return box

    def _environment_group(self):
        box = QtWidgets.QGroupBox("Environment and sensors (live)")
        f = QtWidgets.QFormLayout(box)
        self.isa = QtWidgets.QCheckBox("ISA atmosphere (off = constant density)")
        self.isa.setChecked(True)
        self.aero = QtWidgets.QCheckBox("Aerodynamics")
        self.aero.setChecked(True)
        self.noise = QtWidgets.QCheckBox("Sensor noise")
        self.noise.setChecked(True)
        self.wind_e = _spin(-50.0, 50.0, 0.0, 1.0, 1, " m/s")
        self.wind_n = _spin(-50.0, 50.0, 0.0, 1.0, 1, " m/s")
        for w in (self.isa, self.aero, self.noise):
            f.addRow(w)
        f.addRow("Wind (toward east)", self.wind_e)
        f.addRow("Wind (toward north)", self.wind_n)
        self.crash_speed = _spin(1.0, 500.0, 10.0, 1.0, 0, " m/s")
        f.addRow("Explode above", self.crash_speed)
        return box

    def _view_group(self):
        box = QtWidgets.QGroupBox("View")
        f = QtWidgets.QFormLayout(box)
        self.camera = QtWidgets.QComboBox()
        self.camera.addItems(list(CAMERA_MODES))
        self.trail = QtWidgets.QCheckBox("Show flight path")
        self.trail.setChecked(True)
        f.addRow("Camera", self.camera)
        f.addRow(self.trail)
        self.camera.currentTextChanged.connect(lambda text: self.cameraChanged.emit(text))
        self.trail.toggled.connect(lambda flag: self.trailToggled.emit(flag))
        self.markers = QtWidgets.QCheckBox("Show CG (green) and CP (blue)")
        self.markers.setChecked(True)
        f.addRow(self.markers)
        self.markers.toggled.connect(lambda flag: self.markersToggled.emit(flag))
        return box

    def _connect_live(self):
        for w in (self.kp, self.ki, self.kd, self.po_start, self.po_end, self.po_final,
                  self.wind_e, self.wind_n, self.g_limit, self.g_rate, self.g_tau,
                  self.g_delay, self.crash_speed):
            w.valueChanged.connect(lambda *_: self.liveChanged.emit())
        for w in (self.ctrl_on, self.isa, self.aero, self.noise):
            w.toggled.connect(lambda *_: self.liveChanged.emit())

    # ---- slots / helpers ----------------------------------------------------
    def _on_start_toggled(self, checked):
        self.btn_start.setText("Pause" if checked else "Start")
        self.startPauseToggled.emit(checked)

    def _on_speed_changed(self, _value):
        self.speed_label.setText(f"Speed {self.speed():.2f}x")

    def speed(self):
        """Simulated seconds per real second: 0.1x ... 10x on a log scale."""
        return 10.0 ** ((self.speed_slider.value() - 20) / 20.0)

    def set_running(self, running):
        self.btn_start.blockSignals(True)
        self.btn_start.setChecked(running)
        self.btn_start.setText("Pause" if running else "Start")
        self.btn_start.blockSignals(False)

    def set_motor_info(self, text, loaded, isp_derived):
        """Show the motor summary and grey out the inputs a loaded file replaces."""
        self.motor_label.setText(text)
        self.thrust.setEnabled(not loaded)
        self.burn_time.setEnabled(not loaded)
        self.isp.setEnabled(not (loaded and isp_derived))

    def rocket_settings(self):
        return {"thrust": self.thrust.value(), "burn_time": self.burn_time.value(),
                "isp": self.isp.value(), "elevation": self.elevation.value(),
                "azimuth": self.azimuth.value()}

    def live_settings(self):
        return {"controller": self.ctrl_on.isChecked(), "kp": self.kp.value(),
                "ki": self.ki.value(), "kd": self.kd.value(),
                "po_start": self.po_start.value(), "po_end": self.po_end.value(),
                "po_final": self.po_final.value(), "isa": self.isa.isChecked(),
                "aero": self.aero.isChecked(), "noise": self.noise.isChecked(),
                "wind_e": self.wind_e.value(), "wind_n": self.wind_n.value(),
                "g_limit": self.g_limit.value(), "g_rate": self.g_rate.value(),
                "g_tau_ms": self.g_tau.value(), "g_delay_ms": self.g_delay.value(),
                "crash_speed": self.crash_speed.value()}
    
    def apply_control(self, c):
        """Load a rocket's recommended control settings into the Flight tab (None = no change)."""
        if not c:
            return
        widgets = {"kp": self.kp, "ki": self.ki, "kd": self.kd, "po_start": self.po_start,
                   "po_end": self.po_end, "po_final": self.po_final, "g_limit": self.g_limit,
                   "g_rate": self.g_rate, "g_tau_ms": self.g_tau, "g_delay_ms": self.g_delay}
        for key, w in widgets.items():
            if key in c:
                w.blockSignals(True)
                w.setValue(float(c[key]))
                w.blockSignals(False)
        self.liveChanged.emit()

class Readouts(QtWidgets.QGroupBox):
    FIELDS = ["Time", "Phase", "Altitude", "Speed", "Mach", "Drag coeff. Cd",
              "Angle of attack", "Thrust", "Mass", "CG from nose", "Static margin",
              "Apogee"]

    def __init__(self):
        super().__init__("Flight data")
        form = QtWidgets.QFormLayout(self)
        self.labels = {}
        for name in self.FIELDS:
            label = QtWidgets.QLabel("-")
            label.setStyleSheet("font-family: monospace;")
            form.addRow(name, label)
            self.labels[name] = label

    def show_state(self, snap, apogee, phase):
        L = self.labels
        L["Time"].setText(f"{snap['t']:.2f} s")
        L["Phase"].setText(phase)
        L["Altitude"].setText(f"{snap['altitude']:.1f} m")
        L["Speed"].setText(f"{snap['speed']:.1f} m/s")
        L["Mach"].setText(f"{snap['mach']:.2f}")
        L["Angle of attack"].setText(f"{snap['alpha_deg']:.1f} deg")
        L["Thrust"].setText(f"{snap['thrust']:.0f} N")
        L["Mass"].setText(f"{snap['mass']:.2f} kg")
        L["CG from nose"].setText(f"{snap['cg_x']:.3f} m")
        L["Static margin"].setText(f"{snap['static_margin']:.2f} cal")
        L["Drag coeff. Cd"].setText(f"{snap['cd']:.2f}")
        L["Apogee"].setText(f"{apogee:.1f} m")

    def apply_control(self, c):
        """Load a rocket's recommended control settings into the Flight tab (None = no change)."""
        if not c:
            return
        widgets = {"kp": self.kp, "ki": self.ki, "kd": self.kd, "po_start": self.po_start,
                   "po_end": self.po_end, "po_final": self.po_final, "g_limit": self.g_limit,
                   "g_rate": self.g_rate, "g_tau_ms": self.g_tau, "g_delay_ms": self.g_delay}
        for key, w in widgets.items():
            if key in c:
                w.blockSignals(True)
                w.setValue(float(c[key]))
                w.blockSignals(False)
        self.liveChanged.emit()