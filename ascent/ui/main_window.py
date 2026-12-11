"""Main window: builds the simulation, runs the timer loop, feeds the views."""
import time

import numpy as np
from PySide6 import QtCore, QtWidgets
from ..engine import earth
from ..engine.atmosphere import G0
from ..engine.blocks.actuators import GimbalActuator
from ..engine.blocks.controller import PIDAttitudeController, PitchProgram
from ..engine.blocks.estimator import PassThroughEstimator
from ..engine.blocks.sensors import SensorSuite
from ..engine.plant import Plant
from ..engine.quaternion import q_normalize, q_to_R
from ..engine.rocket import Environment, ThrustCurve
from ..engine.rocket_io import (DEFAULT_PRESET, PRESETS, load_definition,
                                motor_from_definition, params_from_definition,
                                save_definition)
from .scene.scene3d import Scene3D
from ..engine.simulation import Simulation
from ..engine.thrust_io import load_motor
from .appearance_panel import AppearancePanel
from .controls import ControlPanel, Readouts
from .geometry import flight_phase
from .rocket_editor import RocketEditor
from .telemetry import TelemetryPanel
from .visuals import interpolate_state

PHYSICS_STEP = 0.005        # s; every sensor/controller rate divides evenly into this
FRAME_MS = 16               # ~60 frames per second
STEP_BUTTON_SECONDS = 0.1
PLOT_INTERVAL = 0.05        # s of simulated time between plotted points


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ASCENT - rocket flight simulator")
        self.controls = ControlPanel()
        self.readouts = Readouts()
        start = PRESETS[DEFAULT_PRESET]()
        self.rocket_editor = RocketEditor(start)
        self.controls.apply_control(start.get("control"))
        self.appearance = AppearancePanel()
        self._running = False
        self._accum = 0.0
        self._last_plot_t = -1.0
        self._last_vis_t = 0.0
        self._motor = None
        self._exploded = False
        self._prev_x = None            # state before the most recent physics step

        self.sim = self._build_simulation()
        self._apply_live_settings()
        self.scene = Scene3D(self.sim.plant.params, self.rocket_editor.definition())
        self.telemetry = TelemetryPanel()
        self._layout()
        self._connect()
        self._on_appearance()
        self._update_motor_label()
        self._refresh_rocket_summary()

        self._last_tick = time.perf_counter()
        self._record_sample()
        self._update_views()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(FRAME_MS)

    # ---- construction ---------------------------------------------------------
    def _layout(self):
        def scrolled(widget):
            area = QtWidgets.QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(widget)
            return area

        tabs = QtWidgets.QTabWidget()
        tabs.addTab(scrolled(self.controls), "Flight")
        tabs.addTab(scrolled(self.rocket_editor), "Rocket")
        tabs.addTab(scrolled(self.appearance), "Appearance")
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(tabs, 1)
        lv.addWidget(self.readouts)
        left.setMinimumWidth(380)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.scene.view)
        splitter.addWidget(self.telemetry)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        self.setCentralWidget(splitter)

    def _connect(self):
        c = self.controls
        c.startPauseToggled.connect(self._on_start_pause)
        c.stepClicked.connect(self._step_once)
        c.resetClicked.connect(self._reset)
        c.exportClicked.connect(self._export_csv)
        c.loadMotorClicked.connect(self._load_motor)
        c.clearMotorClicked.connect(self._clear_motor)
        c.liveChanged.connect(self._apply_live_settings)
        c.cameraChanged.connect(self._on_camera)
        c.trailToggled.connect(self.scene.set_trail_visible)
        c.markersToggled.connect(self.scene.set_markers_visible)
        e = self.rocket_editor
        e.edited.connect(self._refresh_rocket_summary)
        e.loadClicked.connect(self._load_rocket)
        e.saveClicked.connect(self._save_rocket)
        e.presetRequested.connect(self._load_preset)
        self.appearance.changed.connect(self._on_appearance)

    def _on_appearance(self):
        self.scene.apply_appearance(self.appearance.settings())

    def _make_params(self, definition):
        """Rocket definition + motor choice -> RocketParams (may raise ValueError).
        Priority: a loaded motor file, then the rocket's own motor, then constant thrust."""
        s = self.controls.rocket_settings()
        engine_model = False
        if self._motor is not None:
            curve = self._motor.curve
            isp = self._motor.effective_isp() or s["isp"]
        else:
            own = motor_from_definition(definition)
            if own is not None:
                curve, isp = own
                engine_model = True
            else:
                curve = ThrustCurve.constant(s["thrust"], s["burn_time"])
                isp = s["isp"]
        return params_from_definition(definition, curve, isp, use_engine_model=engine_model)
    
    def _build_simulation(self):
        s = self.controls.rocket_settings()
        live = self.controls.live_settings()
        params = self._make_params(self.rocket_editor.definition())
        self._thrust_peak = (float(np.max(params.thrust_curve.thrusts))
                             * (1.0 + params.thrust_vac_gain))
        plant = Plant(params, Environment())
        program = PitchProgram([0.0, max(live["po_start"], 0.01),
                                max(live["po_end"], live["po_start"] + 0.02)],
                               [s["elevation"], s["elevation"], live["po_final"]],
                               s["azimuth"])
        controller = PIDAttitudeController(program, kp=live["kp"], ki=live["ki"],
                                           kd=live["kd"])
        return Simulation(plant, SensorSuite(seed=0), PassThroughEstimator(), controller,
                          GimbalActuator(), h=PHYSICS_STEP,
                          elevation_deg=s["elevation"], azimuth_deg=s["azimuth"])

    def _apply_live_settings(self):
        c = self.controls.live_settings()
        sim = self.sim
        ctrl = sim.controller
        ctrl.kp, ctrl.ki, ctrl.kd = c["kp"], c["ki"], c["kd"]
        t0 = max(c["po_start"], 0.01)
        t1 = max(c["po_end"], t0 + 0.02)
        el0 = sim.elevation_deg
        ctrl.program = PitchProgram([0.0, t0, t1], [el0, el0, c["po_final"]],
                                    sim.azimuth_deg)
        sim.controller_enabled = c["controller"]
        sim.crash_speed = c["crash_speed"]
        act = sim.actuator
        act.limit = np.radians(c["g_limit"])
        act.rate_limit = np.radians(c["g_rate"])
        act.tau = max(c["g_tau_ms"], 1.0) / 1000.0
        act.delay = c["g_delay_ms"] / 1000.0
        env = sim.plant.env
        env.use_isa = c["isa"]
        env.aero_enabled = c["aero"]
        env.wind = np.array([c["wind_e"], c["wind_n"], 0.0])
        sim.sensors.noise_enabled = c["noise"]

    # ---- motor ----------------------------------------------------------------
    def _update_motor_label(self):
        p = self.sim.plant.params
        tw = float(np.max(p.thrust_curve.thrusts)) / (p.initial_mass * G0)
        if self._motor is not None:
            m = self._motor
            text = (f"{m.name}: {m.total_impulse:.1f} N s total, burn {m.burn_time:.2f} s, "
                    f"peak {m.peak_thrust:.0f} N, average {m.average_thrust:.0f} N. "
                    f"Peak thrust / weight at liftoff: {tw:.2f}")
            if tw < 1.0:
                text += " (too low to lift off: reduce the component masses in the Rocket tab)"
            self.controls.set_motor_info(text, True, m.propellant_mass is not None)
            return
        try:
            own = motor_from_definition(self.rocket_editor.definition())
        except ValueError:
            own = None
        if own is not None:
            curve, isp = own
            text = (f"Motor from the rocket file: {curve.thrusts.max() / 1e3:,.0f} kN at sea level, "
                    f"Isp {isp:.0f} s. Peak thrust / weight at liftoff: {tw:.2f}")
            self.controls.set_motor_info(text, True, True)
        else:
            self.controls.set_motor_info(
                f"Constant thrust. Peak thrust / weight at liftoff: {tw:.1f}", False, False)
            
    def _load_motor(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load thrust curve", "", "Thrust curves (*.eng *.csv *.txt);;All files (*)")
        if not path:
            return
        try:
            motor = load_motor(path)
        except (OSError, ValueError) as err:
            QtWidgets.QMessageBox.warning(self, "Could not load motor", str(err))
            return
        self._motor = motor
        self._reset()

    def _clear_motor(self):
        self._motor = None
        self._reset()

    # ---- rocket definition ------------------------------------------------------
    def _refresh_rocket_summary(self):
        try:
            p = self._make_params(self.rocket_editor.definition())
        except ValueError as err:
            self.rocket_editor.set_summary(f"Invalid rocket: {err}")
            return
        x0, I0 = p.mass_properties(p.initial_mass)
        x1, I1 = p.mass_properties(p.dry_mass)
        _, _, cp_slow = p.aero_at(0.0)
        cps = [p.aero_at(m)[2] for m in np.linspace(0.0, 6.0, 61)]
        margin_lo = (min(cps) - max(x0, x1)) / p.diameter       # worst case over Mach and burn
        text = (f"Dry mass        {p.dry_mass:.2f} kg\n"
                f"Propellant      {p.propellant_mass:.2f} kg\n"
                f"CG from nose    {x0:.3f} m launch, {x1:.3f} m burnout\n"
                f"CP from nose    {cp_slow:.3f} m (Mach 0), "
                f"{min(cps):.3f} to {max(cps):.3f} m over Mach 0-6\n"
                f"Static margin   {(cp_slow - x0) / p.diameter:.2f} cal at launch, "
                f"worst case {margin_lo:.2f} cal\n"
                f"Pitch inertia   {I0[1, 1]:.2f} kg m^2 launch, {I1[1, 1]:.2f} burnout")
        if margin_lo < 0.0:
            text += ("\nUNSTABLE without active control (CP is ahead of the CG for part of the "
                     "flight). This needs thrust vectoring, as on Falcon 9.")
        elif margin_lo < 1.0:
            text += "\nWARNING: static margin falls below 1 caliber somewhere in the flight"
        self.rocket_editor.set_summary(text)

    def _load_preset(self, name):
        definition = PRESETS[name]()
        try:
            self._make_params(definition)
        except ValueError as err:
            QtWidgets.QMessageBox.warning(self, "Could not load preset", str(err))
            return
        self.rocket_editor.set_definition(definition)
        self.controls.apply_control(definition.get("control"))
        self._reset()

    def _load_rocket(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load rocket", "", "Rocket files (*.json);;All files (*)")
        if not path:
            return
        try:
            definition = load_definition(path)
            self._make_params(definition)                  # validate before accepting
            self.rocket_editor.set_definition(definition)
            self.controls.apply_control(definition.get("control"))
        except (OSError, ValueError, KeyError, TypeError) as err:
            QtWidgets.QMessageBox.warning(self, "Could not load rocket", str(err))
            return
        self._reset()

    def _save_rocket(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save rocket", "rocket.json", "Rocket files (*.json)")
        if not path:
            return
        try:
            save_definition(self.rocket_editor.definition(), path)
        except (OSError, ValueError) as err:
            QtWidgets.QMessageBox.warning(self, "Could not save rocket", str(err))

    # ---- run control ------------------------------------------------------------
    def _set_running(self, running):
        self._running = running
        self.controls.set_running(running)

    def _on_start_pause(self, checked):
        if checked and self.sim.landed:
            self._reset()
        if checked:
            self._prev_x = self.sim.x.copy()
        self._set_running(checked)

    def _reset(self):
        self._set_running(False)
        try:
            sim = self._build_simulation()
        except ValueError as err:
            QtWidgets.QMessageBox.warning(self, "Cannot build the rocket", str(err))
            return
        self.sim = sim
        self._apply_live_settings()
        self.scene.set_rocket(sim.plant.params, self.rocket_editor.definition())
        self._accum = 0.0
        self._last_plot_t = -1.0
        self._last_vis_t = 0.0
        self._exploded = False
        self._prev_x = None
        self.telemetry.clear_data()
        self.scene.clear_trail()
        self.scene.reset_effects()
        self._update_motor_label()
        self._refresh_rocket_summary()
        self._record_sample()
        self._update_views()

    def _step_once(self):
        n = int(round(STEP_BUTTON_SECONDS / self.sim.h))
        for _ in range(n):
            if self.sim.landed:
                break
            self.sim.step()
        self._maybe_explode()
        self._record_sample()
        self._update_views()

    def _on_camera(self, name):
        self.scene.set_camera_mode(name)
        self._update_views()

    def _maybe_explode(self):
        sim = self.sim
        if sim.crashed and not self._exploded:
            self._exploded = True
            energy = 0.5 * float(sim.x[13]) * sim.impact_speed ** 2
            p = sim.impact_point
            self.scene.trigger_explosion(float(p[0]), float(p[1]), energy,
                                         sim.plant.params.length)

    # ---- the loop ------------------------------------------------------------
    def _tick(self):
        now = time.perf_counter()
        dt_real = min(now - self._last_tick, 0.1)
        self._last_tick = now
        if self._running and not self.sim.landed:
            self._accum += dt_real * self.controls.speed()
            deadline = now + 0.012                  # never block the window longer than this
            h = self.sim.h
            while self._accum >= h and not self.sim.landed:
                self._prev_x = self.sim.x.copy()
                self.sim.step()
                self._accum -= h
                if time.perf_counter() > deadline:
                    break
            if self._accum > 0.2:                   # cannot keep up: drop the backlog
                self._accum = 0.0
            self._maybe_explode()
            if self.sim.t - self._last_plot_t >= PLOT_INTERVAL - 1e-9 or self.sim.landed:
                self._record_sample()
            if self.sim.landed:
                self._set_running(False)
        self.scene.update_effects(dt_real)          # the explosion plays in real time
        self._update_views()

    # ---- feeding the views ------------------------------------------------------
    def _record_sample(self):
        sim = self.sim
        snap = sim.snapshot()
        x = snap["x"]
        est = sim.est
        if est is not None:
            alt_est = earth.altitude(est.r)
            R_est = q_to_R(q_normalize(est.q))
            elev_est = float(np.degrees(np.arcsin(np.clip(
                np.dot(R_est[:, 0], earth.up(est.r)), -1.0, 1.0))))
        else:
            alt_est = elev_est = np.nan
        prog = sim.controller.program
        row = {
            "t": snap["t"], "alt": snap["altitude"], "alt_est": alt_est,
            "speed": snap["speed"], "elev": snap["elevation_deg"], "elev_est": elev_est,
            "elev_prog": float(np.interp(snap["t"], prog.times, prog.elevations_deg)),
            "gp": float(np.degrees(snap["u"][0])), "gy": float(np.degrees(snap["u"][1])),
            "alpha": snap["alpha_deg"],
            "wq": float(np.degrees(x[11])), "wr": float(np.degrees(x[12])),
            "thrust": snap["thrust"], "mass": snap["mass"],
            "cg": snap["cg_x"], "margin": snap["static_margin"],
            "cd": snap["cd"], "mach": snap["mach"],
        }
        self.telemetry.add_point(row)
        self.telemetry.refresh()
        self.scene.add_trail_point(x[0:3])
        self._last_plot_t = sim.t

    def _render_state(self):
        """State and time to draw. While running, blend the last two physics states by how far
        real time has got into the next step, so motion is smooth instead of lurching in
        whole 5 ms steps."""
        sim = self.sim
        if self._running and not sim.landed and self._prev_x is not None:
            alpha = float(np.clip(self._accum / sim.h, 0.0, 1.0))
            return (interpolate_state(self._prev_x, sim.x, alpha),
                    sim.t - sim.h * (1.0 - alpha))
        return sim.x.copy(), sim.t

    def _update_views(self):
        sim = self.sim
        snap = sim.snapshot()
        x, t_render = self._render_state()
        R = q_to_R(q_normalize(x[6:10]))
        dt = max(t_render - self._last_vis_t, 0.0)      # smooth time since the last frame
        self._last_vis_t = t_render
        self.scene.set_state(x[0:3], R, snap["thrust"], self._thrust_peak, dt,
                             x[3:6], sim.plant.env.wind, snap["cg_x"], snap["x_cp"],
                             snap["pressure"], snap["density"])
        self.scene.update_hud(snap)
        self.readouts.show_state(snap, sim.apogee, flight_phase(snap))
    # ---- export -------------------------------------------------------------
    def _export_csv(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export flight data", "flight.csv", "CSV files (*.csv)")
        if not path:
            return
        h = self.sim.history()
        data = np.column_stack([h["t"], h["x"], h["u"], h["cmd"]])
        cols = ["t", "x", "y", "z", "vx", "vy", "vz", "qw", "qx", "qy", "qz",
                "wx", "wy", "wz", "mass", "gimbal_pitch", "gimbal_yaw",
                "cmd_pitch", "cmd_yaw"]
        np.savetxt(path, data, delimiter=",", header=",".join(cols), comments="")

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)