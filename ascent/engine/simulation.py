"""The closed loop: sensors -> estimator -> controller -> actuator -> plant."""
import numpy as np

from . import earth
from .atmosphere import G0
from .forces import ambient_pressure, gravity_accel
from .integrator import rk4_step
from .plant import Plant
from .quaternion import q_from_axis_angle, q_mul, q_normalize, q_to_R
from .rigidbody import normalize_state, pack
from .rocket import Environment, RocketParams
from .blocks.actuators import GimbalActuator
from .blocks.controller import PIDAttitudeController, PitchProgram
from .blocks.estimator import PassThroughEstimator
from .blocks.sensors import SensorSuite


def initial_state(params, elevation_deg=90.0, azimuth_deg=0.0):
    """On the pad, at rest. The nozzle sits at the launch point (the origin, on the ground)
    and the rocket points at the given elevation and azimuth, so the CG starts one
    engine-arm along its axis."""
    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    q = q_mul(q_from_axis_angle([0, 0, 1], az), q_from_axis_angle([0, 1, 0], -el))
    direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    arm = params.length - params.mass_properties(params.initial_mass)[0]
    return pack(arm * direction, np.zeros(3), q, np.zeros(3), params.initial_mass)


class Simulation:
    def __init__(self, plant, sensors, estimator, controller, actuator,
                 h=0.002, log_every=5, elevation_deg=90.0, azimuth_deg=0.0,
                 t_max=600.0, crash_speed=10.0):
        self.plant = plant
        self.sensors = sensors
        self.estimator = estimator
        self.controller = controller
        self.actuator = actuator
        self.h = h
        self.log_every = log_every
        self.elevation_deg = elevation_deg
        self.azimuth_deg = azimuth_deg
        self.t_max = t_max
        self.crash_speed = crash_speed      # m/s; hitting the ground faster than this is a crash
        self.controller_enabled = True        # toggle live from the GUI
        self.reset()

    def reset(self):
        self.t = 0.0
        self.steps = 0
        self.x = initial_state(self.plant.params, self.elevation_deg, self.azimuth_deg)
        self.u = np.zeros(2)                  # gimbal angles actually applied
        self.cmd = np.zeros(2)                # gimbal angles commanded
        self.meas = None
        self.est = None
        self.on_pad = True
        self.release_time = None
        self.landed = False
        self.crashed = False
        self.impact_speed = 0.0
        self.impact_point = np.zeros(3)
        self.apogee = 0.0
        for block in (self.sensors, self.estimator, self.controller, self.actuator):
            block.reset()
        self._t_log, self._x_log, self._u_log, self._cmd_log = [], [], [], []
        self._record()

    def _record(self):
        self._t_log.append(self.t)
        self._x_log.append(self.x.copy())
        self._u_log.append(self.u.copy())
        self._cmd_log.append(self.cmd.copy())

    def mission_time(self):
        """Seconds since liftoff; negative while the rocket is still held on the pad."""
        t0 = self.release_time if self.release_time is not None else self.plant.params.hold_until
        return self.t - t0

    def step(self):
        if self.landed:
            return
        t, h, p = self.t, self.h, self.plant.params

        # 1. Sensors (each at its own rate), then estimator + controller at control rate.
        self.meas = self.sensors.update(t, self.x)
        if self.controller.due(t):
            self.est = self.estimator.update(self.meas)
            if self.controller_enabled:
                self.cmd = self.controller.update(t, self.est)
            else:
                self.cmd = np.zeros(2)

        # 2. Actuator moves towards the command.
        self.u = self.actuator.step(self.cmd, h)

        # 3. Plant. The rocket is held on the pad until the hold-down time has passed AND
        #    the thrust exceeds the weight.
        m = self.x[13]
        p_amb = ambient_pressure(earth.altitude(self.x[0:3]), self.plant.env)
        thrust = self.plant.thrust(t, m, p_amb)
        if self.on_pad and t >= p.hold_until - 1e-9 and thrust / m > gravity_accel(0.0):
            self.on_pad = False
            self.release_time = t
        if self.on_pad:
            isp = self.plant.specific_impulse(p_amb)
            self.x[13] = max(m - thrust / (isp * G0) * h, p.dry_mass)   # propellant burns
        else:
            u = self.u
            self.x = normalize_state(
                rk4_step(lambda tt, xx: self.plant.derivatives(tt, xx, u), t, self.x, h))

        if not np.all(np.isfinite(self.x)):
            raise RuntimeError(f"state became NaN or infinite at t = {t:.3f} s")

        self.steps += 1
        self.t = self.steps * h
        self.apogee = max(self.apogee, earth.altitude(self.x[0:3]))
        if not self.on_pad and self.t > 1.0:
            self._check_landing()
        if self.steps % self.log_every == 0 or self.landed:
            self._record()

    def _check_landing(self):
        """The rocket lands when its lowest point (nose or tail) reaches the ground while
        it is still moving down."""
        r, v = self.x[0:3], self.x[3:6]
        params = self.plant.params
        x_cg = params.mass_properties(self.x[13])[0]
        R = q_to_R(q_normalize(self.x[6:10]))
        tail = r + R @ np.array([-(params.length - x_cg), 0.0, 0.0])
        nose = r + R @ np.array([x_cg, 0.0, 0.0])
        a_tail, a_nose = earth.altitude(tail), earth.altitude(nose)
        a_low, low = (a_tail, tail) if a_tail <= a_nose else (a_nose, nose)
        if a_low <= 0.0 and float(np.dot(v, earth.up(low))) < 0.0:
            self.landed = True
            self.impact_point = low.copy()
            self.impact_speed = float(np.linalg.norm(v))
            self.crashed = self.impact_speed > self.crash_speed

    def run(self, t_end=None):
        t_end = self.t_max if t_end is None else t_end
        while not self.landed and self.t < t_end:
            self.step()
        return self.history()

    def history(self):
        return {"t": np.array(self._t_log), "x": np.array(self._x_log),
                "u": np.array(self._u_log), "cmd": np.array(self._cmd_log)}

    def snapshot(self):
        """Current state plus readable telemetry (what the GUI reads)."""
        return {"t": self.t, "x": self.x.copy(), "u": self.u.copy(),
                "landed": self.landed, "on_pad": self.on_pad,
                "crashed": self.crashed, "impact_speed": self.impact_speed,
                "mission_time": self.mission_time(),
                **self.plant.telemetry(self.t, self.x, self.u)}


def make_default_simulation(elevation_deg=90.0, azimuth_deg=0.0, noise=True,
                            controller=True, h=0.002, seed=0, wind=(0.0, 0.0, 0.0),
                            program=None, params=None, crash_speed=10.0,
                            controller_gains=None, actuator=None):
    params = params or RocketParams()
    env = Environment(wind=np.array(wind, dtype=float))
    plant = Plant(params, env)
    sensors = SensorSuite(seed=seed, noise_enabled=noise)
    estimator = PassThroughEstimator()
    program = program or PitchProgram.hold(90.0, azimuth_deg)
    kp, ki, kd = controller_gains or (0.3, 0.02, 0.08)
    ctrl = PIDAttitudeController(program, kp=kp, ki=ki, kd=kd)
    actuator = actuator or GimbalActuator()
    sim = Simulation(plant, sensors, estimator, ctrl, actuator, h=h,
                     elevation_deg=elevation_deg, azimuth_deg=azimuth_deg)
    sim.controller_enabled = controller
    sim.crash_speed = crash_speed
    return sim
