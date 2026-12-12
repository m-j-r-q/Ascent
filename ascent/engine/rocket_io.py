"""Rocket definitions as JSON: geometry, aerodynamics, components, propellant, appearance."""
import copy
import json
from pathlib import Path
import os
from .aero import AeroTable
from .falcon9 import falcon9_definition
from .massmodel import Component, Grain, MassModel
from .rocket import RocketParams, ThrustCurve

# Appearance of a rocket that has no "visual" section: red ogive nose, white body, four fins.
GENERIC_VISUAL = {
    "sections": [
        {"name": "Nose cone", "x0": 0.0, "x1": 0.16, "r0": 0.0, "r1": 1.0,
         "shape": "ogive", "color": "#d92626"},
        {"name": "Body", "x0": 0.16, "x1": 1.0, "r0": 1.0, "r1": 1.0,
         "shape": "straight", "color": "#e6e6f0"},
    ],
    "fins": {"count": 4, "root": 0.22, "tip": 0.08, "span": 1.07, "sweep": 0.12,
             "color": "#40404f"},
}


def default_definition():
    """Illustrative small sounding rocket, about 20 kg dry. Positions are from the nose tip."""
    return {
        "name": "Sounding rocket (default)",
        "length": 2.5, "diameter": 0.15, "x_cp": 1.9,
        "cd": 0.5, "cn_alpha": 12.0, "cmq": 10.0,
        "aero": {
            "mach": [0.0, 0.6, 0.9, 1.1, 1.5, 2.5, 4.0],
            "cd": [0.45, 0.46, 0.60, 0.78, 0.65, 0.48, 0.40],
            "cn_alpha": [12.0, 12.3, 13.5, 14.5, 13.0, 11.0, 9.5],
            "x_cp": [1.90, 1.90, 1.88, 1.84, 1.86, 1.90, 1.92],
        },
        "components": [
            {"name": "Nose cone", "mass": 1.5, "x": 0.20, "shape": "shell",
             "length": 0.4, "radius": 0.075},
            {"name": "Payload and avionics", "mass": 4.0, "x": 0.70, "shape": "solid",
             "length": 0.4, "radius": 0.07},
            {"name": "Body tube", "mass": 5.0, "x": 1.45, "shape": "shell",
             "length": 2.1, "radius": 0.075},
            {"name": "Motor casing", "mass": 4.5, "x": 1.95, "shape": "shell",
             "length": 0.9, "radius": 0.065},
            {"name": "Fins", "mass": 2.0, "x": 2.25, "shape": "point",
             "length": 0.0, "radius": 0.0},
            {"name": "Gimbal mount and servos", "mass": 3.0, "x": 2.30, "shape": "point",
             "length": 0.0, "radius": 0.0},
        ],
        "grain": {"x_front": 1.5, "length": 0.8, "outer_radius": 0.06,
                  "inner_radius": 0.0, "burn": "radial"},
        "control": {"kp": 0.3, "ki": 0.02, "kd": 0.08, "po_start": 1.0, "po_end": 5.0,
                    "po_final": 80.0, "g_limit": 8.0, "g_rate": 60.0, "g_tau_ms": 50.0,
                    "g_delay_ms": 20.0},
        "visual": copy.deepcopy(GENERIC_VISUAL),
    }


PRESETS = {"Falcon 9 (full stack)": falcon9_definition,
           "Sounding rocket (small)": default_definition}
DEFAULT_PRESET = os.environ.get("ASCENT_PRESET", "Falcon 9 (full stack)")
if DEFAULT_PRESET not in PRESETS:
    DEFAULT_PRESET = "Falcon 9 (full stack)"


def motor_from_definition(defn):
    """(ThrustCurve, Isp) from the rocket's own "motor" section, or None if it has none."""
    m = defn.get("motor")
    if not m:
        return None
    try:
        return ThrustCurve(m["times"], m["thrust"]), float(m["isp"])
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"motor section: {err}") from None


def params_from_definition(defn, thrust_curve, isp, use_engine_model=True):
    """Build RocketParams from a definition dict plus a thrust curve and Isp.

    use_engine_model=False ignores the file's "engine" section (altitude-compensated thrust,
    propellant mass, g-limit), for example when a different motor has been loaded."""
    try:
        length = float(defn["length"])
        diameter = float(defn["diameter"])
        components = [Component(name=str(c.get("name", "part")), mass=float(c["mass"]),
                                x=float(c["x"]), shape=c.get("shape", "point"),
                                length=float(c.get("length", 0.0)),
                                radius=float(c.get("radius", 0.0)))
                      for c in defn["components"]]
        raw = defn["grains"] if "grains" in defn else [defn["grain"]]
        grains = [Grain(x_front=float(g["x_front"]), length=float(g["length"]),
                        outer_radius=float(g["outer_radius"]),
                        inner_radius=float(g.get("inner_radius", 0.0)),
                        burn=g.get("burn", "radial"), share=float(g.get("share", 1.0)))
                  for g in raw]
        x_cp, cd = float(defn["x_cp"]), float(defn["cd"])
        cn_alpha, cmq = float(defn["cn_alpha"]), float(defn["cmq"])
        engine = (defn.get("engine") or {}) if use_engine_model else {}
        extra = {
            "prop_mass": float(engine["prop_mass"]) if "prop_mass" in engine else None,
            "thrust_vac_gain": float(engine.get("thrust_gain_vac", 0.0)),
            "isp_vac_gain": float(engine.get("isp_gain_vac", 0.0)),
            "max_accel_g": float(engine["max_accel_g"]) if "max_accel_g" in engine else None,
            "hold_until": float(engine.get("hold_down", 0.0)),
        }
    except KeyError as err:
        raise ValueError(f"the rocket definition is missing {err}") from None
    except (TypeError, AttributeError) as err:
        raise ValueError(f"the rocket definition is malformed: {err}") from None
    if length <= 0.0 or diameter <= 0.0:
        raise ValueError("length and diameter must be positive")
    for c in components:
        if not 0.0 <= c.x <= length:
            raise ValueError(f"{c.name}: position {c.x} m is outside the rocket (0 to {length} m)")
    for grain in grains:
        if not 0.0 <= grain.x_front <= length - grain.length:
            raise ValueError("a propellant store does not fit inside the rocket")
    aero_table = None
    if "aero" in defn:
        try:
            aero_table = AeroTable.from_dict(defn["aero"])
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f"aerodynamic table: {err}") from None
        if aero_table.x_cp.max() > length:
            raise ValueError("aerodynamic table: CP positions must lie on the rocket")
    return RocketParams(isp=isp, thrust_curve=thrust_curve, diameter=diameter,
                        length=length, x_cp=x_cp, cd=cd, cn_alpha=cn_alpha, cmq=cmq,
                        mass_model=MassModel(components, grains), aero_table=aero_table,
                        **extra)


def save_definition(defn, path):
    Path(path).write_text(json.dumps(defn, indent=2), encoding="utf-8")


def load_definition(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"not a valid JSON file: {err}") from None
