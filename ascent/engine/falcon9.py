"""Falcon 9 Block 5 full stack as a rocket definition.

Published (SpaceX, NASA): 70 m, 3.66 m, 549,054 kg, thrust 7,607 kN sea level / 8,227 kN
vacuum, Isp 282 / 311 s, 162 s burn, stage lengths, second-stage masses. Block 5 first-stage
dry mass and propellant are not published: 25,600 kg and 411,000 kg are used here (the
latter makes the total match the liftoff mass with a 13,984 kg payload).
The aerodynamic tables, mass layout and control gains are illustrative estimates.
"""
LENGTH = 70.0
DIAMETER = 3.66
RADIUS = DIAMETER / 2.0
SL_THRUST = 7_607_000.0


def _section(name, a0, a1, r0, r1, color, shape="straight"):
    """Metres from the nose and metres of radius -> the fractions the file stores."""
    return {"name": name, "x0": round(a0 / LENGTH, 6), "x1": round(a1 / LENGTH, 6),
            "r0": round(r0 / RADIUS, 6), "r1": round(r1 / RADIUS, 6),
            "shape": shape, "color": color}


def _part(name, mass, x, shape="point", length=0.0, radius=0.0):
    return {"name": name, "mass": mass, "x": x, "shape": shape, "length": length,
            "radius": radius}


def falcon9_definition():
    white, black, soot = "#f1f2f4", "#16171a", "#2e2c2d"
    times = [0.0, 0.4, 1.4, 55.0, 65.0, 80.0, 90.0, 400.0]
    throttle = [0.0, 0.15, 1.0, 1.0, 0.70, 0.70, 1.0, 1.0]    # ignition ramp, then max-Q bucket
    return {
        "name": "Falcon 9 Block 5 (full stack)",
        "length": LENGTH, "diameter": DIAMETER,
        "x_cp": 28.0, "cd": 0.45, "cn_alpha": 2.8, "cmq": 4.0,
        "aero": {
            "mach": [0.0, 0.6, 0.9, 1.1, 1.5, 2.5, 4.0, 6.0, 25.0],
            "cd": [0.40, 0.42, 0.55, 0.90, 0.80, 0.60, 0.45, 0.38, 0.35],
            "cn_alpha": [2.8, 2.9, 3.2, 3.6, 3.3, 3.0, 2.7, 2.5, 2.4],
            "x_cp": [28.0, 28.0, 27.2, 26.0, 26.5, 27.5, 28.5, 29.0, 29.5],
        },
        "components": [
            _part("Fairing", 1900.0, 6.55, "shell", 13.1, 2.1),
            _part("Payload (Starlink-class)", 13984.0, 10.5, "solid", 4.5, 1.5),
            _part("Second stage structure", 3900.0, 16.0, "shell", 12.6, 1.8),
            _part("Second stage propellant", 92670.0, 16.0, "solid", 11.5, 1.7),
            _part("Interstage", 2500.0, 25.55, "shell", 6.5, 1.83),
            _part("Avionics, COPVs, grid fins", 1820.0, 30.1),
            _part("First stage tank structure", 12150.0, 48.0, "shell", 35.0, 1.8),
            _part("Landing legs (stowed)", 2400.0, 63.4),
            _part("Octaweb and thrust structure", 2500.0, 67.5),
            _part("9 Merlin 1D engines", 4230.0, 68.5),
        ],
        # LOX on top, RP-1 below, burned together at the 2.36 : 1 mixture ratio.
        "grains": [
            {"x_front": 30.0, "length": 21.9, "outer_radius": 1.75, "inner_radius": 0.0,
             "burn": "drain", "share": 0.702},
            {"x_front": 51.9, "length": 13.1, "outer_radius": 1.75, "inner_radius": 0.0,
             "burn": "drain", "share": 0.298},
        ],
        "motor": {"times": times, "thrust": [SL_THRUST * k for k in throttle], "isp": 282.0},
        "engine": {"prop_mass": 411000.0, "thrust_gain_vac": 0.0815,
                   "isp_gain_vac": 0.1028, "max_accel_g": 4.0, "hold_down": 2.5,},
        "control": {"kp": 0.5, "ki": 0.02, "kd": 0.8, "po_start": 10.0, "po_end": 150.0,
                    "po_final": 25.0, "g_limit": 5.0, "g_rate": 20.0, "g_tau_ms": 60.0,
                    "g_delay_ms": 20.0},
        "visual": {
            "sections": [
                _section("Fairing nose", 0.0, 7.6, 0.0, 2.6, white, "ogive"),
                _section("Fairing barrel", 7.6, 11.7, 2.6, 2.6, white),
                _section("Fairing boat-tail", 11.7, 13.1, 2.6, RADIUS, white),
                _section("Second stage", 13.1, 22.3, RADIUS, RADIUS, white),
                _section("Interstage", 22.3, 28.8, RADIUS, RADIUS, black),
                _section("First stage", 28.8, 64.5, RADIUS, RADIUS, white),
                _section("Engine skirt", 64.5, 69.0, RADIUS, RADIUS, soot),
            ],
            "engines": {"count": 9, "x_base": round(69.0 / LENGTH, 6), "ring": 0.667,
                        "exit": 0.23, "throat": 0.09, "color": "#3a3a3f"},
            "legs": {"count": 4, "x_top": round(58.0 / LENGTH, 6),
                     "x_bottom": round(68.8 / LENGTH, 6), "half_width": 0.19,
                     "thickness": 0.19, "color": "#101113"},
            "grid_fins": {"count": 4, "x": round(29.8 / LENGTH, 6),
                          "chord": round(1.2 / LENGTH, 6), "span": 0.49,
                          "thickness": 0.07, "color": "#55585f"},
        },
    }