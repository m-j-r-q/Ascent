"""Load motor thrust curves from RASP (.eng) and simple CSV files."""
import re
from dataclasses import dataclass
from pathlib import Path

from .atmosphere import G0
from .rocket import ThrustCurve


@dataclass
class MotorData:
    name: str
    curve: ThrustCurve
    propellant_mass: "float | None" = None    # kg (None when the file does not say)
    total_mass: "float | None" = None         # kg
    diameter_mm: "float | None" = None
    length_mm: "float | None" = None

    @property
    def total_impulse(self):
        return self.curve.total_impulse

    @property
    def burn_time(self):
        return self.curve.burn_time

    @property
    def peak_thrust(self):
        return float(self.curve.thrusts.max())

    @property
    def average_thrust(self):
        return self.total_impulse / self.burn_time

    def effective_isp(self):
        """Specific impulse implied by the file, or None if propellant mass is unknown."""
        if not self.propellant_mass:
            return None
        return self.total_impulse / (self.propellant_mass * G0)


def _float_or_none(text):
    try:
        return float(text)
    except ValueError:
        return None


def _build_curve(points):
    if any(t < 0.0 for t, _ in points):
        raise ValueError("thrust curve contains negative times")
    cleaned = []
    for t, thrust in sorted(points):
        if cleaned and t <= cleaned[-1][0] + 1e-9:
            continue                          # drop duplicate time stamps
        cleaned.append((t, max(thrust, 0.0)))
    if cleaned[0][0] > 0.0:
        cleaned.insert(0, (0.0, 0.0))         # thrust starts from zero at ignition
    if len(cleaned) < 2:
        raise ValueError("thrust curve needs at least two distinct times")
    times, thrusts = zip(*cleaned)
    return ThrustCurve(times, thrusts)


def parse_rasp(text):
    """Parse the first motor in RASP .eng text.

    Header: name diameter(mm) length(mm) delays propellant_mass(kg) total_mass(kg) maker.
    Then one 'time thrust' pair per line. Lines starting with ';' are comments.
    """
    header, points = None, []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(";"):
            if header is not None and points:
                break                          # a comment after the data ends the motor
            continue
        parts = line.split()
        if header is None:
            if len(parts) < 6:
                raise ValueError(f"line {number}: the motor header needs at least 6 fields")
            header = parts
            continue
        try:
            points.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            raise ValueError(f"line {number}: expected 'time thrust', got {raw!r}") from None
    if header is None or len(points) < 2:
        raise ValueError("no motor found: need a header line and at least two data points")
    curve = _build_curve(points)
    m_prop, m_total = _float_or_none(header[4]), _float_or_none(header[5])
    # Some files give grams instead of kilograms. An implausibly low Isp reveals it.
    if m_prop and curve.total_impulse / (m_prop * G0) < 20.0:
        m_prop /= 1000.0
        m_total = m_total / 1000.0 if m_total else None
    return MotorData(name=header[0], curve=curve,
                     propellant_mass=m_prop if m_prop and m_prop > 0 else None,
                     total_mass=m_total if m_total and m_total > 0 else None,
                     diameter_mm=_float_or_none(header[1]),
                     length_mm=_float_or_none(header[2]))


def parse_csv(text, name="CSV motor"):
    """Two columns: time [s], thrust [N]. A header row and '#' comments are allowed."""
    points = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p for p in re.split(r"[,\s;]+", line) if p]
        try:
            points.append((float(parts[0]), float(parts[1])))
        except (ValueError, IndexError):
            if points:
                raise ValueError(f"line {number}: expected 'time,thrust', got {raw!r}") from None
            # otherwise this is a header row such as "time,thrust"
    if len(points) < 2:
        raise ValueError("need at least two data points")
    return MotorData(name=name, curve=_build_curve(points))


def load_motor(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in (".eng", ".rasp"):
        return parse_rasp(text)
    return parse_csv(text, name=path.stem)
