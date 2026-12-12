"""Rocket definition editor: geometry, aerodynamics, propellant grain, component table."""
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets
import copy
from ..engine.rocket_io import PRESETS
from ..engine.massmodel import BURNS, SHAPES

COLUMNS = ["Name", "Mass [kg]", "Position from nose [m]", "Shape", "Length [m]", "Radius [m]"]
AERO_COLUMNS = ["Mach", "Cd", "CN alpha [1/rad]", "CP from nose [m]"]
EXTRA_KEYS = ("visual", "motor", "engine", "control")


def _spin(lo, hi, value, step, decimals=3, suffix=""):
    box = QtWidgets.QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(suffix)
    return box


def _plot(title, ylabel):
    w = pg.PlotWidget(title=title)
    w.setBackground("#141821")
    w.setLabel("bottom", "Mach")
    w.setLabel("left", ylabel)
    w.showGrid(x=True, y=True, alpha=0.25)
    w.setMinimumHeight(150)
    return w


class RocketEditor(QtWidgets.QWidget):
    edited = QtCore.Signal()
    loadClicked = QtCore.Signal()
    saveClicked = QtCore.Signal()
    presetRequested = QtCore.Signal(str)

    def __init__(self, definition):
        super().__init__()
        self._loading = False
        layout = QtWidgets.QVBoxLayout(self)

        row = QtWidgets.QHBoxLayout()
        self.btn_load = QtWidgets.QPushButton("Load rocket (.json)...")
        self.btn_save = QtWidgets.QPushButton("Save rocket...")
        row.addWidget(self.btn_load)
        row.addWidget(self.btn_save)
        layout.addLayout(row)
        self.btn_load.clicked.connect(lambda *_: self.loadClicked.emit())
        self.btn_save.clicked.connect(lambda *_: self.saveClicked.emit())

        preset = QtWidgets.QHBoxLayout()
        self.preset_box = QtWidgets.QComboBox()
        self.preset_box.addItems(list(PRESETS))
        self.btn_preset = QtWidgets.QPushButton("Load preset")
        preset.addWidget(self.preset_box, 1)
        preset.addWidget(self.btn_preset)
        layout.addLayout(preset)
        self.btn_preset.clicked.connect(
            lambda *_: self.presetRequested.emit(self.preset_box.currentText()))

        geo = QtWidgets.QGroupBox("Geometry and constant aerodynamics (applies on Reset)")
        f = QtWidgets.QFormLayout(geo)
        self.name = QtWidgets.QLineEdit()
        self.length = _spin(0.1, 200.0, 2.5, 0.05, 3, " m")
        self.diameter = _spin(0.01, 20.0, 0.15, 0.005, 3, " m")
        self.x_cp = _spin(0.0, 200.0, 1.9, 0.01, 3, " m")
        self.cd = _spin(0.05, 2.0, 0.5, 0.05, 2)
        self.cn_alpha = _spin(0.5, 40.0, 12.0, 0.5, 1)
        self.cmq = _spin(0.0, 200.0, 10.0, 1.0, 1)
        for label, w in (("Name", self.name), ("Length", self.length),
                         ("Diameter", self.diameter), ("CP from nose", self.x_cp),
                         ("Drag coefficient", self.cd),
                         ("Normal-force slope", self.cn_alpha),
                         ("Damping coefficient", self.cmq)):
            f.addRow(label, w)
        layout.addWidget(geo)

        aero = QtWidgets.QGroupBox("Aerodynamics vs Mach (empty table = use the constants above)")
        av = QtWidgets.QVBoxLayout(aero)
        self.aero_table = QtWidgets.QTableWidget(0, len(AERO_COLUMNS))
        self.aero_table.setHorizontalHeaderLabels(AERO_COLUMNS)
        self.aero_table.setMinimumHeight(170)
        self.aero_table.horizontalHeader().setStretchLastSection(True)
        av.addWidget(self.aero_table)
        buttons = QtWidgets.QHBoxLayout()
        self.btn_aero_add = QtWidgets.QPushButton("Add point")
        self.btn_aero_remove = QtWidgets.QPushButton("Remove selected")
        buttons.addWidget(self.btn_aero_add)
        buttons.addWidget(self.btn_aero_remove)
        av.addLayout(buttons)
        self.plot_cd = _plot("Drag coefficient", "Cd")
        self.plot_cp = _plot("Centre of pressure", "CP from nose [m]")
        av.addWidget(self.plot_cd)
        av.addWidget(self.plot_cp)
        layout.addWidget(aero)
        self.btn_aero_add.clicked.connect(lambda *_: self._add_aero_clicked())
        self.btn_aero_remove.clicked.connect(lambda *_: self._remove_aero_selected())

        grain = QtWidgets.QGroupBox("Propellant grain")
        self.grain_box = grain
        g = QtWidgets.QFormLayout(grain)
        self.g_x = _spin(0.0, 200.0, 1.5, 0.01, 3, " m")
        self.g_len = _spin(0.001, 200.0, 0.8, 0.01, 3, " m")
        self.g_ro = _spin(0.001, 10.0, 0.06, 0.005, 3, " m")
        self.g_ri = _spin(0.0, 10.0, 0.0, 0.005, 3, " m")
        self.g_burn = QtWidgets.QComboBox()
        self.g_burn.addItems(list(BURNS))
        for label, w in (("Front end from nose", self.g_x), ("Length", self.g_len),
                         ("Outer radius", self.g_ro), ("Initial core radius", self.g_ri),
                         ("Burn", self.g_burn)):
            g.addRow(label, w)
        layout.addWidget(grain)

        comp = QtWidgets.QGroupBox("Components (everything except propellant)")
        cv = QtWidgets.QVBoxLayout(comp)
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setMinimumHeight(220)
        self.table.horizontalHeader().setStretchLastSection(True)
        cv.addWidget(self.table)
        buttons = QtWidgets.QHBoxLayout()
        self.btn_add = QtWidgets.QPushButton("Add part")
        self.btn_remove = QtWidgets.QPushButton("Remove selected")
        buttons.addWidget(self.btn_add)
        buttons.addWidget(self.btn_remove)
        cv.addLayout(buttons)
        layout.addWidget(comp)
        self.btn_add.clicked.connect(lambda *_: self._add_row_clicked())
        self.btn_remove.clicked.connect(lambda *_: self._remove_selected())

        summary = QtWidgets.QGroupBox("Mass properties (preview)")
        sv = QtWidgets.QVBoxLayout(summary)
        self.summary = QtWidgets.QLabel("-")
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("font-family: monospace;")
        sv.addWidget(self.summary)
        layout.addWidget(summary)
        layout.addStretch(1)

        for w in (self.length, self.diameter, self.x_cp, self.cd, self.cn_alpha,
                  self.cmq, self.g_x, self.g_len, self.g_ro, self.g_ri):
            w.valueChanged.connect(lambda *_: self._changed())
        self.g_burn.currentTextChanged.connect(lambda *_: self._changed())
        self.name.textChanged.connect(lambda *_: self._changed())
        self.table.itemChanged.connect(lambda *_: self._changed())
        self.aero_table.itemChanged.connect(lambda *_: self._changed())
        self._extras = {}
        self._grains = None
        self.set_definition(definition)

    # ---- component table ---------------------------------------------------------
    def _add_row(self, c=None):
        c = c or {"name": "new part", "mass": 0.1, "x": 1.0, "shape": "point",
                  "length": 0.0, "radius": 0.0}
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, key in ((0, "name"), (1, "mass"), (2, "x"), (4, "length"), (5, "radius")):
            value = c.get(key, 0.0)
            text = str(value) if key == "name" else f"{float(value):g}"
            self.table.setItem(row, col, QtWidgets.QTableWidgetItem(text))
        combo = QtWidgets.QComboBox()
        combo.addItems(list(SHAPES))
        combo.setCurrentText(c.get("shape", "point"))
        combo.currentTextChanged.connect(lambda *_: self._changed())
        self.table.setCellWidget(row, 3, combo)

    def _add_row_clicked(self):
        self._add_row()
        self._changed()

    def _remove_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)
        self._changed()

    # ---- aerodynamic table -------------------------------------------------------
    def _add_aero_row(self, mach=1.0, cd=0.5, cn=12.0, cp=None):
        row = self.aero_table.rowCount()
        self.aero_table.insertRow(row)
        cp = self.x_cp.value() if cp is None else cp
        for col, value in enumerate((mach, cd, cn, cp)):
            self.aero_table.setItem(row, col, QtWidgets.QTableWidgetItem(f"{float(value):g}"))

    def _add_aero_clicked(self):
        last = self.aero_table.rowCount()
        mach = (float(self.aero_table.item(last - 1, 0).text()) + 0.5) if last else 0.0
        self._add_aero_row(mach, self.cd.value(), self.cn_alpha.value())
        self._changed()

    def _remove_aero_selected(self):
        rows = sorted({i.row() for i in self.aero_table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.aero_table.removeRow(row)
        self._changed()

    def _aero_columns(self):
        """Columns of the table as four lists. Raises ValueError for non-numeric cells."""
        cols = [[], [], [], []]
        for row in range(self.aero_table.rowCount()):
            try:
                for col in range(4):
                    cols[col].append(float(self.aero_table.item(row, col).text()))
            except (ValueError, AttributeError):
                raise ValueError(f"aerodynamic table row {row + 1}: every cell must be a number") \
                    from None
        return cols

    def update_aero_plots(self):
        self.plot_cd.clear()
        self.plot_cp.clear()
        try:
            mach, cd, _, cp = self._aero_columns()
        except ValueError:
            return
        if len(mach) >= 2:
            self.plot_cd.plot(mach, cd, pen=pg.mkPen("#4fc3f7", width=2), symbol="o")
            self.plot_cp.plot(mach, cp, pen=pg.mkPen("#ffb74d", width=2), symbol="o")

    def _changed(self):
        if not self._loading:
            self.update_aero_plots()
            self.edited.emit()

    # ---- data in and out --------------------------------------------------
    def set_definition(self, defn):
        self._loading = True
        try:
            self.name.setText(str(defn.get("name", "")))
            self.length.setValue(float(defn["length"]))
            self.diameter.setValue(float(defn["diameter"]))
            self.x_cp.setValue(float(defn["x_cp"]))
            self.cd.setValue(float(defn["cd"]))
            self.cn_alpha.setValue(float(defn["cn_alpha"]))
            self.cmq.setValue(float(defn["cmq"]))
            self._extras = {k: copy.deepcopy(defn[k]) for k in EXTRA_KEYS if k in defn}
            grains = defn["grains"] if "grains" in defn else [defn["grain"]]
            multi = len(grains) > 1
            self._grains = copy.deepcopy(grains) if multi else None
            self.grain_box.setEnabled(not multi)
            self.grain_box.setTitle("Propellant tanks (several: edit in the rocket file)"
                                    if multi else "Propellant grain")
            g = grains[0]
            self.g_x.setValue(float(g["x_front"]))
            self.g_len.setValue(float(g["length"]))
            self.g_ro.setValue(float(g["outer_radius"]))
            self.g_ri.setValue(float(g.get("inner_radius", 0.0)))
            self.g_burn.setCurrentText(g.get("burn", "radial"))
            self.table.setRowCount(0)
            for c in defn["components"]:
                self._add_row(c)
            self.aero_table.setRowCount(0)
            a = defn.get("aero")
            if a:
                for m, d, n, p in zip(a["mach"], a["cd"], a["cn_alpha"], a["x_cp"]):
                    self._add_aero_row(m, d, n, p)
        finally:
            self._loading = False
        self.update_aero_plots()
        self.edited.emit()

    def definition(self):
        """Current contents as a definition dict. Raises ValueError for non-numeric cells."""
        components = []
        for row in range(self.table.rowCount()):
            def cell(col, row=row):
                item = self.table.item(row, col)
                return item.text().strip() if item else ""
            try:
                components.append({
                    "name": cell(0) or f"part {row + 1}", "mass": float(cell(1)),
                    "x": float(cell(2)), "shape": self.table.cellWidget(row, 3).currentText(),
                    "length": float(cell(4) or 0.0), "radius": float(cell(5) or 0.0)})
            except ValueError:
                raise ValueError(f"component row {row + 1}: mass, position, length and "
                                 "radius must be numbers") from None
        defn = {"name": self.name.text(), "length": self.length.value(),
                "diameter": self.diameter.value(), "x_cp": self.x_cp.value(),
                "cd": self.cd.value(), "cn_alpha": self.cn_alpha.value(),
                "cmq": self.cmq.value(), "components": components}
        if self._grains is not None:
            defn["grains"] = copy.deepcopy(self._grains)
        else:
            defn["grain"] = {"x_front": self.g_x.value(), "length": self.g_len.value(),
                             "outer_radius": self.g_ro.value(),
                             "inner_radius": self.g_ri.value(),
                             "burn": self.g_burn.currentText()}
        defn.update(copy.deepcopy(self._extras))
        if self.aero_table.rowCount() > 0:
            mach, cd, cn, cp = self._aero_columns()
            defn["aero"] = {"mach": mach, "cd": cd, "cn_alpha": cn, "x_cp": cp}
        return defn

    def set_summary(self, text):
        self.summary.setText(text)
