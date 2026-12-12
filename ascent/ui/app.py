import os
import sys

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")   # must be set before pyqtgraph loads

from PySide6 import QtWidgets   # noqa: E402
import pyqtgraph as pg          # noqa: E402

from .main_window import MainWindow   # noqa: E402


def main():
    pg.setConfigOptions(antialias=True)
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.resize(1600, 900)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
