#!/usr/bin/env python
"""Open the real (headed) app briefly, grab a screenshot, and exit.

    python tools/headed_snapshot.py <image> <screenshot.png>
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from filament_annotator.canvas import Tool  # noqa: E402
from filament_annotator.qt_compat import QtCore, QtWidgets  # noqa: E402


def main() -> int:
    img, shot = Path(sys.argv[1]), Path(sys.argv[2])
    app = QtWidgets.QApplication([])
    from filament_annotator.mainwindow import MainWindow

    win = MainWindow()
    win.resize(1500, 950)
    win.show()
    win.open_image(img)

    def stroke(y, x0, x1, wobble, seed):
        rng = np.random.default_rng(seed)
        xs = np.linspace(x0, x1, 80)
        return np.stack([np.full(80, float(y)) + rng.normal(0, wobble, 80), xs], axis=1)

    win.on_stroke(stroke(200, 60, 900, 2.5, 1), Tool.PAINT)
    win.on_stroke(stroke(400, 100, 950, 2.5, 2), Tool.PAINT)
    win.selected = {1}
    win._refresh_overlay()
    win._refresh_panel()
    win.refresh_bridges()

    def grab_and_quit():
        win.grab().save(str(shot))
        win._dirty = False
        app.quit()

    QtCore.QTimer.singleShot(1500, grab_and_quit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
