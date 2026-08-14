"""Application entry point: `python run_annotator.py [image-or-folder]`."""

from __future__ import annotations

import sys
from pathlib import Path

from .qt_compat import QT6, QtCore, QtWidgets


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if not QT6:  # crisp UI on high-DPI displays under Qt5
        QtWidgets.QApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName("PLECTA Annotator Demo")
    app.setApplicationDisplayName("PLECTA Annotator Demo")

    from .mainwindow import MainWindow

    win = MainWindow()
    win.show()

    import os

    smoke = os.environ.get("PLECTA_SMOKE_TEST")
    if smoke:  # packaging check: write a marker and quit after startup

        def _smoke_ok():
            Path(smoke).write_text("ok", encoding="utf-8")
            app.quit()

        QtCore.QTimer.singleShot(2500, _smoke_ok)

    if len(argv) > 1:
        target = Path(argv[1])
        if target.is_dir():
            win.open_folder(target)
        elif target.exists():
            win.open_image(target)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
