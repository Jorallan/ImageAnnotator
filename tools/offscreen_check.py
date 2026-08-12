#!/usr/bin/env python
"""Standalone runtime check (no pytest needed): drives the full app offscreen,
verifies every saved artifact, and dumps UI screenshots.

    python tools/offscreen_check.py <output-dir>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from demo.make_demo_image import make_demo  # noqa: E402
from filament_annotator import io_formats as iof  # noqa: E402
from filament_annotator.canvas import Tool  # noqa: E402
from filament_annotator.qt_compat import QT6, QtWidgets  # noqa: E402


def hstroke(y, x0, x1, n=80, wobble=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(x0, x1, n)
    ys = np.full(n, float(y)) + (rng.normal(0, wobble, n) if wobble else 0.0)
    return np.stack([ys, xs], axis=1)


def main(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    print(f"Qt binding: {'PyQt6' if QT6 else 'PyQt5'}")

    img_path = out_dir / "demo_sem.png"
    Image.fromarray(make_demo(shape=(768, 1024), n_filaments=10, seed=11)).save(img_path)

    from filament_annotator.mainwindow import MainWindow

    win = MainWindow()
    win.resize(1500, 950)
    win.show()
    app.processEvents()
    win.open_image(img_path)
    app.processEvents()

    # jittery strokes -> auto-smoothing exercises the full assist pipeline
    win.controls.ridge_snap.setChecked(True)
    win.on_stroke(hstroke(200, 60, 900, wobble=2.5, seed=1), Tool.PAINT)
    win.on_stroke(hstroke(400, 100, 950, wobble=2.5, seed=2), Tool.PAINT)
    win.on_stroke(hstroke(560, 40, 700, wobble=2.5, seed=3), Tool.PAINT)
    ids = win.model.ids()
    assert len(ids) == 3, ids

    # cut the middle one, find and accept a bridge back
    cut = np.stack([np.linspace(380, 420, 30), np.full(30, 500.0)], axis=1)
    win.on_stroke(cut, Tool.CUT)
    assert len(win.model.ids()) == 4
    win.refresh_bridges()
    print(f"bridge suggestions: {len(win._suggestions)}")
    if win._suggestions:
        win.accept_bridge(0)

    # smooth + width readout
    win.selected = {ids[0]}
    win.smooth_selected()
    win._update_width_label()
    print("width label:", win.controls.width_label.text())

    win.undo()
    win.redo()

    win.save_all()
    app.processEvents()

    ses = win.session
    missing = []
    for suffix in (
        "multilabel.npz", "labels.tif", "multilabel.tif", "multilabel_ids.json",
        "overlay.png", "instances_color.png", "overlap.png", "history.csv",
        "centerlines.json", "original.png",
    ):
        p = ses.out_dir / f"{ses.stem}_{suffix}"
        if not p.exists():
            missing.append(p.name)
    assert not missing, f"missing artifacts: {missing}"

    inst, shape = iof.load_multilabel_npz(ses.path("multilabel", "npz"))
    assert sorted(inst) == win.model.ids()
    print(f"saved {len(inst)} instances to {ses.out_dir}")

    # screenshots for visual inspection
    win.canvas.fit_view()
    app.processEvents()
    win.grab().save(str(out_dir / "screenshot_main.png"))
    for it in range(2):
        app.processEvents()
    print("screenshots written")

    win._dirty = False
    win.close()
    print("OFFSCREEN CHECK PASSED")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_offscreen_check"
    raise SystemExit(main(target))
