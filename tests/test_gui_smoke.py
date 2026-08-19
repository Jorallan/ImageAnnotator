"""End-to-end smoke test of the app (offscreen): paint, erase, cut, join,
smooth, bridge, undo/redo, save — then verify every artifact on disk."""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from demo.make_demo_image import make_demo  # noqa: E402
from filament_annotator import io_formats as iof  # noqa: E402
from filament_annotator.canvas import Tool  # noqa: E402
from filament_annotator.qt_compat import QtWidgets  # noqa: E402


@pytest.fixture(scope="module")
def app():
    inst = QtWidgets.QApplication.instance()
    return inst or QtWidgets.QApplication([])


@pytest.fixture()
def win(app, tmp_path):
    from filament_annotator.mainwindow import MainWindow

    img_path = tmp_path / "demo7.png"
    Image.fromarray(make_demo(shape=(320, 400), n_filaments=5, seed=3)).save(img_path)
    w = MainWindow()
    w.open_image(img_path)
    assert w.model is not None
    yield w
    w._dirty = False
    w.close()


def hstroke(y, x0, x1, n=60):
    xs = np.linspace(x0, x1, n)
    return np.stack([np.full(n, float(y)), xs], axis=1)


def test_full_annotation_cycle(win, tmp_path):
    w = win

    # --- paint two instances (auto-smooth on, dynamic width default) ---
    assert w.controls.width_method.currentData() == "dynamic"
    w.controls.auto_smooth.setChecked(True)
    w.on_stroke(hstroke(50, 20, 250), Tool.PAINT)
    w.on_stroke(hstroke(120, 30, 300), Tool.PAINT)
    assert len(w.model.ids()) == 2
    id1, id2 = w.model.ids()
    assert w.history[-1].action == "paint"
    assert "wmethod=" in w.history[-1].note  # fwhm-dyn or area fallback

    # the three width methods are mutually exclusive options of one selector
    datas = [w.controls.width_method.itemData(i) for i in range(w.controls.width_method.count())]
    assert datas == ["dynamic", "consistent", "painted"]
    # width smoothing only applies to dynamic; auto-center never to painted
    assert w.controls.width_smooth.isEnabled()
    w.controls.width_method.setCurrentIndex(2)  # painted
    assert not w.controls.width_smooth.isEnabled()
    assert not w.controls.auto_center.isEnabled()
    w.controls.width_method.setCurrentIndex(0)  # back to dynamic

    # --- paint without smoothing ---
    w.controls.auto_smooth.setChecked(False)
    w.on_stroke(hstroke(200, 40, 200), Tool.PAINT)
    id3 = w.model.ids()[-1]
    assert "smoothed=0" in w.history[-1].note

    # --- erase part of id3 (all instances mode) ---
    w.controls.erase_active_only.setChecked(False)
    before = w.model.area(id3)
    w.on_stroke(hstroke(200, 90, 110, n=20), Tool.ERASE)
    assert w.model.area(id3) < before
    assert w.history[-1].action == "erase"

    # --- cut id2 in two ---
    n_before = len(w.model.ids())
    cut = np.stack([np.linspace(100, 140, 25), np.full(25, 150.0)], axis=1)
    w.on_stroke(cut, Tool.CUT)
    assert len(w.model.ids()) == n_before + 1
    assert w.history[-1].action == "cut"
    new_id = w.model.ids()[-1]

    # --- join the cut halves back ---
    w.selected = {id2, new_id}
    w.join_selected()
    assert new_id not in w.model.instances
    assert w.history[-1].action == "join"
    assert f"merged_area=" in w.history[-1].note

    # --- smooth (cleanup re-render) of id1 ---
    w.selected = {id1}
    w.smooth_selected()
    assert w.history[-1].action == "smooth"
    comps = w.model.components_of(id1)
    assert len(comps) == 1  # clean single ribbon

    # --- undo / redo ---
    area_after_smooth = w.model.area(id1)
    w.undo()
    w.redo()
    assert w.model.area(id1) == area_after_smooth
    depth = len(w._undo)
    w.undo()
    assert len(w._undo) == depth - 1

    # --- selection by click position ---
    path = w._centerline(id1)
    r, c = path[len(path) // 2]
    from filament_annotator.qt_compat import Qt

    w.on_select_click(float(r), float(c), Qt.KeyboardModifier.NoModifier)
    assert id1 in w.selected

    # --- width readout ---
    w.selected = {id1}
    w._update_width_label()
    assert "width" in w.controls.width_label.text()

    # --- bridges: cut a gap, then accept the suggestion ---
    w.selected = set()
    gap = np.stack([np.linspace(40, 60, 15), np.full(15, 130.0)], axis=1)
    w.controls.erase_active_only.setChecked(False)
    w.on_stroke(gap, Tool.CUT)
    w.refresh_bridges()
    if w._suggestions:  # geometry-dependent, but normally present
        n_inst = len(w.model.ids())
        w.accept_bridge(0)
        assert len(w.model.ids()) == n_inst - 1

    # --- save and verify the compact artifact set ---
    w.save_all()
    out = w.session.out_dir
    stem = w.session.stem
    for suffix in (
        "multilabel.npz",
        "overlay.png",
        "instances_color.png",
        "history.csv",
        "centerlines.json",
        "original.png",
        "classes.json",
    ):
        assert (out / f"{stem}_{suffix}").exists(), suffix
    for suffix in (
        "labels.tif",
        "multilabel.tif",
        "multilabel_ids.json",
        "overlap.png",
        "blobs.tif",
    ):
        assert not (out / f"{stem}_{suffix}").exists(), suffix

    inst, shape = iof.load_multilabel_npz(out / f"{stem}_multilabel.npz")
    assert shape == w.model.shape
    assert sorted(inst) == w.model.ids()
    for cid in inst:
        np.testing.assert_array_equal(inst[cid], w.model.instances[cid])

    hist = iof.load_history_csv(out / f"{stem}_history.csv")
    assert [e.action for e in hist[:2]] == ["paint", "paint"]


def test_correction_mode_roundtrip(win, tmp_path):
    """Save, then reopen the output folder and confirm state is recovered."""
    w = win
    w.on_stroke(hstroke(80, 20, 280), Tool.PAINT)
    w.on_stroke(hstroke(150, 20, 280), Tool.PAINT)
    ids = w.model.ids()
    w.save_all()
    out_dir = w.session.out_dir

    from filament_annotator.mainwindow import MainWindow

    w2 = MainWindow()
    w2.open_folder(out_dir)
    assert w2.model is not None
    assert w2.model.ids() == ids
    for cid in ids:
        np.testing.assert_array_equal(w2.model.instances[cid], w.model.instances[cid])
    # history continues rather than restarting
    assert w2.history and w2.history[-1].step == w.history[-1].step
    # saving again goes to the same folder without nesting
    assert w2.session.out_dir == out_dir
    w2._dirty = False
    w2.close()


def test_ridge_snap_toggle(win):
    w = win
    w.controls.ridge_snap.setChecked(True)
    assert w.canvas.snap_fn is not None
    p = w.canvas.snap_fn(np.array([50.0, 100.0]), np.array([0.0, 1.0]))
    assert p.shape == (2,)
    w.controls.ridge_snap.setChecked(False)
    assert w.canvas.snap_fn is None
