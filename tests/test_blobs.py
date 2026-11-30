"""Blob instances: separate class, separate files, backward-compatible outputs."""

import json
import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from filament_annotator import io_formats as iof
from filament_annotator import processing as proc
from filament_annotator.model import AnnotationModel


# --- reference loader copied verbatim from the format spec -------------------
def load_multilabel_npz(path):
    d = np.load(str(path), allow_pickle=False)
    shape = tuple(int(v) for v in d["shape"])
    ids = [int(v) for v in d["ids"]]
    indptr = np.asarray(d["indptr"]).astype(np.int64)
    indices = np.asarray(d["indices"]).astype(np.int64)
    masks = {}
    for k, cid in enumerate(ids):
        flat = indices[indptr[k]:indptr[k+1]]
        m = np.zeros(shape[0]*shape[1], dtype=bool)
        m[flat] = True
        masks[cid] = m.reshape(shape)
    return masks
# ---------------------------------------------------------------------------


def test_model_blob_class_tracking():
    m = AnnotationModel(shape=(20, 20))
    f, _ = m.create_instance(np.array([0, 1, 2]))
    b, _ = m.create_instance(np.array([100, 101, 120, 121]), blob=True)
    assert m.class_name(f) == "filament" and m.class_name(b) == "blob"
    # snapshot round-trips class info
    snap = m.snapshot()
    m.blob_ids.clear()
    m.restore(snap)
    assert m.is_blob(b) and not m.is_blob(f)
    # delete clears class
    m.delete_instance(b)
    assert b not in m.blob_ids


def test_model_split_inherits_blob_class():
    m = AnnotationModel(shape=(20, 20))
    b, _ = m.create_instance(np.array([0, 1, 200, 201]), blob=True)
    new = m.split_components(b)
    assert len(new) == 1 and m.is_blob(new[0]) and m.is_blob(b)


def test_model_crop_carries_blob_ids():
    m = AnnotationModel(shape=(20, 30))
    b, _ = m.create_instance(np.array([5 * 30 + 10]), blob=True)
    c = m.cropped(0, 10, 0, 30)
    assert c.is_blob(b)


def test_cleanup_blob_fills_holes_and_smooths():
    mask = np.zeros((40, 40), dtype=bool)
    mask[10:30, 10:30] = True
    mask[18:22, 18:22] = False  # hole
    mask[10, 31] = True  # ragged spur (disconnected pixel)
    out = proc.cleanup_blob(mask, radius=2)
    assert out[19, 19]  # hole filled
    assert not out[10, 31]  # spur opened away
    assert out.sum() >= mask.sum()


def test_discovery_finds_blobs_and_never_confuses_them(tmp_path):
    shape = (10, 10)
    fil = {1: np.array([0, 1])}
    blobs = {5: np.array([50, 51, 60, 61])}
    iof.save_labels_tif(tmp_path / "img_manual_labels.tif", fil, shape)
    iof.save_multilabel_npz(tmp_path / "img_manual_multilabel.npz", fil, shape)
    iof.save_multilabel_npz(tmp_path / "img_manual_blobs.npz", blobs, shape)
    iof.save_labels_tif(tmp_path / "img_manual_blobs.tif", blobs, shape)

    found = iof.discover_inputs(tmp_path)
    # filament inputs untouched by blob files
    assert found.multilabel_npz.name == "img_manual_multilabel.npz"
    assert found.label_tif.name == "img_manual_labels.tif"
    assert found.blobs_npz.name == "img_manual_blobs.npz"
    assert found.blobs_tif.name == "img_manual_blobs.tif"

    # even with NO filament labels present, blob tif must not become the label image
    for f in tmp_path.iterdir():
        if "blobs" not in f.name:
            f.unlink()
    found = iof.discover_inputs(tmp_path)
    assert found.label_tif is None
    assert found.multilabel_npz is None
    assert found.blobs_npz is not None


def test_class_conversion(tmp_path):
    """Fix for 'painted filaments with Blob mode accidentally on'."""
    from PIL import Image

    from demo.make_demo_image import make_demo
    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    img_path = tmp_path / "demo.png"
    Image.fromarray(make_demo(shape=(320, 400), n_filaments=3, seed=2)).save(img_path)
    w = MainWindow()
    w.open_image(img_path)

    def hstroke(y, x0, x1, n=60):
        xs = np.linspace(x0, x1, n)
        return np.stack([np.full(n, float(y)), xs], axis=1)

    # accidentally paint two "filaments" while blob mode is on
    w.act_blob_mode.setChecked(True)
    w._on_blob_mode()
    w.on_stroke(hstroke(60, 20, 350), Tool.PAINT)
    w.on_stroke(hstroke(150, 20, 350), Tool.PAINT)
    w.act_blob_mode.setChecked(False)
    a, b = w.model.ids()
    assert w.model.is_blob(a) and w.model.is_blob(b)

    # convert both back to filaments in one click
    w.selected = {a, b}
    w.toggle_selected_class()
    assert not w.model.is_blob(a) and not w.model.is_blob(b)
    assert w.history[-1].action == "reclass"
    assert f"to_filament={a};{b}" in w.history[-1].note

    # undo restores the classes, redo re-applies
    w.undo()
    assert w.model.is_blob(a) and w.model.is_blob(b)
    w.redo()
    assert not w.model.is_blob(a) and not w.model.is_blob(b)

    # mixed selection flips each instance's own class
    w.selected = {a}
    w.toggle_selected_class()  # a -> blob again
    w.selected = {a, b}
    w.toggle_selected_class()
    assert not w.model.is_blob(a) and w.model.is_blob(b)

    # save reflects the current classes
    w.save_all()
    import json as _json

    classes = _json.loads(w.session.path("classes", "json").read_text())
    assert classes["filament_ids"] == [a] and classes["blob_ids"] == [b]

    w._dirty = False
    w.close()


def test_gui_blob_cycle_and_backward_compat(tmp_path):
    from PIL import Image

    from demo.make_demo_image import make_demo
    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    img_path = tmp_path / "demo.png"
    Image.fromarray(make_demo(shape=(320, 400), n_filaments=4, seed=5)).save(img_path)
    w = MainWindow()
    w.open_image(img_path)

    def hstroke(y, x0, x1, n=60):
        xs = np.linspace(x0, x1, n)
        return np.stack([np.full(n, float(y)), xs], axis=1)

    # one filament, one blob (scribble an area)
    w.on_stroke(hstroke(60, 20, 350), Tool.PAINT)
    fil_id = w.model.ids()[0]

    w.act_blob_mode.setChecked(True)
    w._on_blob_mode()
    assert w.canvas.snap_fn is None  # no ridge snap for blobs even if enabled
    scribble = []
    for yy in range(150, 190, 6):
        scribble.append(hstroke(yy, 100, 180, n=20))
    w.on_stroke(np.concatenate(scribble), Tool.PAINT)
    blob_id = w.model.ids()[-1]
    assert w.model.is_blob(blob_id) and not w.model.is_blob(fil_id)
    assert "class=blob" in w.history[-1].note
    w.act_blob_mode.setChecked(False)

    # cross-class join is refused
    w.selected = {fil_id, blob_id}
    n_before = len(w.model.ids())
    w.join_selected()
    assert len(w.model.ids()) == n_before  # nothing merged

    # blob smoothing = morphological cleanup, stays a blob, single component
    w.selected = {blob_id}
    w.smooth_selected()
    assert w.model.is_blob(blob_id)
    assert len(w.model.components_of(blob_id)) == 1
    assert "class=blob" in w.history[-1].note

    # bridges must ignore blob endpoints
    w.refresh_bridges()
    for s in w._suggestions:
        assert blob_id not in (s.id_a, s.id_b)

    # --- save: standard npz is filament-only (old scripts see no blobs) ---
    w.save_all()
    ses = w.session
    masks = load_multilabel_npz(ses.path("multilabel", "npz"))  # reference loader
    assert sorted(masks) == [fil_id]

    blob_masks = load_multilabel_npz(ses.path("blobs", "npz"))
    assert sorted(blob_masks) == [blob_id]
    assert not ses.path("labels", "tif").exists()
    assert not ses.path("blobs", "tif").exists()

    classes = json.loads(ses.path("classes", "json").read_text())
    assert classes == {"filament_ids": [fil_id], "blob_ids": [blob_id]}

    # centerlines exclude blobs
    cl = json.loads(ses.path("centerlines", "json").read_text())
    assert all(f["id"] != blob_id for f in cl["filaments"])

    # overlay preview includes the blob, instances_color does not
    ov = np.asarray(Image.open(ses.out_dir / f"{ses.stem}_overlay.png"))
    cf = np.asarray(Image.open(ses.out_dir / f"{ses.stem}_instances_color.png"))
    flat = w.model.instances[blob_id]
    rr, cc = flat[0] // 400, flat[0] % 400
    assert (cf[rr, cc] == 0).all()  # filament-only contract
    base = np.asarray(Image.open(img_path))
    assert not (ov[rr, cc] == np.repeat(base[rr, cc], 3)).all()  # blob visible

    # --- reopen the folder: classes recovered ---
    w2 = MainWindow()
    w2.open_folder(ses.out_dir)
    assert w2.model.ids() == w.model.ids()
    assert w2.model.blob_ids == {blob_id}
    np.testing.assert_array_equal(w2.model.instances[blob_id], w.model.instances[blob_id])

    # --- delete the blob, save again: stale blob files removed ---
    w2.delete_instances([blob_id])
    w2.save_all()
    assert not ses.path("blobs", "npz").exists()
    assert not ses.path("blobs", "tif").exists()

    w2._dirty = False
    w2.close()
    w._dirty = False
    w.close()
