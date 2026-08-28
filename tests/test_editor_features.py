"""Editor features: multi-image documents, ribbon, line/path tools, Otsu
auto-segment, auto-increment, incremental overlay renderer."""

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from filament_annotator import processing as proc
from filament_annotator.model import AnnotationModel
from filament_annotator.render import OverlayRenderer


# ---------------------------------------------------------------- otsu ------


def test_otsu_level_bimodal():
    vals = np.concatenate([np.full(500, 40), np.full(500, 200)]).astype(np.uint8)
    t = proc.otsu_level(vals)
    assert 40 <= t < 200


def test_otsu_segment_keeps_structure_only():
    """Scribble wider than a bright band -> only the band survives."""
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(60, 8, (80, 120)), 0, 255).astype(np.uint8)
    img[30:38, :] = 210  # bright horizontal band
    # scribble: rows 20..50 x cols 10..110 (much fatter than the band)
    scribble = []
    for r in range(20, 50):
        scribble.extend(r * 120 + np.arange(10, 110))
    scribble = np.asarray(scribble, dtype=np.int64)

    seg = proc.otsu_segment_stroke(
        img, scribble, polarity=1, smooth=False, force_connectivity=False
    )
    rows = seg // 120
    outside = np.sum((rows < 29) | (rows > 38))
    assert outside <= 3  # at most a few extreme-noise pixels leak the level
    assert len(seg) > 500
    # never leaks outside the scribble
    assert set(seg.tolist()) <= set(scribble.tolist())


def test_otsu_force_connectivity_drops_specks():
    rng = np.random.default_rng(1)
    img = np.clip(rng.normal(60, 5, (80, 120)), 0, 255).astype(np.uint8)
    img[30:36, 10:100] = 210  # main band
    img[50:53, 20:24] = 220  # disconnected bright speck
    scribble = []
    for r in range(25, 60):
        scribble.extend(r * 120 + np.arange(5, 110))
    scribble = np.asarray(scribble, dtype=np.int64)

    both = proc.otsu_segment_stroke(img, scribble, smooth=False, force_connectivity=False)
    assert (both // 120 >= 50).any()  # speck present without connectivity
    only = proc.otsu_segment_stroke(img, scribble, smooth=False, force_connectivity=True)
    assert not (only // 120 >= 50).any()  # dropped with connectivity


def test_otsu_dark_polarity():
    rng = np.random.default_rng(2)
    img = np.clip(rng.normal(190, 6, (60, 80)), 0, 255).astype(np.uint8)
    img[25:31, 5:75] = 30  # dark band
    scribble = []
    for r in range(18, 40):
        scribble.extend(r * 80 + np.arange(5, 75))
    seg = proc.otsu_segment_stroke(
        img, np.asarray(scribble), polarity=-1, smooth=False, force_connectivity=True
    )
    rows = np.unique(seg // 80)
    assert set(rows) <= set(range(24, 32))


# ------------------------------------------------- incremental renderer -----


def test_incremental_renderer_matches_full_recompute():
    rng = np.random.default_rng(3)
    shape = (40, 50)
    m = AnnotationModel(shape=shape)
    for _ in range(6):
        m.create_instance(rng.choice(2000, size=rng.integers(30, 120), replace=False))
    ids = m.ids()

    inc = OverlayRenderer(shape)

    def full(hidden, selected):
        fresh = OverlayRenderer(shape)
        return fresh.recompute(m, hidden, selected).copy()

    # initial
    np.testing.assert_array_equal(inc.recompute(m, set(), set()), full(set(), set()))
    # mutate an instance (array replaced -> identity diff must catch it)
    m.add_pixels(ids[0], np.arange(1500, 1560))
    np.testing.assert_array_equal(inc.recompute(m, set(), set()), full(set(), set()))
    # hide / unhide
    np.testing.assert_array_equal(inc.recompute(m, {ids[1]}, set()), full({ids[1]}, set()))
    np.testing.assert_array_equal(inc.recompute(m, set(), set()), full(set(), set()))
    # delete + create
    m.delete_instance(ids[2])
    nid, _ = m.create_instance(np.arange(100, 220))
    np.testing.assert_array_equal(inc.recompute(m, set(), set()), full(set(), set()))
    # snapshot/restore (undo path)
    snap = m.snapshot()
    m.remove_pixels(ids[0], np.arange(1500, 1560))
    inc.recompute(m, set(), set())
    m.restore(snap)
    np.testing.assert_array_equal(inc.recompute(m, set(), set()), full(set(), set()))
    # selection highlight still applied
    out_sel = inc.recompute(m, set(), {ids[0]})
    np.testing.assert_array_equal(out_sel, full(set(), {ids[0]}))


# ----------------------------------------------------------------- GUI -----


_APP = None  # strong reference — an unbound QApplication is destroyed instantly


def _mkwin(tmp_path, n=2):
    global _APP
    from PIL import Image

    from demo.make_demo_image import make_demo
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    paths = []
    for k in range(n):
        p = tmp_path / f"img{k}.png"
        Image.fromarray(make_demo(shape=(160, 200), n_filaments=3, seed=k)).save(p)
        paths.append(p)
    return w, paths


def hstroke(y, x0, x1, n=40):
    xs = np.linspace(x0, x1, n)
    return np.stack([np.full(n, float(y)), xs], axis=1)


def test_multi_document_independence(tmp_path):
    from filament_annotator.canvas import Tool

    w, paths = _mkwin(tmp_path)
    w.open_image(paths[0])
    w.open_image(paths[1])
    assert len(w.documents) == 2
    assert w._doc_index == 1  # newest active
    assert w.images_panel.list.count() == 2

    w.on_stroke(hstroke(40, 10, 180), Tool.PAINT)
    assert len(w.model.ids()) == 1
    assert w.documents[1].dirty and not w.documents[0].dirty

    w.switch_document(0)
    assert w.model.ids() == []  # first image untouched
    w.on_stroke(hstroke(60, 10, 180), Tool.PAINT)
    w.on_stroke(hstroke(90, 10, 180), Tool.PAINT)
    assert len(w.model.ids()) == 2

    w.switch_document(1)
    assert len(w.model.ids()) == 1  # state preserved across switches

    # opening an already-open path just switches
    w.open_image(paths[0])
    assert len(w.documents) == 2 and w._doc_index == 0

    # save all writes both annotations
    w.save_all_documents()
    assert not any(d.dirty for d in w.documents)
    for d in w.documents:
        assert d.session.path("multilabel", "npz").exists()

    # closing a clean document
    w.close_document(1)
    assert len(w.documents) == 1
    w.close_document(0)
    assert w.model is None and w._doc is None
    w.close()


def test_line_and_path_tools(tmp_path):
    from filament_annotator.canvas import Tool

    w, paths = _mkwin(tmp_path, n=1)
    w.open_image(paths[0])
    w.controls.auto_smooth.setChecked(True)

    # LINE: two endpoints -> full pipeline instance
    w.on_stroke(np.array([[30.0, 10.0], [40.0, 180.0]]), Tool.LINE)
    assert len(w.model.ids()) == 1
    assert "smoothed=1" in w.history[-1].note

    # PATH: vertices placed on the canvas, then rasterized via finish_path
    w.set_tool(Tool.PATH)
    for rc in ([80.0, 20.0], [95.0, 80.0], [85.0, 140.0], [100.0, 185.0]):
        w.canvas._path_pts.append(np.asarray(rc))
    assert w.canvas.has_open_path()
    w.canvas.finish_path()
    assert len(w.model.ids()) == 2
    assert "smoothed=1" in w.history[-1].note
    assert not w.canvas.has_open_path()

    # Backspace/cancel handling
    w.canvas._path_pts.append(np.asarray([10.0, 10.0]))
    w.canvas.pop_path_vertex()
    assert not w.canvas.has_open_path()
    w.canvas.finish_path()  # nothing to rasterize; must not crash
    assert len(w.model.ids()) == 2

    w._dirty = False
    w.close()


def test_auto_increment_toggle(tmp_path):
    from filament_annotator.canvas import Tool

    w, paths = _mkwin(tmp_path, n=1)
    w.open_image(paths[0])

    assert w.controls.auto_increment.isChecked()  # default: new instance per stroke
    w.on_stroke(hstroke(30, 10, 180), Tool.PAINT)
    w.on_stroke(hstroke(60, 10, 180), Tool.PAINT)
    assert len(w.model.ids()) == 2

    # off: strokes keep extending the CURRENT instance (the selected one)
    w.controls.auto_increment.setChecked(False)
    w._clear_selection()  # nothing current yet -> first stroke starts #3
    w.on_stroke(hstroke(90, 10, 180), Tool.PAINT)
    third = w.model.ids()[-1]
    area1 = w.model.area(third)
    w.on_stroke(hstroke(110, 10, 180), Tool.PAINT)
    assert len(w.model.ids()) == 3  # still three instances
    assert w.model.area(third) > area1  # the third one grew

    # with #2 selected instead, strokes extend #2
    w.selected = {2}
    before = w.model.area(2)
    w.on_stroke(hstroke(130, 10, 180), Tool.PAINT)
    assert len(w.model.ids()) == 3
    assert w.model.area(2) > before

    w._dirty = False
    w.close()


def test_otsu_rescues_dim_bundle():
    """A dim bundle + a bright speck under the scribble: strict Otsu keeps
    only the speck; the median fallback must rescue the bundle."""
    rng = np.random.default_rng(9)
    img = np.clip(rng.normal(50, 4, (100, 160)), 0, 255).astype(np.uint8)
    img[40:47, 10:150] = 74  # DIM band, barely above background
    img[42:44, 100:104] = 240  # bright speck inside the scribble
    scribble = []
    for r in range(36, 52):
        scribble.extend(r * 160 + np.arange(10, 150))
    scribble = np.asarray(scribble, dtype=np.int64)

    seg = proc.otsu_segment_stroke(
        img, scribble, polarity=1, smooth=True, kernel_size=2, force_connectivity=True
    )
    rows = seg // 160
    assert seg.size > 400  # substantial region, not just the speck
    assert np.median(rows) >= 39 and np.median(rows) <= 48  # it's the band


def test_otsu_background_subtraction_handles_illumination():
    """Same band contrast in a dark corner: the background-subtracted level
    must still find it."""
    rng = np.random.default_rng(10)
    yy, xx = np.mgrid[0:120, 0:200].astype(np.float64)
    illum = 40 + 120 * (xx / 200)  # strong left-right gradient
    img = illum + rng.normal(0, 3, (120, 200))
    img[60:66, 10:90] += 30  # band in the DARK half, dimmer in absolute terms
    img = np.clip(img, 0, 255).astype(np.float32)
    from scipy import ndimage as ndi

    bg = ndi.gaussian_filter(img, 15)
    scribble = []
    for r in range(54, 72):
        scribble.extend(r * 200 + np.arange(10, 90))
    scribble = np.asarray(scribble, dtype=np.int64)
    seg = proc.otsu_segment_stroke(
        img, scribble, polarity=1, smooth=False, force_connectivity=True, background=bg
    )
    rows = seg // 200
    assert seg.size > 200
    assert rows.min() >= 58 and rows.max() <= 67  # hugs the band


def test_otsu_gui_stroke(tmp_path):
    """Otsu auto-segment: the painted instance hugs the ridge, not the brush."""
    from PIL import Image

    global _APP
    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rng = np.random.default_rng(5)
    img = np.clip(rng.normal(50, 6, (160, 220)), 0, 255).astype(np.uint8)
    img[70:78, 10:210] = 200  # wide bright band
    p = tmp_path / "band.png"
    Image.fromarray(img).save(p)

    w = MainWindow()
    w.open_image(p)
    w.controls.polarity.setCurrentText("bright")
    w.controls.otsu_enabled.setChecked(True)
    w.canvas.set_brush_radius(12.0)  # sloppy fat brush

    w.on_stroke(hstroke(74, 20, 200), Tool.PAINT)
    cid = w.model.ids()[0]
    assert "otsu=1" in w.history[-1].note
    rows = np.unique(w.model.instances[cid] // 220)
    assert rows.min() >= 68 and rows.max() <= 80  # hugs the band, not the brush

    w._dirty = False
    w.close()


def test_auto_center_not_snaky(tmp_path):
    """Snaky-centerline regression: wide flat-crest fibre with brightness
    modulation + wobbly stroke + auto-center must yield a smooth ribbon."""
    from PIL import Image
    from scipy import ndimage as ndi

    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    global _APP
    _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    rng = np.random.default_rng(13)
    H, W = 300, 700
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    track = 150 + 10 * np.sin(xx / 120.0)
    img = np.clip(np.exp(-((yy - track) ** 2) / (2 * 6.0**2)) / 0.8, 0, 1)
    img *= 0.6 + 0.35 * np.sin(xx / 70.0)  # strong brightness modulation
    img = ndi.gaussian_filter(img, 1.0) + 0.1 + rng.normal(0, 0.02, (H, W))
    p = tmp_path / "flatcrest.png"
    Image.fromarray((np.clip(img, 0, 1.2) / 1.2 * 255).astype(np.uint8)).save(p)

    w = MainWindow()
    w.open_image(p)
    w.controls.polarity.setCurrentText("bright")
    w.controls.auto_center.setChecked(True)
    w.canvas.set_brush_radius(6.0)
    xs = np.linspace(30, 670, 90)
    pts = np.stack([150 + 10 * np.sin(xs / 120.0) + rng.normal(0, 2.0, xs.size), xs], axis=1)
    w.on_stroke(pts, Tool.PAINT)
    cid = w.model.ids()[0]

    flat = w.model.instances[cid]
    rows, cols = flat // W, flat % W
    centro = np.array([
        rows[cols == c].mean() for c in range(60, 640) if (cols == c).any()
    ])
    # jaggedness: deviation from a low-pass version of the centroid trace
    jag = float(np.std(centro - ndi.gaussian_filter1d(centro, 15)))
    assert jag < 0.6, f"snaky centerline: jag={jag:.2f}px"
    # and it actually follows the true track
    xs_c = np.array([c for c in range(60, 640) if (cols == c).any()])
    err = np.abs(centro - (150 + 10 * np.sin(xs_c / 120.0)))
    assert np.median(err) < 2.0

    w._dirty = False
    w.close()


def test_ribbon_structure(tmp_path):
    w, _paths = _mkwin(tmp_path, n=1)
    tabs = [w.ribbon.tabText(i) for i in range(w.ribbon.count())]
    assert tabs == ["Home", "Annotate", "Analyze", "View"]
    assert w.windowTitle() == "PLECTA Annotator Demo"
    from filament_annotator.canvas import Tool

    for t in (Tool.LINE, Tool.PATH):
        assert t in w.tool_actions
    w.close()


def test_controls_knob_interactions(tmp_path):
    """Conflicting knobs grey out: Otsu bypasses stroke smoothing/snapping."""
    w, paths = _mkwin(tmp_path, n=1)
    w.open_image(paths[0])
    c = w.controls

    # defaults: otsu off -> its sub-options disabled, assists enabled
    assert not c.otsu_smooth.isEnabled() and not c.otsu_connectivity.isEnabled()
    assert c.auto_smooth.isEnabled() and c.ridge_snap.isEnabled()

    c.ridge_snap.setChecked(True)
    assert c.snap_strength.isEnabled()
    assert w.canvas.snap_fn is not None

    c.otsu_enabled.setChecked(True)
    assert c.otsu_smooth.isEnabled() and c.otsu_connectivity.isEnabled()
    assert c.otsu_kernel.isEnabled()  # smooth is on by default
    assert not c.auto_smooth.isEnabled()  # bypassed while otsu is on
    assert not c.ridge_snap.isEnabled()
    assert not c.snap_strength.isEnabled()
    assert w.canvas.snap_fn is None  # snapping really off, not just greyed
    c.otsu_smooth.setChecked(False)
    assert not c.otsu_kernel.isEnabled()

    c.otsu_enabled.setChecked(False)
    assert c.auto_smooth.isEnabled() and c.ridge_snap.isEnabled()
    assert w.canvas.snap_fn is not None  # ridge_snap still checked

    # width-method dependencies unchanged
    c.width_method.setCurrentIndex(2)  # painted
    assert not c.width_smooth.isEnabled() and not c.auto_center.isEnabled()
    c.width_method.setCurrentIndex(0)
    assert c.width_smooth.isEnabled() and c.auto_center.isEnabled()

    w._dirty = False
    w.close()


# ------------------------------------------------------- shell / a11y ------


def test_score_bands_are_readable_without_colour():
    """Every band carries a marker and a word, so the score is not conveyed by
    colour alone, and the text colour is picked for contrast against it."""
    from filament_annotator.qt_compat import contrasting_text
    from filament_annotator.scoring import _score_band

    seen = set()
    for score in (100.0, 85.0, 70.0, 69.9, 55.0, 40.0, 39.9, 10.0, 0.0):
        marker, word, color = _score_band(score)
        assert marker and word
        seen.add(word)
        fg = contrasting_text(color)
        assert fg.name() in ("#000000", "#ffffff")
    assert seen == {"good", "check", "poor"}


def test_contrasting_text_picks_the_readable_side():
    from filament_annotator.qt_compat import QtGui, contrasting_text

    assert contrasting_text(QtGui.QColor(255, 255, 255)).name() == "#000000"
    assert contrasting_text(QtGui.QColor(0, 0, 0)).name() == "#ffffff"


def test_empty_state_and_panel_recovery(tmp_path):
    """A closed dock must be reachable again, and Reset layout restores the
    default arrangement."""
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()
    w.show()

    assert not w.canvas._image_set  # empty state is what gets painted

    w.dock_controls.close()
    assert not w.dock_controls.isVisible()
    w.dock_controls.toggleViewAction().trigger()  # the View-tab button
    assert w.dock_controls.isVisible()

    w.dock_stats.show()
    w.reset_layout()
    assert not w.dock_stats.isVisible()  # default has Statistics closed
    assert w.dock_controls.isVisible()
    w.close()


def test_drop_opens_images_and_ignores_junk(tmp_path):
    from PIL import Image

    from filament_annotator.qt_compat import QtCore, QtGui, QtWidgets
    from filament_annotator.mainwindow import MainWindow

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow()

    img = tmp_path / "drop.png"
    Image.fromarray(np.full((64, 64), 90, np.uint8)).save(img)
    junk = tmp_path / "notes.txt"
    junk.write_text("not an image", encoding="utf-8")

    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(img)), QtCore.QUrl.fromLocalFile(str(junk))])
    ev = QtGui.QDropEvent(
        QtCore.QPointF(10, 10),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    w.dropEvent(ev)
    assert len(w.documents) == 1  # the .txt was ignored
    assert w.documents[0].source_path == img

    for d in w.documents:
        d.dirty = False
    w.close()
