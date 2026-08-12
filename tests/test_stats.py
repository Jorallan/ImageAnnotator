"""Statistics: angles, aggregates, heatmap, and the visibility toggles."""

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from filament_annotator import stats
from filament_annotator.model import AnnotationModel


def line_path(y0, x0, y1, x1, n=100):
    return np.stack([np.linspace(y0, y1, n), np.linspace(x0, x1, n)], axis=1)


def test_axial_angle():
    assert abs(stats.axial_angle_deg(line_path(50, 0, 50, 100)) - 0.0) < 1e-6  # horizontal
    assert abs(stats.axial_angle_deg(line_path(0, 50, 100, 50)) - 90.0) < 1e-6  # vertical
    # 45 deg going up-right in image coords (row decreases as col increases)
    assert abs(stats.axial_angle_deg(line_path(100, 0, 0, 100)) - 45.0) < 1e-6
    # axial: reversing direction gives the same orientation
    a = stats.axial_angle_deg(line_path(10, 10, 60, 90))
    b = stats.axial_angle_deg(line_path(60, 90, 10, 10))
    assert abs(a - b) < 1e-6


def test_mean_axial_wraps():
    # 10 deg and 170 deg average to 0/180, not 90
    m = stats.mean_axial_deg(np.array([10.0, 170.0]))
    assert min(m, 180.0 - m) < 1e-6


def crossing_model():
    """Horizontal + vertical filament crossing once, plus one blob."""
    m = AnnotationModel(shape=(60, 60))
    h = 30 * 60 + np.arange(5, 55)  # row 30
    v = np.arange(5, 55) * 60 + 30  # col 30
    m.create_instance(h)
    m.create_instance(v)
    blob = []
    for r in range(5, 15):
        blob.extend(r * 60 + np.arange(40, 52))
    m.create_instance(np.array(blob), blob=True)
    return m


def test_compute_stats_counts_and_crossings():
    m = crossing_model()

    def per_fil(cid):
        flat = m.instances[cid]
        rows, cols = flat // 60, flat % 60
        if np.ptp(rows) == 0:  # horizontal
            return (float(np.ptp(cols)), 1.0, 0.0)
        return (float(np.ptp(rows)), 1.0, 90.0)

    res = stats.compute_stats(m, per_fil)
    assert res.n_filaments == 2 and res.n_blobs == 1
    assert res.n_crossings == 1
    assert res.overlap_px == 1  # single shared pixel at (30, 30)
    assert res.blob_total_area == 120
    assert abs(res.blob_diameters[0] - 2 * np.sqrt(120 / np.pi)) < 1e-6
    assert res.total_fil_length == 98.0
    assert res.coverage_all > res.coverage_fil > 0
    # axial mean of 0 and 90 at equal weight is ill-defined but must not crash
    txt = res.summary_text()
    assert "filaments: 2" in txt and "blobs: 1" in txt and "1 region(s)" in txt


def test_density_heatmap():
    m = crossing_model()
    rgba, peak = stats.build_density_rgba(m, sigma=4.0)
    assert rgba.shape == (60, 60, 4)
    assert 0.0 < peak <= 1.0  # peak = max local coverage fraction
    assert rgba[10, 45, 3] > 180  # hottest inside the solid blob
    assert rgba[55, 5, 3] < 30  # near-transparent far from annotation
    # crossing denser than a single-filament stretch
    assert rgba[30, 30, 3] > rgba[30, 8, 3]

    empty = AnnotationModel(shape=(20, 20))
    _rgba, peak0 = stats.build_density_rgba(empty, sigma=4.0)
    assert peak0 == 0.0


def test_gui_toggles_and_stats_panel(tmp_path):
    from PIL import Image

    from demo.make_demo_image import make_demo
    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    img_path = tmp_path / "demo.png"
    Image.fromarray(make_demo(shape=(320, 400), n_filaments=4, seed=9)).save(img_path)
    w = MainWindow()
    w.show()  # dock visibility needs a visible parent, even offscreen
    w.open_image(img_path)

    def hstroke(y, x0, x1, n=60):
        xs = np.linspace(x0, x1, n)
        return np.stack([np.full(n, float(y)), xs], axis=1)

    w.on_stroke(hstroke(60, 20, 350), Tool.PAINT)
    w.act_blob_mode.setChecked(True)
    w._on_blob_mode()
    w.on_stroke(hstroke(200, 100, 180, n=20), Tool.PAINT)
    w.act_blob_mode.setChecked(False)
    fil_id, blob_id = w.model.ids()

    # visibility toggles hide exactly the right class
    w.controls.show_filaments.setChecked(False)
    assert w._effective_hidden() == {fil_id}
    w.controls.show_filaments.setChecked(True)
    w.controls.show_blobs.setChecked(False)
    assert w._effective_hidden() == {blob_id}
    w.controls.show_blobs.setChecked(True)
    assert w._effective_hidden() == set()

    # stats panel: open via toolbar toggle, check content
    w.toggle_stats()
    assert w.dock_stats.isVisible()
    txt = w.stats_panel.summary.text()
    assert "filaments: 1" in txt and "blobs: 1" in txt
    assert w.stats_panel.hist_length.values.size == 1

    # heatmap toggle drives the canvas layer + legend + colorbar
    w.stats_panel.heatmap.setChecked(True)
    assert w.canvas.heatmap_item.isVisible()
    assert not w.canvas.heatmap_item.pixmap().isNull()
    assert w.canvas._heat_peak is not None and 0 < w.canvas._heat_peak <= 1
    assert w.stats_panel.colorbar.peak == w.canvas._heat_peak
    w.stats_panel.heatmap.setChecked(False)
    assert not w.canvas.heatmap_item.isVisible()
    assert w.canvas._heat_peak is None
    assert w.stats_panel.colorbar.peak is None

    # stats auto-refresh on mutation while the dock is open
    w.on_stroke(hstroke(120, 20, 350), Tool.PAINT)
    assert "filaments: 2" in w.stats_panel.summary.text()

    w.toggle_stats()
    assert not w.dock_stats.isVisible()

    w._dirty = False
    w.close()
