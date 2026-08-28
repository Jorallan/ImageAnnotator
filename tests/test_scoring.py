"""Segmentation scoring: real structure scores high, hallucinated low —
independent of absolute grey level."""

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from filament_annotator import processing as proc
from filament_annotator import scoring


def ridge_image(shape=(300, 400), sigma=2.5, amp=1.0, y0=150.0, noise=0.04, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    img = amp * np.exp(-((yy - y0) ** 2) / (2 * sigma**2))
    # uneven illumination: grey levels are NOT consistent across the frame
    img += 0.3 + 0.25 * np.sin(xx / shape[1] * 3.0)
    img += rng.normal(0, noise, shape)
    return img.astype(np.float32)


def centerline(y, x0, x1, n=120):
    xs = np.linspace(x0, x1, n)
    return np.stack([np.full(n, float(y)), xs], axis=1)


def test_filament_on_ridge_beats_hallucinated():
    img = ridge_image()
    bg = proc.estimate_background(img, sigma=25)
    noise = proc.estimate_noise(img)

    on_ridge, _ = scoring.score_filament(img, bg, noise, centerline(150, 20, 380), 5.9, 1)
    on_nothing, _ = scoring.score_filament(img, bg, noise, centerline(60, 20, 380), 5.9, 1)

    assert on_ridge > 65
    assert on_nothing < 40
    assert on_ridge > on_nothing + 30


def test_filament_score_survives_illumination_gradient():
    """Same ridge, brighter half vs darker half: scores must be comparable."""
    img = ridge_image()
    bg = proc.estimate_background(img, sigma=25)
    noise = proc.estimate_noise(img)
    left, _ = scoring.score_filament(img, bg, noise, centerline(150, 20, 190), 5.9, 1)
    right, _ = scoring.score_filament(img, bg, noise, centerline(150, 210, 380), 5.9, 1)
    assert abs(left - right) < 20


def test_filament_wrong_width_penalised():
    img = ridge_image()
    bg = proc.estimate_background(img, sigma=25)
    noise = proc.estimate_noise(img)
    good_w, _ = scoring.score_filament(img, bg, noise, centerline(150, 20, 380), 5.9, 1)
    bad_w, _ = scoring.score_filament(img, bg, noise, centerline(150, 20, 380), 30.0, 1)
    assert good_w > bad_w


def test_blob_scoring_contrast_and_holes():
    rng = np.random.default_rng(1)
    img = (0.4 + rng.normal(0, 0.03, (200, 200))).astype(np.float32)
    img[60:120, 60:130] += 0.5  # a real bright blob region
    bg = proc.estimate_background(img, sigma=25)
    noise = proc.estimate_noise(img)

    mask_real = np.zeros((80, 90), dtype=bool)
    mask_real[10:70, 10:80] = True  # aligned with the bright region (origin 50,50)
    real, details = scoring.score_blob(img, bg, noise, mask_real, (50, 50))

    mask_fake = np.zeros((60, 60), dtype=bool)
    mask_fake[10:50, 10:50] = True  # empty corner
    fake, _ = scoring.score_blob(img, bg, noise, mask_fake, (140, 10))

    assert real > 60
    assert fake < 40

    # holes are penalised
    mask_holey = mask_real.copy()
    mask_holey[25:55, 30:60] = False
    holey, _ = scoring.score_blob(img, bg, noise, mask_holey, (50, 50))
    assert holey < real


def test_dark_blob_scores_too():
    """Blob polarity is free: darker-than-surroundings also counts."""
    rng = np.random.default_rng(2)
    img = (0.7 + rng.normal(0, 0.03, (200, 200))).astype(np.float32)
    img[80:140, 80:140] -= 0.4
    bg = proc.estimate_background(img, sigma=25)
    noise = proc.estimate_noise(img)
    mask = np.zeros((80, 80), dtype=bool)
    mask[10:70, 10:70] = True
    dark, _ = scoring.score_blob(img, bg, noise, mask, (70, 70))
    assert dark > 60


def dense_mat_image(shape=(300, 400), n=24, sigma=2.0, seed=3):
    """Heavily covered filament mat: the failure case for naive global
    statistics (structure dominates any full-image MAD)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    img = np.zeros(shape)
    rows = np.linspace(10, shape[0] - 10, n)
    slopes = rng.uniform(-0.15, 0.15, n)
    for y0, sl in zip(rows, slopes):
        img += 0.8 * np.exp(-((yy - (y0 + sl * xx)) ** 2) / (2 * sigma**2))
    img = np.clip(img, 0, 1.2)
    img += 0.25 + rng.normal(0, 0.04, shape)
    return img.astype(np.float32), rows, slopes


def test_scoring_on_dense_mat():
    """Real instances on a dense mat must still score high — regression for
    noise inflation by structure."""
    img, rows, slopes = dense_mat_image()
    bg = proc.estimate_background(img, sigma=25)
    noise = proc.estimate_noise(img)
    # noise must reflect pixel noise (~0.04), not structure (~0.3)
    assert noise < 0.1

    scores = []
    for y0, sl in list(zip(rows, slopes))[5:15]:
        xs = np.linspace(10, 390, 100)
        path = np.stack([y0 + sl * xs, xs], axis=1)
        s, _d = scoring.score_filament(img, bg, noise, path, 4.7, 1)
        scores.append(s)
    assert np.median(scores) > 60, scores


def test_consensus_polarity():
    img, rows, slopes = dense_mat_image()
    bg = proc.estimate_background(img, sigma=25)
    xs = np.linspace(10, 390, 60)
    paths = [np.stack([y0 + sl * xs, xs], axis=1) for y0, sl in zip(rows[:6], slopes[:6])]
    assert scoring.consensus_polarity(img, bg, paths) == 1
    # inverted image: same annotations -> dark polarity detected
    inv = (1.6 - img).astype(np.float32)
    bg_inv = proc.estimate_background(inv, sigma=25)
    assert scoring.consensus_polarity(inv, bg_inv, paths) == -1
    assert scoring.consensus_polarity(img, bg, [], fallback=-1) == -1


def test_gui_auto_center_corrects_shifted_stroke(tmp_path):
    from PIL import Image

    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    img = (np.clip(ridge_image(noise=0.03), 0, 2) * 120).astype(np.uint8)
    img_path = tmp_path / "ridge.png"
    Image.fromarray(img).save(img_path)

    w = MainWindow()
    w.open_image(img_path)
    w.controls.polarity.setCurrentText("bright")
    w.controls.auto_smooth.setChecked(True)

    def mean_row(cid):
        return float((w.model.instances[cid] // img.shape[1]).mean())

    # stroke painted 5 px off the ridge (true crest at row 150)
    w.controls.auto_center.setChecked(True)
    w.on_stroke(centerline(155, 20, 380), Tool.PAINT)
    centered = w.model.ids()[-1]
    assert abs(mean_row(centered) - 150.0) < 1.5  # pulled onto the crest

    w.controls.auto_center.setChecked(False)
    w.on_stroke(centerline(155, 20, 380), Tool.PAINT)
    kept = w.model.ids()[-1]
    assert abs(mean_row(kept) - 155.0) < 1.5  # stays where painted

    w._dirty = False
    w.close()


def test_gui_score_panel(tmp_path):
    from PIL import Image

    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    img = (np.clip(ridge_image(noise=0.03), 0, 2) * 120).astype(np.uint8)
    img_path = tmp_path / "ridge.png"
    Image.fromarray(img).save(img_path)

    w = MainWindow()
    w.show()
    w.open_image(img_path)
    w.controls.polarity.setCurrentText("bright")

    w.controls.auto_smooth.setChecked(False)
    w.on_stroke(centerline(150, 20, 380), Tool.PAINT)  # on the real ridge
    w.on_stroke(centerline(60, 20, 380), Tool.PAINT)  # hallucinated
    good_id, bad_id = w.model.ids()

    w.right_tabs.setCurrentWidget(w.score_panel)  # triggers refresh
    assert w.score_panel.table.rowCount() == 2
    # worst first: hallucinated instance on top
    top_id = w.score_panel.table.item(0, 0).data(0x0100)  # Qt.UserRole
    assert top_id == bad_id
    # the cell shows a band marker with the number; the raw score is in UserRole
    top_score = float(w.score_panel.table.item(0, 2).data(0x0100))
    bottom_score = float(w.score_panel.table.item(1, 2).data(0x0100))
    assert bottom_score > top_score
    assert w.score_panel.table.item(0, 2).text().split()[0] in ("●", "▲", "■")

    # clicking a row selects the instance on the canvas...
    w.score_panel._on_cell_clicked(0, 0)
    assert w.selected == {bad_id}
    # ...and the selection renders on its own full-opacity layer
    assert not w.canvas.selection_item.pixmap().isNull()
    assert w.canvas.selection_item.opacity() == 1.0
    assert w.canvas.selection_item.zValue() > w.canvas.overlay_item.zValue()
    w.selected = set()
    w._refresh_overlay()
    assert w.canvas.selection_item.pixmap().isNull()  # cleared with selection

    # canvas-side selection (Select tool click) highlights the row in the
    # currently open panel — Scores tab is active here
    from filament_annotator.qt_compat import Qt

    w.on_select_click(150.0, 200.0, Qt.KeyboardModifier.NoModifier)
    assert w.selected == {good_id}
    sel_rows = {i.row() for i in w.score_panel.table.selectedItems()}
    assert len(sel_rows) == 1
    row = sel_rows.pop()
    assert w.score_panel.table.item(row, 0).data(Qt.ItemDataRole.UserRole) == good_id
    # and the Instances table selects the same instance
    inst_sel = [
        i.data(Qt.ItemDataRole.UserRole)
        for i in w.instances_panel.table.selectedItems()
        if i.column() == 0
    ]
    assert inst_sel == [good_id]

    # labels carry the shortcut letter underlined via combining low line
    UL = "̲"
    assert w.tool_actions[Tool.PAINT].text() == f"P{UL}aint"
    assert "P" in [s.toString() for s in w.tool_actions[Tool.PAINT].shortcuts()]
    assert "B" in [s.toString() for s in w.tool_actions[Tool.PAINT].shortcuts()]  # legacy
    assert w.tool_actions[Tool.ERASE].text() == f"E{UL}rase"
    assert w.tool_actions[Tool.SELECT].text() == f"S{UL}elect"
    assert w.tool_actions[Tool.CROP].text() == f"Crop (K{UL})"
    all_texts = [a.text() for a in w.findChildren(type(w.tool_actions[Tool.PAINT]))]
    assert f"J{UL}oin" in all_texts
    assert f"Sm{UL}ooth" in all_texts
    assert f"Bridg{UL}es" in all_texts

    w._dirty = False
    w.close()
