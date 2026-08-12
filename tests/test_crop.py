"""Crop feature: banner detection, instance remapping, GUI round-trip."""

import numpy as np

from filament_annotator import processing as proc
from filament_annotator.model import AnnotationModel


def noise_image(shape=(200, 300), seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(100, 20, shape), 0, 255).astype(np.uint8)


def test_detect_bottom_banner():
    img = noise_image()
    img[160:, :] = 8  # solid dark banner
    img[170:180, 40:80] = 250  # "text"
    img[170:180, 120:200] = 250  # "scale bar"
    r = proc.detect_bottom_banner(img)
    assert r is not None
    assert abs(r - 160) <= 2


def test_detect_no_banner_on_plain_noise():
    assert proc.detect_bottom_banner(noise_image()) is None


def test_detect_bright_banner():
    img = noise_image()
    img[175:, :] = 252  # white banner variant
    img[180:190, 30:120] = 10
    r = proc.detect_bottom_banner(img)
    assert r is not None and abs(r - 175) <= 2


def test_model_cropped_remaps_and_drops():
    m = AnnotationModel(shape=(20, 30))
    inside, _ = m.create_instance(np.array([5 * 30 + 10, 5 * 30 + 11]))  # (5,10),(5,11)
    outside, _ = m.create_instance(np.array([18 * 30 + 2]))  # row 18 -> dropped
    straddle, _ = m.create_instance(np.array([9 * 30 + 4, 15 * 30 + 4]))  # rows 9,15
    nid = m.next_id

    c = m.cropped(2, 12, 3, 25)  # keep rows 2..12, cols 3..25 -> shape (10, 22)
    assert c.shape == (10, 22)
    assert c.next_id == nid  # ids never reused
    assert outside not in c.instances
    # (5,10) -> (3,7) in the new frame
    np.testing.assert_array_equal(c.instances[inside], [3 * 22 + 7, 3 * 22 + 8])
    np.testing.assert_array_equal(c.instances[straddle], [7 * 22 + 1])  # row 15 dropped


def test_gui_crop_roundtrip(tmp_path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PIL import Image

    from demo.make_demo_image import make_demo
    from filament_annotator import io_formats as iof
    from filament_annotator.canvas import Tool
    from filament_annotator.qt_compat import QtWidgets
    from filament_annotator.mainwindow import MainWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    demo = make_demo(shape=(320, 400), n_filaments=5, seed=3)
    demo[280:, :] = 5  # fake banner strip
    demo[290:300, 50:150] = 250
    img_path = tmp_path / "banner.png"
    Image.fromarray(demo).save(img_path)

    w = MainWindow()
    w.open_image(img_path)

    def hstroke(y, x0, x1, n=60):
        xs = np.linspace(x0, x1, n)
        return np.stack([np.full(n, float(y)), xs], axis=1)

    w.on_stroke(hstroke(50, 20, 350), Tool.PAINT)
    w.on_stroke(hstroke(295, 60, 140), Tool.PAINT)  # inside the banner region
    kept_id, banner_id = w.model.ids()

    # auto-detect finds the banner boundary
    r_cut = proc.detect_bottom_banner(w.display_u8)
    assert r_cut is not None and abs(r_cut - 280) <= 2

    w._apply_crop(0, r_cut, 0, 400)
    assert w.model.shape == (r_cut, 400)
    assert w.image.shape == (r_cut, 400)
    assert banner_id not in w.model.instances  # banner stroke dropped
    assert kept_id in w.model.instances
    assert w.history[-1].action == "crop"
    assert not w._undo  # undo history cleared on shape change

    # painting still works in the new frame
    w.on_stroke(hstroke(150, 20, 350), Tool.PAINT)

    w.save_all()
    out = w.session.out_dir
    inst, shape = iof.load_multilabel_npz(w.session.path("multilabel", "npz"))
    assert shape == (r_cut, 400)

    # saved original must be the CROPPED image so correction mode matches
    orig = np.asarray(Image.open(out / f"{w.session.stem}_original.png"))
    assert orig.shape == (r_cut, 400)

    # reopen the folder: shapes agree, instances recovered
    w2 = MainWindow()
    w2.open_folder(out)
    assert w2.model.shape == (r_cut, 400)
    assert w2.model.ids() == w.model.ids()
    w2._dirty = False
    w2.close()
    w._dirty = False
    w.close()
