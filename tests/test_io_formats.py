"""Format-contract tests: the .npz must round-trip through the downstream
pipeline's reference loader verbatim; TIFF/CSV/JSON companions must match
their specs."""

import csv
import json

import numpy as np
import pytest
import tifffile

from filament_annotator import io_formats as iof


# --- reference loader copied VERBATIM from the pipeline spec -----------------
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
    return masks  # dict[int, np.ndarray[bool, (H,W)]]
# ---------------------------------------------------------------------------


def random_instances(shape=(60, 80), seed=0, n=5, overlap=True):
    rng = np.random.default_rng(seed)
    H, W = shape
    inst = {}
    ids = rng.choice(np.arange(1, 500), size=n, replace=False)
    for cid in ids:
        k = int(rng.integers(20, 200))
        flat = rng.choice(H * W, size=k, replace=False)
        inst[int(cid)] = np.unique(flat.astype(np.int64))
    if overlap:  # force shared pixels between the first two ids
        a, b = sorted(inst)[:2]
        shared = np.arange(0, 40, dtype=np.int64)
        inst[a] = np.union1d(inst[a], shared)
        inst[b] = np.union1d(inst[b], shared)
    return inst


def test_npz_roundtrip_reference_loader(tmp_path):
    shape = (60, 80)
    inst = random_instances(shape)
    p = tmp_path / "x_multilabel.npz"
    iof.save_multilabel_npz(p, inst, shape)

    masks = load_multilabel_npz(p)  # the pipeline's own loader
    assert sorted(masks) == sorted(inst)
    for cid, flat in inst.items():
        assert masks[cid].shape == shape
        assert masks[cid].dtype == bool
        got = np.flatnonzero(masks[cid].ravel())
        np.testing.assert_array_equal(got, np.sort(flat))
    # overlap must survive: some pixel owned by >1 instance
    total = np.stack(list(masks.values())).sum(axis=0)
    assert (total > 1).any()


def test_npz_internal_roundtrip(tmp_path):
    shape = (30, 40)
    inst = random_instances(shape, seed=3)
    p = tmp_path / "y_multilabel.npz"
    iof.save_multilabel_npz(p, inst, shape)
    got, got_shape = iof.load_multilabel_npz(p)
    assert got_shape == shape
    for cid in inst:
        np.testing.assert_array_equal(got[cid], np.sort(inst[cid]))


def test_npz_empty(tmp_path):
    p = tmp_path / "e_multilabel.npz"
    iof.save_multilabel_npz(p, {}, (10, 10))
    masks = load_multilabel_npz(p)
    assert masks == {}


def test_flat_labels_rules():
    shape = (4, 4)
    # id 7 covers 3 px, id 2 covers 2 px, overlap at pixel 5
    inst = {7: np.array([4, 5, 6]), 2: np.array([5, 9])}
    lab = iof.render_flat_labels(inst, shape, rule="longest")
    assert lab.ravel()[5] == 7  # larger instance wins
    assert lab.ravel()[4] == 7 and lab.ravel()[9] == 2
    lab = iof.render_flat_labels(inst, shape, rule="lowest")
    assert lab.ravel()[5] == 2
    lab = iof.render_flat_labels(inst, shape, rule="highest")
    assert lab.ravel()[5] == 7
    lab = iof.render_flat_labels(inst, shape, rule="random")
    assert lab.ravel()[5] in (2, 7)
    assert lab.dtype == np.uint16


def test_flat_labels_brightest_darkest():
    shape = (4, 4)
    # both instances share pixel 5; id 2 lies on brighter pixels
    inst = {7: np.array([4, 5, 6]), 2: np.array([5, 9])}
    image = np.zeros(shape, dtype=np.float32)
    image.ravel()[[5, 9]] = 200.0  # id 2's pixels bright
    image.ravel()[[4, 6]] = 50.0  # id 7 mostly dim
    lab = iof.render_flat_labels(inst, shape, rule="brightest", image=image)
    assert lab.ravel()[5] == 2  # brighter instance on top
    lab = iof.render_flat_labels(inst, shape, rule="darkest", image=image)
    assert lab.ravel()[5] == 7
    import pytest as _pytest

    with _pytest.raises(ValueError):
        iof.render_flat_labels(inst, shape, rule="brightest")  # image required


def test_flat_labels_uint32_for_large_ids(tmp_path):
    inst = {70000: np.array([0, 1])}
    lab = iof.render_flat_labels(inst, (2, 2), rule="longest")
    assert lab.dtype == np.uint32
    p = tmp_path / "big_labels.tif"
    iof.save_labels_tif(p, inst, (2, 2))
    back, shape = iof.load_labels_tif(p)
    np.testing.assert_array_equal(back[70000], [0, 1])


def test_labels_tif_roundtrip(tmp_path):
    shape = (50, 60)
    inst = random_instances(shape, seed=5, overlap=False)
    p = tmp_path / "z_labels.tif"
    iof.save_labels_tif(p, inst, shape, rule="longest")
    raw = tifffile.imread(str(p))
    assert raw.dtype == np.uint16
    back, got_shape = iof.load_labels_tif(p)
    assert got_shape == shape
    assert sorted(back) == sorted(inst)  # no overlap -> lossless


def test_multipage_tif_roundtrip(tmp_path):
    shape = (30, 40)
    inst = random_instances(shape, seed=8)
    p = tmp_path / "m_multilabel.tif"
    side = tmp_path / "m_multilabel_ids.json"
    iof.save_multilabel_tif(p, side, inst, shape)

    doc = json.loads(side.read_text())
    assert doc["page_to_id"] == sorted(inst)
    pages = tifffile.imread(str(p))
    assert pages.shape[0] == len(inst)
    for k, cid in enumerate(sorted(inst)):  # pages valued at the instance id
        vals = np.unique(pages[k])
        assert set(vals.tolist()) <= {0, cid}

    back, got_shape = iof.load_multilabel_tif(p, side)
    assert got_shape == shape
    for cid in inst:
        np.testing.assert_array_equal(back[cid], np.sort(inst[cid]))


def test_preview_pngs(tmp_path):
    from PIL import Image

    shape = (20, 30)
    inst = {1: np.array([0, 1, 2]), 3: np.array([2, 3])}
    bg = np.full(shape, 128, dtype=np.uint8)
    iof.save_preview_pngs(tmp_path, "s_manual", inst, shape, bg, alpha=0.72)

    ov = np.asarray(Image.open(tmp_path / "s_manual_overlay.png"))
    cf = np.asarray(Image.open(tmp_path / "s_manual_instances_color.png"))
    op = np.asarray(Image.open(tmp_path / "s_manual_overlap.png"))

    assert ov.shape == (*shape, 3) and cf.shape == (*shape, 3)
    # overlap mask: only pixel 2 is shared
    assert op.ravel()[2] == 255 and op.ravel()[3] == 0 and op.dtype == np.uint8
    # colour field: pixel 0 belongs only to id 1 -> exact id_color(1)
    from filament_annotator.colors import id_color_u8

    np.testing.assert_array_equal(cf.reshape(-1, 3)[0], id_color_u8(1))
    # pixel 2 is the average of id 1 and id 3 colours
    expect = np.mean([id_color_u8(1), id_color_u8(3)], axis=0)
    assert np.abs(cf.reshape(-1, 3)[2].astype(float) - expect).max() <= 1.0
    # overlay: background pixel stays grey, instance pixel is blended
    np.testing.assert_array_equal(ov.reshape(-1, 3)[10], [128, 128, 128])
    blended = 0.28 * (128 / 255) + 0.72 * (np.array(id_color_u8(1)) / 255)
    assert np.abs(ov.reshape(-1, 3)[0].astype(float) - blended * 255).max() <= 1.5


def test_history_csv(tmp_path):
    entries = [
        iof.HistoryEntry(1, "paint", [], 5, 120, "smoothed=1;width=4.20;wmethod=fwhm"),
        iof.HistoryEntry(2, "join", [39, 110, 120], 39, 617, "merged_area=2451"),
        iof.HistoryEntry(3, "delete", [5], None, 120, ""),
    ]
    p = tmp_path / "h_history.csv"
    iof.save_history_csv(p, entries)

    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["step", "action", "ids_before", "id_after", "pixels_changed", "note"]
    assert rows[2] == ["2", "join", "39;110;120", "39", "617", "merged_area=2451"]
    assert rows[3][3] == ""

    back = iof.load_history_csv(p)
    assert back[1].ids_before == [39, 110, 120]
    assert back[1].id_after == 39
    assert back[2].id_after is None


def test_centerline_json_roundtrip(tmp_path):
    p = tmp_path / "c_centerlines.json"
    fil = [{"id": 4, "centerline_xy": [(1.5, 2.5), (3.0, 4.0)], "width_px": 6.2}]
    iof.save_centerline_json(p, (100, 200), fil, default_width_px=5.0)
    shape, dw, back = iof.load_centerline_json(p)
    assert shape == (100, 200) and dw == 5.0
    assert back[0]["id"] == 4 and back[0]["width_px"] == 6.2
    assert back[0]["centerline_xy"][0] == [1.5, 2.5]


def test_discovery_priorities(tmp_path):
    shape = (10, 10)
    inst = {1: np.array([0, 1])}
    # a folder with several generations of outputs
    iof.save_labels_tif(tmp_path / "img_labels.tif", inst, shape)
    iof.save_labels_tif(tmp_path / "img_post_labels.tif", inst, shape)
    iof.save_labels_tif(tmp_path / "img_manual_labels.tif", inst, shape)
    (tmp_path / "img_original.png").write_bytes(b"")
    (tmp_path / "img_overlay.png").write_bytes(b"")

    found = iof.discover_inputs(tmp_path)
    assert found.label_tif.name == "img_manual_labels.tif"  # highest priority
    assert found.background.name == "img_original.png"
    assert found.base_stem == "img"


def test_discovery_prefers_npz(tmp_path):
    shape = (10, 10)
    inst = {1: np.array([0, 1]), 2: np.array([1, 2])}  # overlap at 1
    iof.save_labels_tif(tmp_path / "img_manual_labels.tif", inst, shape)
    iof.save_multilabel_npz(tmp_path / "img_manual_multilabel.npz", inst, shape)
    found = iof.discover_inputs(tmp_path)
    assert found.multilabel_npz is not None
    assert found.multilabel_npz.name == "img_manual_multilabel.npz"


def test_discovery_skips_multilabel_tif_as_labels(tmp_path):
    shape = (10, 10)
    inst = {1: np.array([0, 1])}
    iof.save_multilabel_tif(
        tmp_path / "img_multilabel.tif", tmp_path / "img_multilabel_ids.json", inst, shape
    )
    found = iof.discover_inputs(tmp_path)
    assert found.label_tif is None  # page stack must not be mistaken for labels
    assert found.multilabel_tif is not None


def test_save_session_naming(tmp_path):
    img = tmp_path / "sample7.tif"
    ses = iof.SaveSession.for_image(img)
    assert ses.out_dir == tmp_path / "sample7_manual"
    assert ses.path("labels", "tif").name == "sample7_manual_labels.tif"
    assert ses.path("multilabel", "npz").name == "sample7_manual_multilabel.npz"
    assert ses.path("history", "csv").name == "sample7_manual_history.csv"

    # reopening the manual folder must not nest another _manual level
    ses2 = iof.SaveSession.for_folder(tmp_path / "sample7_manual", "sample7_manual", None)
    assert ses2.out_dir == tmp_path / "sample7_manual"
    assert ses2.stem == "sample7_manual"
