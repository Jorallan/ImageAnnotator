"""Algorithm tests: smoothing, widths, snapping, bridges, model operations."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from filament_annotator import processing as proc
from filament_annotator.model import AnnotationModel


def synth_filament(shape=(200, 300), sigma=2.0, amp=1.0, y0=100.0, slope=0.1):
    """Straight-ish bright filament with gaussian cross-section on flat bg."""
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    center = y0 + slope * xx
    img = amp * np.exp(-((yy - center) ** 2) / (2 * sigma**2))
    return img.astype(np.float32)


# ---------------------------------------------------------------- strokes ---


def test_stroke_to_flat_basic():
    pts = np.array([[10.0, 5.0], [10.0, 40.0]])
    flat = proc.stroke_to_flat(pts, 3.0, (50, 60))
    assert flat.size > 0
    rows, cols = flat // 60, flat % 60
    assert rows.min() >= 7 and rows.max() <= 13
    assert cols.min() >= 2 and cols.max() <= 43
    assert np.all(np.diff(flat) > 0)  # sorted unique


def test_stroke_clips_to_bounds():
    pts = np.array([[-5.0, -5.0], [5.0, 5.0]])
    flat = proc.stroke_to_flat(pts, 4.0, (20, 20))
    assert flat.size > 0
    assert flat.min() >= 0 and flat.max() < 400


def test_variable_radius_stroke():
    pts = np.array([[25.0, 5.0], [25.0, 95.0]])
    radii = np.array([2.0, 8.0])
    flat = proc.stroke_to_flat(pts, radii, (50, 100))
    rows, cols = flat // 100, flat % 100
    left = rows[cols < 20]
    right = rows[cols > 80]
    assert (left.max() - left.min()) < (right.max() - right.min())  # widens


# --------------------------------------------------------------- skeleton ---


def test_skeleton_main_path_orders_endpoints():
    mask = np.zeros((40, 80), dtype=bool)
    mask[18:23, 5:75] = True  # thick horizontal bar
    path = proc.skeleton_main_path(mask)
    assert path is not None and len(path) >= 50
    # ends near the bar's short edges
    ends = {tuple(np.round(path[0]).astype(int)), tuple(np.round(path[-1]).astype(int))}
    cs = sorted(c for _r, c in ends)
    assert cs[0] < 15 and cs[1] > 65


def test_skeleton_ignores_side_branch():
    mask = np.zeros((60, 100), dtype=bool)
    mask[29:32, 5:95] = True  # main stroke
    mask[10:29, 49:52] = True  # short spur
    path = proc.skeleton_main_path(mask)
    rows = path[:, 0]
    assert np.all(rows > 20)  # path stays on the long horizontal branch


# -------------------------------------------------------------- smoothing ---


def test_smooth_path_reduces_jitter():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 200, 200)
    y = 50 + 0.1 * x + rng.normal(0, 1.5, size=x.size)  # jittery hand line
    path = np.stack([y, x], axis=1)
    sm = proc.smooth_path(path, strength=6.0)

    def roughness(p):
        d = np.diff(p, axis=0)
        ang = np.arctan2(d[:, 0], d[:, 1])
        return np.abs(np.diff(np.unwrap(ang))).sum()

    assert roughness(sm) < 0.4 * roughness(path)
    # endpoints stay close to where the user drew
    assert np.linalg.norm(sm[0] - path[0]) < 6
    assert np.linalg.norm(sm[-1] - path[-1]) < 6


def test_smooth_path_short_input():
    p2 = np.array([[0.0, 0.0], [3.0, 4.0]])
    sm = proc.smooth_path(p2, strength=5.0)
    assert len(sm) >= 2


# ------------------------------------------------------------------ width ---


def test_fwhm_width_of_gaussian_filament():
    sigma = 2.5
    img = synth_filament(sigma=sigma, amp=1.0)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 290, 100)
    center = np.stack([100 + 0.1 * xs, xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    good = prof.width[np.isfinite(prof.width)]
    assert good.size > 50
    expected = 2.3548 * sigma  # FWHM of a gaussian
    assert abs(np.median(good) - expected) < 0.5


def test_fwhm_nan_off_filament():
    img = synth_filament(sigma=2.0)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 290, 40)
    center = np.stack([np.full_like(xs, 30.0), xs], axis=1)  # far from ridge
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    assert np.isnan(prof.width).mean() > 0.9


def test_dynamic_radii_follow_taper():
    """A filament whose true width tapers must yield a tapering ribbon."""
    H, W = 200, 400
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sig = 1.5 + 2.5 * (xx / W)  # sigma 1.5 -> 4.0 along x
    img = np.exp(-((yy - 100.0) ** 2) / (2 * sig**2)).astype(np.float32)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 390, 150)
    center = np.stack([np.full_like(xs, 100.0), xs], axis=1)

    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    dense = proc.densify_polyline(center, spacing=0.75)
    got = proc.dynamic_radii(prof, dense)
    assert got is not None
    radii, med = got
    assert len(radii) == len(dense)
    k = len(radii) // 5
    left, right = float(np.mean(radii[:k])), float(np.mean(radii[-k:]))
    assert right > left * 1.5  # ribbon follows the taper
    # absolute scale sane: FWHM(sigma)/2 = 1.177*sigma
    assert abs(left - 1.177 * 1.8) < 0.8
    assert abs(right - 1.177 * 3.7) < 1.2


def test_dynamic_radii_rejects_unmeasurable():
    prof = proc.WidthProfile(
        np.arange(10.0), np.full(10, np.nan), "fwhm", np.full(10, np.nan)
    )
    dense = np.stack([np.full(50, 5.0), np.linspace(0, 40, 50)], axis=1)
    assert proc.dynamic_radii(prof, dense) is None


def test_fwhm_unbiased_by_elevated_background():
    """Dense-mat regression: an over-estimated smooth background must not
    shrink the measured width (half-max is referenced to local minima)."""
    sigma = 3.0
    img = synth_filament(sigma=sigma, amp=1.0) + 0.4  # true background 0.4
    bg = np.full_like(img, 0.9)  # background OVER-estimated (dense mat effect)
    xs = np.linspace(10, 290, 80)
    center = np.stack([100 + 0.1 * xs, xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    good = prof.width[np.isfinite(prof.width)]
    assert good.size > 40
    expected = 2.3548 * sigma  # 7.06 px — old global-baseline code gave ~4.5
    assert abs(np.median(good) - expected) < 0.6


def test_fwhm_wide_filament_needs_wide_window():
    """A ~17px-wide filament must be measurable with an adaptive window."""
    sigma = 7.0  # FWHM ~16.5 px, beyond the default 12 px half-window
    img = synth_filament(shape=(200, 300), sigma=sigma, amp=1.0, slope=0.0)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 290, 60)
    center = np.stack([np.full_like(xs, 100.0), xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1, profile_halfwidth=34.0)
    good = prof.width[np.isfinite(prof.width)]
    assert good.size > 30
    assert abs(np.median(good) - 2.3548 * sigma) < 1.2


def test_ridge_snap_tracks_dim_ridge_next_to_bright_one():
    """Painting along a dim ridge must not teleport onto a brighter
    neighbour, and tracking keeps the stroke on one ridge."""
    H, W = 200, 300
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = (
        0.55 * np.exp(-((yy - 100.0) ** 2) / (2 * 2.0**2))  # dim ridge (target)
        + 1.0 * np.exp(-((yy - 112.0) ** 2) / (2 * 2.0**2))  # bright neighbour
    ).astype(np.float32)
    sn = proc.RidgeSnapper(img, np.zeros_like(img), polarity=1)
    sn.begin_stroke()
    rng = np.random.default_rng(0)
    rows = []
    for x in range(40, 260, 2):
        p = sn.snap(
            np.array([101.0 + rng.normal(0, 1.0), float(x)]),
            np.array([0.0, 1.0]),
            radius=8.0,
            strength=1.0,
            width_hint=4.0,
        )
        rows.append(p[0])
    rows = np.asarray(rows)
    assert np.abs(rows - 100.0).max() < 2.5  # stayed on the dim ridge
    assert np.abs(rows[20:] - 100.0).mean() < 1.0  # converged onto it


def test_ridge_snap_begin_stroke_resets_tracking():
    img = synth_filament(sigma=2.0, y0=100.0, slope=0.0)
    sn = proc.RidgeSnapper(img, np.zeros_like(img), polarity=1)
    sn.begin_stroke()
    sn.snap(np.array([103.0, 50.0]), np.array([0.0, 1.0]), radius=8.0, strength=1.0)
    assert sn._prev_ridge is not None
    sn.begin_stroke()
    assert sn._prev_ridge is None


def test_fwhm_records_peak_offsets():
    """A centerline painted off the ridge: width stays right and the offset
    field reports where the crest actually is."""
    sigma = 3.0
    img = synth_filament(sigma=sigma, amp=1.0, slope=0.0)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 290, 80)
    center = np.stack([np.full_like(xs, 104.0), xs], axis=1)  # 4 px off ridge
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    good_w = prof.width[np.isfinite(prof.width)]
    assert abs(np.median(good_w) - 2.3548 * sigma) < 0.6  # width unaffected
    good_o = prof.offset[np.isfinite(prof.offset)]
    assert good_o.size > 40
    assert abs(np.median(np.abs(good_o)) - 4.0) < 0.8  # crest 4 px away


def test_recenter_path_moves_onto_ridge():
    sigma = 3.0
    img = synth_filament(sigma=sigma, amp=1.0, slope=0.0)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 290, 80)
    shifted = np.stack([np.full_like(xs, 104.0), xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, shifted, polarity=1)
    fixed = proc.recenter_path(shifted, prof, max_shift=8.0)
    assert fixed is not None
    mid = fixed[10:-10]
    assert np.abs(mid[:, 0] - 100.0).mean() < 0.7  # sits on the ridge now
    # no crest anywhere -> recentering declines rather than guessing
    off_ridge = np.stack([np.full_like(xs, 30.0), xs], axis=1)
    prof2 = proc.measure_widths_fwhm(img, bg, off_ridge, polarity=1)
    assert proc.recenter_path(off_ridge, prof2) is None


def test_center_offsets_stable_on_flat_crest():
    """Snaky-centerline regression: on a wide blurry fibre the crest is nearly
    flat, so the argmax wanders — the extent-midpoint centre must not."""
    rng = np.random.default_rng(7)
    H, W = 200, 400
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    prof_shape = np.exp(-((yy - 100.0) ** 2) / (2 * 6.0**2))
    img = np.clip(prof_shape / 0.85, 0, 1)  # clipped top -> flat crest
    img = (img + rng.normal(0, 0.01, (H, W))).astype(np.float32)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 390, 150)
    center = np.stack([np.full_like(xs, 100.0), xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1, profile_halfwidth=26.0)
    good = prof.offset[np.isfinite(prof.offset)]
    assert good.size > 50
    assert np.std(good) < 0.5  # extent-midpoint: no crest-wander
    assert abs(np.median(good)) < 0.5


def test_center_offset_not_dragged_by_fusion():
    """The quarter-width clamp: a one-sided crossing fusion must not drag the
    centre toward the neighbour."""
    sigma = 3.0
    img = synth_filament(shape=(200, 300), sigma=sigma, amp=1.0, slope=0.0)
    yy, xx = np.mgrid[0:200, 0:300].astype(np.float64)
    img += (np.exp(-((yy - 108.0) ** 2) / (2 * sigma**2)) * (xx > 120)).astype(np.float32)
    bg = np.zeros_like(img)
    xs = np.linspace(150, 290, 60)  # entirely inside the fused stretch
    center = np.stack([np.full_like(xs, 100.0), xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    good = prof.offset[np.isfinite(prof.offset)]
    assert good.size > 20
    # centre stays within the quarter-width cap of the true fibre (row 100)
    # instead of being dragged ~half the gap toward the fused neighbour
    assert np.abs(np.median(good)) <= 2.0


def test_recenter_declines_on_inconsistent_crests():
    """S-wobble regression: profiles locking onto DIFFERENT neighbouring
    fibres (zigzag offsets) must abort recentering, not bend the centerline."""
    n = 40
    zigzag = np.where(np.arange(n) % 2 == 0, 9.0, -9.0)  # alternating crests
    prof = proc.WidthProfile(
        arclength=np.linspace(0, 400, n),
        width=np.full(n, 6.0),
        method="fwhm",
        peak=np.full(n, 1.0),
        offset=zigzag,
    )
    xs = np.linspace(0, 400, 120)
    path = np.stack([np.full_like(xs, 100.0), xs], axis=1)
    assert proc.recenter_path(path, prof, max_shift=8.0) is None

    # a coherent small shift is still corrected
    prof_ok = proc.WidthProfile(
        arclength=np.linspace(0, 400, n),
        width=np.full(n, 6.0),
        method="fwhm",
        peak=np.full(n, 1.0),
        offset=np.full(n, -4.0),
    )
    fixed = proc.recenter_path(path, prof_ok, max_shift=8.0)
    assert fixed is not None
    # offset -4 along the normal (-1, 0) means the crest sits at row 104
    assert np.abs(fixed[10:-10, 0] - 104.0).max() < 0.5


def test_fwhm_immune_to_one_sided_crossing_fusion():
    """A crossing widens the profile on ONE side only; the min-side estimator
    must keep reporting the true width (the plain span over-estimates)."""
    sigma = 3.0
    img = synth_filament(shape=(200, 300), sigma=sigma, amp=1.0, slope=0.0)
    # neighbouring parallel fibre fused close on one side over part of the run
    yy, xx = np.mgrid[0:200, 0:300].astype(np.float64)
    img += (np.exp(-((yy - 108.0) ** 2) / (2 * sigma**2)) * (xx > 120)).astype(np.float32)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 290, 100)
    center = np.stack([np.full_like(xs, 100.0), xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    good = prof.width[np.isfinite(prof.width)]
    expected = 2.3548 * sigma
    assert abs(np.median(good) - expected) < 0.7
    # even the tail where the neighbour fuses stays near the true width
    late = prof.width[np.isfinite(prof.width) & (prof.arclength > 150)]
    assert late.size and np.median(late) < expected * 1.25


def test_dynamic_radii_uniformity_blend():
    H, W = 200, 400
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    sig = 1.5 + 2.5 * (xx / W)
    img = np.exp(-((yy - 100.0) ** 2) / (2 * sig**2)).astype(np.float32)
    bg = np.zeros_like(img)
    xs = np.linspace(10, 390, 150)
    center = np.stack([np.full_like(xs, 100.0), xs], axis=1)
    prof = proc.measure_widths_fwhm(img, bg, center, polarity=1)
    dense = proc.densify_polyline(center, spacing=0.75)
    r0, med0 = proc.dynamic_radii(prof, dense, uniformity=0.0)
    r1, med1 = proc.dynamic_radii(prof, dense, uniformity=1.0)
    rh, _ = proc.dynamic_radii(prof, dense, uniformity=0.5)
    assert np.ptp(r1) < 1e-6  # fully uniform at 1
    assert np.allclose(r1, med1 / 2.0)
    assert np.ptp(r0) > 1.0  # fully local at 0
    assert np.ptp(r0) > np.ptp(rh) > np.ptp(r1)  # knob interpolates


def test_width_from_area():
    center = np.array([[0.0, 0.0], [0.0, 100.0]])
    assert abs(proc.width_from_area(500, center) - 5.0) < 1e-6


def test_polarity_estimation():
    img = synth_filament(amp=1.0)
    bg = proc.estimate_background(img, sigma=25)
    assert proc.estimate_polarity(img, bg) == 1
    inv = 1.0 - img
    bg2 = proc.estimate_background(inv, sigma=25)
    assert proc.estimate_polarity(inv, bg2) == -1


# ---------------------------------------------------------------- snapping ---


def test_ridge_snap_pulls_toward_ridge():
    img = synth_filament(sigma=2.0, y0=100.0, slope=0.0)
    bg = np.zeros_like(img)
    sn = proc.RidgeSnapper(img, bg, polarity=1)
    # cursor 4 px off the ridge, moving along +x
    p = sn.snap(np.array([104.0, 150.0]), np.array([0.0, 1.0]), radius=8.0, strength=1.0)
    assert abs(p[0] - 100.0) < 1.0
    assert abs(p[1] - 150.0) < 1e-6  # only perpendicular movement


def test_ridge_snap_strength_zero_is_identity():
    img = synth_filament()
    sn = proc.RidgeSnapper(img, np.zeros_like(img), polarity=1)
    p0 = np.array([104.0, 150.0])
    p = sn.snap(p0, np.array([0.0, 1.0]), radius=8.0, strength=0.0)
    np.testing.assert_allclose(p, p0)


# ----------------------------------------------------------------- bridges ---


def test_bridge_suggested_for_collinear_gap():
    a = np.stack([np.full(50, 20.0), np.arange(10.0, 60.0)], axis=1)
    b = np.stack([np.full(50, 20.0), np.arange(80.0, 130.0)], axis=1)  # 20 px gap
    out = proc.find_bridge_suggestions({1: a, 2: b}, max_gap=40.0)
    assert len(out) == 1
    s = out[0]
    assert {s.id_a, s.id_b} == {1, 2}
    assert abs(s.gap_px - 21.0) < 1.0  # endpoints at col 59 and col 80


def test_no_bridge_for_perpendicular_or_far():
    a = np.stack([np.full(50, 20.0), np.arange(10.0, 60.0)], axis=1)
    perp = np.stack([np.arange(30.0, 80.0), np.full(50, 80.0)], axis=1)
    far = np.stack([np.full(50, 20.0), np.arange(300.0, 350.0)], axis=1)
    assert proc.find_bridge_suggestions({1: a, 2: perp}, max_gap=40.0) == []
    assert proc.find_bridge_suggestions({1: a, 2: far}, max_gap=40.0) == []


# ------------------------------------------------------------------- model ---


def make_model():
    m = AnnotationModel(shape=(50, 60))
    m.create_instance(np.arange(100, 160))  # id 1: a row strip
    m.create_instance(np.arange(150, 200))  # id 2: overlaps id 1 on 150..159
    return m


def test_model_overlap_and_owners():
    m = make_model()
    assert m.owners_of(2, 35) == [1, 2]  # flat 155
    assert m.owners_of(2, 45) == [2]
    assert m.owners_of(0, 0) == []


def test_model_join_keeps_lowest():
    m = make_model()
    keep, area = m.join([1, 2])
    assert keep == 1
    assert area == 100  # union of 100..199
    assert 2 not in m.instances


def test_model_erase_and_delete_empty():
    m = make_model()
    n = m.remove_pixels(2, np.arange(150, 200))
    assert n == 50
    assert 2 not in m.instances  # emptied instances disappear


def test_model_split_components():
    m = AnnotationModel(shape=(20, 20))
    cid, _ = m.create_instance(np.array([0, 1, 2, 3, 200, 201, 202]))  # two clumps
    new_ids = m.split_components(cid)
    assert len(new_ids) == 1
    assert m.area(cid) == 4  # largest kept under original id
    assert m.area(new_ids[0]) == 3


def test_model_cut_splits_via_erase():
    m = AnnotationModel(shape=(20, 40))
    row = 10 * 40 + np.arange(5, 35)
    cid, _ = m.create_instance(row)
    m.remove_pixels(cid, 10 * 40 + np.arange(19, 22))
    new_ids = m.split_components(cid)
    assert len(new_ids) == 1
    assert set(m.ids()) == {cid, new_ids[0]}


def test_model_snapshot_restore():
    m = make_model()
    snap = m.snapshot()
    m.delete_instance(1)
    m.create_instance(np.array([7, 8, 9]))
    m.restore(snap)
    assert set(m.ids()) == {1, 2}
    assert m.area(1) == 60


def test_owners_near_orders_by_distance():
    m = AnnotationModel(shape=(30, 30))
    a, _ = m.create_instance(np.array([5 * 30 + 5]))
    b, _ = m.create_instance(np.array([5 * 30 + 8]))
    assert m.owners_near(5, 5, radius=5) == [a, b]
    assert m.owners_near(5, 8, radius=5) == [b, a]
