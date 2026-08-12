"""Image-processing core: stroke rasterisation, skeleton -> spline smoothing,
FWHM width measurement, ridge snapping and gap-bridge suggestions.

Coordinate conventions:
  - "rc" arrays are (N, 2) float/int arrays of (row, col).
  - "xy" arrays are (N, 2) of (x=col, y=row) — used only at JSON boundaries.
  - flat indices are row-major: idx = row * W + col.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import interpolate, ndimage as ndi
from skimage.morphology import skeletonize

# ---------------------------------------------------------------------------
# stroke rasterisation
# ---------------------------------------------------------------------------

_DISK_CACHE: dict[int, np.ndarray] = {}


def _disk_offsets(radius: float) -> np.ndarray:
    """(K, 2) int offsets of a filled disk, cached by quantised radius."""
    key = max(int(round(radius * 4)), 1)
    got = _DISK_CACHE.get(key)
    if got is None:
        r = key / 4.0
        n = int(np.ceil(r))
        yy, xx = np.mgrid[-n : n + 1, -n : n + 1]
        sel = yy * yy + xx * xx <= r * r + 0.25
        got = np.stack([yy[sel], xx[sel]], axis=1).astype(np.int64)
        _DISK_CACHE[key] = got
    return got


def densify_polyline(points_rc: np.ndarray, spacing: float = 1.0) -> np.ndarray:
    """Resample a polyline so consecutive points are <= `spacing` apart."""
    pts = np.asarray(points_rc, dtype=np.float64)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    pts = pts[keep]
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    total = dist[-1]
    n = max(int(np.ceil(total / spacing)) + 1, 2)
    t = np.linspace(0.0, total, n)
    r = np.interp(t, dist, pts[:, 0])
    c = np.interp(t, dist, pts[:, 1])
    return np.stack([r, c], axis=1)


def stroke_to_flat(
    points_rc: np.ndarray,
    radius: float | np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """Rasterise a polyline stroke with round brush -> sorted flat indices.

    `radius` may be a scalar or a per-point array (variable-width ribbon).
    """
    H, W = shape
    pts = np.asarray(points_rc, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[None, :]
    if len(pts) == 0:
        return np.empty(0, dtype=np.int64)

    scalar = np.isscalar(radius) or np.ndim(radius) == 0
    if scalar:
        step = max(float(radius) * 0.5, 0.5)
        dense = densify_polyline(pts, spacing=step)
        radii = np.full(len(dense), float(radius))
    else:
        radius = np.asarray(radius, dtype=np.float64)
        step = max(float(np.min(radius)) * 0.5, 0.5)
        dense = densify_polyline(pts, spacing=step)
        # re-interpolate radii onto the densified samples by arclength
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        dist = np.concatenate([[0.0], np.cumsum(seg)])
        seg_d = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        dist_d = np.concatenate([[0.0], np.cumsum(seg_d)])
        if dist[-1] > 0:
            radii = np.interp(dist_d, dist * (dist_d[-1] / dist[-1] if dist[-1] else 1.0), radius)
        else:
            radii = np.full(len(dense), float(radius[0]))

    chunks = []
    centers = np.round(dense).astype(np.int64)
    qr = np.maximum(np.round(radii * 4).astype(np.int64), 1)
    for key in np.unique(qr):
        offs = _disk_offsets(key / 4.0)
        ctr = centers[qr == key]
        pix = (ctr[:, None, :] + offs[None, :, :]).reshape(-1, 2)
        chunks.append(pix)
    pix = np.concatenate(chunks, axis=0)
    ok = (pix[:, 0] >= 0) & (pix[:, 0] < H) & (pix[:, 1] >= 0) & (pix[:, 1] < W)
    pix = pix[ok]
    if len(pix) == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(pix[:, 0] * W + pix[:, 1])


# ---------------------------------------------------------------------------
# skeleton main path
# ---------------------------------------------------------------------------


def skeleton_main_path(mask: np.ndarray) -> np.ndarray | None:
    """Ordered (N, 2) rc path along the dominant branch of the skeleton of
    `mask` (the shortest path between the two farthest-apart skeleton pixels).
    Returns None for empty masks; may return a single point for tiny blobs.
    """
    if not mask.any():
        return None
    skel = skeletonize(mask)
    coords = np.argwhere(skel)
    if len(coords) == 0:  # skeletonize can vanish 1-2 px blobs
        coords = np.argwhere(mask)
        cm = coords.mean(axis=0)
        return cm[None, :]
    pixset = set(map(tuple, coords.tolist()))

    def bfs(start):
        prev = {start: None}
        dq = deque([start])
        last = start
        while dq:
            p = dq.popleft()
            last = p
            r, c = p
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    q = (r + dr, c + dc)
                    if q in pixset and q not in prev:
                        prev[q] = p
                        dq.append(q)
        return last, prev

    a, _ = bfs(next(iter(pixset)))
    b, prev = bfs(a)
    path = []
    p = b
    while p is not None:
        path.append(p)
        p = prev[p]
    return np.asarray(path, dtype=np.float64)


# ---------------------------------------------------------------------------
# spline smoothing
# ---------------------------------------------------------------------------


def smooth_path(
    path_rc: np.ndarray,
    strength: float = 4.0,
    spacing: float = 0.75,
) -> np.ndarray:
    """Fit a smoothing spline through an ordered rc path and resample it
    densely. `strength` scales the spline smoothing condition (0 = interpolate,
    larger = smoother/straighter)."""
    pts = densify_polyline(np.asarray(path_rc, dtype=np.float64), spacing=1.0)
    n = len(pts)
    if n < 4:
        return densify_polyline(pts, spacing=spacing) if n >= 2 else pts
    k = 3 if n > 3 else n - 1
    s = float(strength) * n
    try:
        tck, _ = interpolate.splprep([pts[:, 0], pts[:, 1]], s=s, k=k)
        # arclength-ish resample
        u = np.linspace(0.0, 1.0, max(int(n * 1.0 / spacing) + 1, 8))
        r, c = interpolate.splev(u, tck)
        out = np.stack([r, c], axis=1)
        return densify_polyline(out, spacing=spacing)
    except Exception:
        return densify_polyline(pts, spacing=spacing)


def path_length(path_rc: np.ndarray) -> float:
    pts = np.asarray(path_rc, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


# ---------------------------------------------------------------------------
# width measurement (FWHM)
# ---------------------------------------------------------------------------


@dataclass
class WidthProfile:
    arclength: np.ndarray  # (M,) sample position along centerline, px
    width: np.ndarray  # (M,) FWHM width in px, NaN where measurement failed
    method: str  # "fwhm" or "area"
    peak: np.ndarray | None = None  # (M,) profile peak height above baseline
    offset: np.ndarray | None = None  # (M,) signed peak offset from centerline

    def median(self) -> float:
        good = self.width[np.isfinite(self.width)]
        return float(np.median(good)) if good.size else float("nan")

    def summary(self) -> str:
        good = self.width[np.isfinite(self.width)]
        if good.size == 0:
            return "width: n/a"
        return (
            f"width ({self.method}): median {np.median(good):.2f}px  "
            f"[min {good.min():.2f}, max {good.max():.2f}, n={good.size}/{self.width.size}]"
        )


def estimate_background(image: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """Smooth baseline of the image (stand-in for a rolling-ball background)."""
    return ndi.gaussian_filter(image.astype(np.float32), sigma=sigma)


def estimate_noise(image: np.ndarray) -> float:
    """Pixel-noise sigma from the high-pass residual (MAD-based).

    Unlike MAD of (image - smooth background), this is NOT inflated by dense
    filament structure — essential on heavily covered mats."""
    img = image.astype(np.float32)
    hp = img - ndi.gaussian_filter(img, 1.0)
    mad = float(np.median(np.abs(hp - np.median(hp))))
    return max(1.4826 * mad, 1e-6)


def estimate_polarity(image: np.ndarray, background: np.ndarray) -> int:
    """+1 if filaments are brighter than background, -1 if darker.

    Uses the sign of the skew of (image - background): thin bright structures
    on flat background give a positive tail."""
    resid = (image.astype(np.float32) - background).ravel()
    resid = resid - resid.mean()
    sd = resid.std()
    if sd < 1e-9:
        return 1
    skew = float(np.mean((resid / sd) ** 3))
    return 1 if skew >= 0 else -1


def measure_widths_fwhm(
    image: np.ndarray,
    background: np.ndarray,
    centerline_rc: np.ndarray,
    polarity: int = 1,
    sample_step: float = 5.0,
    profile_halfwidth: float = 12.0,
    profile_step: float = 0.25,
    noise: float | None = None,
) -> WidthProfile:
    """FWHM widths from perpendicular intensity profiles along a centerline.

    For each sample point, intensity is read along the local normal, the
    smooth background is subtracted, and the width is the distance between the
    half-maximum crossings around the central peak. Half-max levels are
    referenced to the LOCAL profile minima on each side of the peak — not to
    the global background, which is systematically elevated on dense mats and
    would bias widths narrow. NaN where no reliable peak exists (e.g.
    crossing a darker region). `profile_halfwidth` must comfortably exceed
    the filament half-width (pass ~1.8x the expected width)."""
    pts = densify_polyline(np.asarray(centerline_rc, dtype=np.float64), spacing=1.0)
    if len(pts) < 3:
        return WidthProfile(np.zeros(0), np.zeros(0), "fwhm", np.zeros(0), np.zeros(0))

    step = max(int(round(sample_step)), 1)
    idx = np.arange(1, len(pts) - 1, step)
    offsets = np.arange(-profile_halfwidth, profile_halfwidth + profile_step / 2, profile_step)
    n_off = len(offsets)
    center_i = n_off // 2

    img = image.astype(np.float32)
    bg = background.astype(np.float32)

    arclens = np.zeros(len(idx))
    widths = np.full(len(idx), np.nan)
    peaks = np.full(len(idx), np.nan)
    offs_found = np.full(len(idx), np.nan)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    # peak-significance threshold: pixel-noise scale (high-pass MAD, immune to
    # dense structure) plus a small fraction of the robust peak height
    if noise is None:
        noise = estimate_noise(image)
    resid = img - bg
    robust_peak = float(np.percentile(np.abs(resid), 99.5))
    threshold = max(4.0 * noise, 0.05 * robust_peak, 1e-6)

    for j, i in enumerate(idx):
        p = pts[i]
        tang = pts[min(i + 2, len(pts) - 1)] - pts[max(i - 2, 0)]
        norm = np.linalg.norm(tang)
        if norm < 1e-9:
            continue
        tang /= norm
        normal = np.array([-tang[1], tang[0]])
        rows = p[0] + offsets * normal[0]
        cols = p[1] + offsets * normal[1]
        prof = ndi.map_coordinates(img, [rows, cols], order=1, mode="nearest")
        base = ndi.map_coordinates(bg, [rows, cols], order=1, mode="nearest")
        rel = (prof - base) * polarity
        arclens[j] = cum[i]

        # peak: highest rel near the centerline point (window scales with the
        # expected width so wide blurry filaments still find their crest, and
        # is wide enough that a slightly misplaced stroke still reports the
        # true crest offset for auto-centering)
        win = int(round(max(4.5, 0.25 * profile_halfwidth) / profile_step))
        lo = max(center_i - win, 0)
        hi = min(center_i + win + 1, n_off)
        pk = int(lo + np.argmax(rel[lo:hi]))
        peak = rel[pk]

        # significance from PROMINENCE above the local side minima, so an
        # elevated global baseline (dense mats) cannot suppress detection
        lmin = float(rel[: pk + 1].min())
        rmin = float(rel[pk:].min())
        prom = peak - 0.5 * (lmin + rmin)
        peaks[j] = prom  # recorded even when insignificant (scoring uses this)
        if prom < threshold:  # no significant ridge here
            continue
        offs_found[j] = offsets[pk]  # fallback: peak position (may wander on flat crests)

        # half-max levels referenced per-side to the local minimum
        half_l = lmin + (peak - lmin) / 2.0
        half_r = rmin + (peak - rmin) / 2.0
        left = None
        for k in range(pk, 0, -1):
            if rel[k - 1] < half_l <= rel[k]:
                frac = (rel[k] - half_l) / max(rel[k] - rel[k - 1], 1e-9)
                left = offsets[k] - frac * profile_step
                break
        right = None
        for k in range(pk, n_off - 1):
            if rel[k + 1] < half_r <= rel[k]:
                frac = (rel[k] - half_r) / max(rel[k] - rel[k + 1], 1e-9)
                right = offsets[k] + frac * profile_step
                break
        if left is not None and right is not None and right > left:
            # width = 2x the NEARER half-width from the peak: identical to
            # (right - left) on a symmetric profile, but immune to the
            # one-sided widening where a crossing filament fuses into the
            # profile — those spikes only ever ADD width, so the plain span
            # systematically over-estimates on dense mats.
            off_pk = float(offsets[pk])
            w = 2.0 * min(off_pk - left, right - off_pk)
            widths[j] = w
            # centre = midpoint of the half-max crossings (the structure's
            # EXTENT — sub-pixel, stable on flat blurry crests where the
            # brightest-pixel argmax wanders and makes centerlines snaky),
            # but allowed to move the peak by at most a quarter-width so a
            # one-sided crossing fusion cannot drag it sideways
            mid = 0.5 * (left + right)
            offs_found[j] = off_pk + float(np.clip(mid - off_pk, -w / 4.0, w / 4.0))

    return WidthProfile(arclens, widths, "fwhm", peaks, offs_found)


def recenter_path(
    path_rc: np.ndarray,
    prof: WidthProfile,
    max_shift: float = 8.0,
) -> np.ndarray | None:
    """Shift a centerline onto the measured ridge crest.

    Corrects a stroke that was painted slightly off the filament: the signed
    peak offsets from `prof` are despiked, clamped to `max_shift`, interpolated
    across unmeasured stretches and smoothed, then each path point moves along
    its local normal.

    Returns None (caller keeps the original placement) when too few profiles
    found a crest (painting through empty space), or when the found offsets
    are INCONSISTENT along the stroke — that means the profiles are locking
    onto different neighbouring filaments (dense mat, or a stroke much wider
    than the underlying structures), and "correcting" would wiggle the
    centerline back and forth instead of centering it."""
    if prof.offset is None or prof.offset.size == 0:
        return None
    valid = np.isfinite(prof.offset)
    if valid.sum() < max(3, 0.25 * prof.offset.size):
        return None
    off = prof.offset.copy()
    idx = np.flatnonzero(valid)
    off[idx] = ndi.median_filter(off[idx], size=5, mode="nearest")
    # consistency guard: a genuine placement error is a coherent shift, not a
    # zigzag between neighbouring crests
    spread = 1.4826 * float(np.median(np.abs(off[idx] - np.median(off[idx]))))
    if spread > max(2.5, 0.8 * max_shift):
        return None
    off[idx] = np.clip(off[idx], -max_shift, max_shift)

    pts = np.asarray(path_rc, dtype=np.float64)
    if len(pts) < 3:
        return None
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    o = np.interp(s, prof.arclength[idx], off[idx])
    sigma = max(14.0 / max(float(np.median(seg)), 1e-3), 1.0)  # ~14 px window
    o = ndi.gaussian_filter1d(o, sigma=sigma, mode="nearest")

    # local normals, same convention as the profile measurement
    tang = np.gradient(pts, axis=0)
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(norms, 1e-9)
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    return pts + normal * o[:, None]


def dynamic_radii(
    prof: WidthProfile,
    dense_path: np.ndarray,
    min_width: float = 1.0,
    uniformity: float = 0.0,
) -> tuple[np.ndarray, float] | None:
    """Locally varying ribbon radii from a FWHM width profile.

    Robust pipeline: despike the valid samples (median filter kills spikes
    where a profile grazed a neighbouring filament), clamp against the robust
    median, interpolate across invalid stretches (crossings, noisy patches) by
    arclength, then smooth along the length so the ribbon tapers gently.

    `uniformity` in [0, 1] blends the local profile toward the instance
    median: 0 = fully local variation, 1 = uniform width.

    Returns (per-point radii for `dense_path`, median width), or None when too
    few samples are valid to trust a profile."""
    if prof.width.size == 0:
        return None
    good = np.isfinite(prof.width)
    if good.sum() < max(3, 0.25 * prof.width.size):
        return None
    w = prof.width.copy()
    idx = np.flatnonzero(good)
    w[idx] = ndi.median_filter(w[idx], size=5, mode="nearest")
    med = float(np.median(w[idx]))
    lo = max(min_width, 0.4 * med)
    hi = max(2.5 * med, lo + 1.0)
    w[idx] = np.clip(w[idx], lo, hi)

    seg = np.linalg.norm(np.diff(dense_path, axis=0), axis=1)
    s_dense = np.concatenate([[0.0], np.cumsum(seg)])
    wi = np.interp(s_dense, prof.arclength[idx], w[idx])  # edges extend flat
    # smoothing window scales with the width: wide ribbons vary more gently
    window_px = max(8.0, 0.8 * med)
    sigma = max(window_px / max(np.median(seg), 1e-3), 1.0)
    wi = ndi.gaussian_filter1d(wi, sigma=sigma, mode="nearest")
    u = float(np.clip(uniformity, 0.0, 1.0))
    if u > 0.0:
        wi = (1.0 - u) * wi + u * med
    return wi / 2.0, med


def width_from_area(area_px: int, centerline_rc: np.ndarray) -> float:
    """Cheap width estimate: painted area / centerline length."""
    L = path_length(centerline_rc)
    if L < 1.0:
        return float(np.sqrt(max(area_px, 1) / np.pi) * 2.0)
    return float(area_px) / L


# ---------------------------------------------------------------------------
# Otsu auto-segment under a stroke ("Auto" post-process)
# ---------------------------------------------------------------------------


def otsu_level(values_u8: np.ndarray) -> int:
    """Otsu threshold of uint8 samples: maximize between-class variance."""
    hist = np.bincount(values_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 127
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu = np.cumsum(hist * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = mu / w0
        mu1 = (mu_t - mu) / w1
        var_between = w0 * w1 * (mu0 - mu1) ** 2
    var_between[~np.isfinite(var_between)] = -1.0
    return int(np.argmax(var_between))


def _otsu_level_float(values: np.ndarray) -> float:
    """Otsu threshold for float samples (256 bins over the sample range)."""
    values = np.asarray(values, dtype=np.float64)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return lo
    scaled = np.clip((values - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return lo + otsu_level(scaled) / 255.0 * (hi - lo)


def otsu_segment_stroke(
    gray_u8: np.ndarray,
    stroke_flat: np.ndarray,
    polarity: int = 1,
    smooth: bool = True,
    kernel_size: int = 3,
    force_connectivity: bool = True,
    background: np.ndarray | None = None,
    min_fraction: float = 0.06,
) -> np.ndarray:
    """Snap a rough scribble onto the actual structure underneath it.

    The Otsu threshold is computed ONLY from pixels under the stroke, applied
    within the stroke's bbox, then intersected with the stroke — so the result
    never leaks outside what was scribbled. Optional closing ("smooth") and
    keep-largest-component ("force connectivity") follow.

    Robustness for dim bundles:
      - when `background` (smooth baseline) is given, the threshold works on
        the background-subtracted residual, so uneven illumination cannot
        starve a dim-but-locally-elevated bundle;
      - if fewer than `min_fraction` of the scribbled pixels pass (e.g. a
        bright speck stole the Otsu level), the threshold relaxes to the
        scribble's median — keep the brighter half of what was scribbled.

    `polarity`: +1 = keep pixels brighter than the level, -1 = darker.
    Returns sorted flat indices (may be empty if nothing passes)."""
    H, W = gray_u8.shape
    stroke_flat = np.asarray(stroke_flat, dtype=np.int64)
    if stroke_flat.size == 0:
        return stroke_flat
    rows = stroke_flat // W
    cols = stroke_flat % W
    pad = max(int(kernel_size) + 1, 2)
    r0 = max(int(rows.min()) - pad, 0)
    r1 = min(int(rows.max()) + 1 + pad, H)
    c0 = max(int(cols.min()) - pad, 0)
    c1 = min(int(cols.max()) + 1 + pad, W)

    crop = gray_u8[r0:r1, c0:c1].astype(np.float32)
    if background is not None:
        crop = crop - background[r0:r1, c0:c1].astype(np.float32)
    if polarity < 0:
        crop = -crop
    mask = np.zeros(crop.shape, dtype=bool)
    mask[rows - r0, cols - c0] = True

    vals = crop[mask]
    level = _otsu_level_float(vals)
    seg = (crop > level) & mask
    if seg.sum() < min_fraction * mask.sum():
        # bright outlier stole the level (dim bundle): median split instead
        seg = (crop > float(np.median(vals))) & mask

    if smooth and seg.any():  # closing: bridge small gaps, round the boundary
        from skimage.morphology import disk

        st = disk(max(int(kernel_size), 1))
        seg = ndi.binary_erosion(ndi.binary_dilation(seg, structure=st), structure=st)
    if force_connectivity and seg.any():
        lab, n = ndi.label(seg, structure=_STRUCT8_OTSU)
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            seg = lab == int(np.argmax(sizes))

    rr, cc = np.nonzero(seg)
    if rr.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.sort((rr + r0).astype(np.int64) * W + (cc + c0))


_STRUCT8_OTSU = np.ones((3, 3), dtype=bool)


# ---------------------------------------------------------------------------
# blob cleanup (area instances: smooth boundary + fill holes, no skeleton)
# ---------------------------------------------------------------------------


def cleanup_blob(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """Morphological cleanup for a blob instance: close small gaps, fill
    holes, then open to smooth ragged edges. Returns the input unchanged if
    cleanup would erase everything."""
    from skimage.morphology import disk

    radius = max(int(radius), 1)
    st = disk(radius)
    m = ndi.binary_closing(mask, structure=st)
    m = ndi.binary_fill_holes(m)
    m = ndi.binary_opening(m, structure=st)
    return m if m.any() else mask


# ---------------------------------------------------------------------------
# SEM banner detection (for cropping the info strip off the bottom)
# ---------------------------------------------------------------------------


def detect_bottom_banner(
    img_u8: np.ndarray,
    max_frac: float = 0.35,
    uniform_thresh: float = 0.5,
    min_rows: int = 8,
) -> int | None:
    """Detect a metadata/scale-bar banner at the bottom of an SEM image.

    Banner rows are dominated by one flat background value (with text/marks on
    top), unlike noisy image rows. Returns the first banner row index (crop
    with image[:r]) or None if the bottom of the image looks like image data.
    """
    H, W = img_u8.shape
    start = int(H * (1.0 - max_frac))
    run = 0
    for r in range(H - 1, start - 1, -1):
        hist = np.bincount(img_u8[r], minlength=256)
        mode = int(hist.argmax())
        frac = hist[max(mode - 2, 0) : mode + 3].sum() / W
        if frac > uniform_thresh:
            run += 1
        else:
            break
    if run >= min_rows:
        return H - run
    return None


# ---------------------------------------------------------------------------
# ridge snapping
# ---------------------------------------------------------------------------


class RidgeSnapper:
    """Snaps stroke points toward a local intensity ridge and TRACKS it.

    Design for dense/blurry mats:
      - the image is smoothed at a scale tied to the brush size (`width_hint`),
        so wide out-of-focus filaments present one clean crest instead of
        speckle maxima;
      - the first point of a stroke prefers ridges NEAR the cursor (gaussian
        distance prior), so painting next to a brighter neighbour does not
        teleport the stroke onto it;
      - subsequent points may only drift a little per event, so the stroke
        follows one ridge instead of hopping between competitors;
      - the found offset is refined to subpixel by a parabolic fit.

    Call `begin_stroke()` when a stroke starts to reset the tracking state."""

    def __init__(self, image: np.ndarray, background: np.ndarray, polarity: int = 1):
        self.image = image.astype(np.float32)
        self.background = background.astype(np.float32)
        self.polarity = polarity
        self.shape = image.shape
        self._smooth_cache: dict[float, np.ndarray] = {}
        self._prev_ridge: np.ndarray | None = None  # absolute rc of last ridge lock

    def begin_stroke(self) -> None:
        self._prev_ridge = None

    def _smooth(self, sigma: float) -> np.ndarray:
        key = max(round(sigma * 2.0) / 2.0, 1.0)
        got = self._smooth_cache.get(key)
        if got is None:
            got = ndi.gaussian_filter(self.image, sigma=key)
            self._smooth_cache[key] = got
        return got

    def snap(
        self,
        point_rc: np.ndarray,
        direction_rc: np.ndarray,
        radius: float = 6.0,
        strength: float = 0.85,
        width_hint: float = 4.0,
    ) -> np.ndarray:
        """Move `point_rc` perpendicular to `direction_rc` toward the tracked
        ridge. `strength` in [0,1] blends between raw cursor (0) and ridge (1);
        `width_hint` ~ expected filament width (e.g. brush diameter)."""
        p = np.asarray(point_rc, dtype=np.float64)
        d = np.asarray(direction_rc, dtype=np.float64)
        n = np.linalg.norm(d)
        if n < 1e-9:
            return p
        d /= n
        normal = np.array([-d[1], d[0]])

        smooth = self._smooth(np.clip(width_hint * 0.5, 1.5, 8.0))
        step = 0.5
        offs = np.arange(-radius, radius + step / 2, step)
        rows = p[0] + offs * normal[0]
        cols = p[1] + offs * normal[1]
        prof = ndi.map_coordinates(smooth, [rows, cols], order=1, mode="nearest")
        base = ndi.map_coordinates(self.background, [rows, cols], order=1, mode="nearest")
        rel = (prof - base) * self.polarity
        rel = rel - rel.min()  # non-negative so priors behave

        # previous ridge lock, projected onto the current normal — ABSOLUTE
        # position, so cursor wobble does not random-walk the tracker
        prev_off = None
        if self._prev_ridge is not None:
            prev_off = float(np.dot(self._prev_ridge - p, normal))
            if abs(prev_off) > radius + 3.0:  # lost the ridge; re-acquire
                prev_off = None

        if prev_off is None:
            # first point: prefer ridges near the cursor
            prior = np.exp(-(offs**2) / (2 * (radius / 2.0) ** 2))
            score = rel * prior
            cand = np.ones_like(offs, dtype=bool)
        else:
            # tracking: only a small lateral drift per event
            drift = max(2.0, 0.15 * radius)
            cand = np.abs(offs - prev_off) <= drift
            if not cand.any():
                cand = np.ones_like(offs, dtype=bool)
            score = rel

        idx = np.flatnonzero(cand)
        best = int(idx[np.argmax(score[idx])])

        # parabolic subpixel refinement on the raw profile
        off = offs[best]
        if 0 < best < len(offs) - 1:
            y0, y1, y2 = rel[best - 1], rel[best], rel[best + 1]
            denom = y0 - 2 * y1 + y2
            if abs(denom) > 1e-9:
                off += step * (y0 - y2) / (2.0 * denom)

        off = float(np.clip(off, -radius, radius))
        self._prev_ridge = p + normal * off  # the ridge itself, not the blend
        q = p + normal * off * float(np.clip(strength, 0.0, 1.0))
        q[0] = np.clip(q[0], 0, self.shape[0] - 1)
        q[1] = np.clip(q[1], 0, self.shape[1] - 1)
        return q


# ---------------------------------------------------------------------------
# gap-bridge suggestions
# ---------------------------------------------------------------------------


@dataclass
class BridgeSuggestion:
    id_a: int
    id_b: int
    end_a_rc: tuple[float, float]
    end_b_rc: tuple[float, float]
    gap_px: float
    score: float  # smaller is better

    def label(self) -> str:
        return f"#{self.id_a} ↔ #{self.id_b}  (gap {self.gap_px:.1f}px)"


def _endpoints_and_tangents(path_rc: np.ndarray, k: int = 8):
    """[(endpoint, outward_tangent), ...] for both ends of an ordered path."""
    pts = np.asarray(path_rc, dtype=np.float64)
    if len(pts) < 2:
        return []
    ka = min(k, len(pts) - 1)
    t0 = pts[0] - pts[ka]
    t1 = pts[-1] - pts[-1 - ka]
    out = []
    for end, tang in ((pts[0], t0), (pts[-1], t1)):
        n = np.linalg.norm(tang)
        if n > 1e-9:
            out.append((end, tang / n))
    return out


def find_bridge_suggestions(
    paths: dict[int, np.ndarray],
    max_gap: float = 40.0,
    max_angle_deg: float = 50.0,
    max_suggestions: int = 20,
) -> list[BridgeSuggestion]:
    """Pairs of instance endpoints that are close and roughly collinear.

    `paths` maps instance id -> ordered centerline (rc). Both endpoint
    tangents must point toward each other within `max_angle_deg`."""
    ends: list[tuple[int, np.ndarray, np.ndarray]] = []
    for cid, path in paths.items():
        if path is None:
            continue
        for p, t in _endpoints_and_tangents(path):
            ends.append((cid, p, t))

    cos_min = np.cos(np.deg2rad(max_angle_deg))
    best: dict[tuple[int, int], BridgeSuggestion] = {}
    for i in range(len(ends)):
        cid_a, pa, ta = ends[i]
        for j in range(i + 1, len(ends)):
            cid_b, pb, tb = ends[j]
            if cid_a == cid_b:
                continue
            v = pb - pa
            gap = float(np.linalg.norm(v))
            if gap > max_gap or gap < 1e-6:
                continue
            u = v / gap
            # outward tangent of A should point along u, of B along -u
            ca = float(np.dot(ta, u))
            cb = float(np.dot(tb, -u))
            if ca < cos_min or cb < cos_min:
                continue
            score = gap * (2.2 - ca - cb)
            key = (min(cid_a, cid_b), max(cid_a, cid_b))
            cand = BridgeSuggestion(
                cid_a, cid_b, (pa[0], pa[1]), (pb[0], pb[1]), gap, score
            )
            if key not in best or best[key].score > score:
                best[key] = cand
    out = sorted(best.values(), key=lambda s: s.score)
    return out[:max_suggestions]
