"""Annotation statistics: aggregate metrics, histograms and the areal-density
heatmap. Pure-Qt rendering (no plotting dependency) so it works on both
bindings and offscreen."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

from .model import AnnotationModel
from .panels import _SliderRow
from .qt_compat import PAD, Qt, QtCore, QtGui, QtWidgets

# ---------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------


def axial_angle_deg(path_rc: np.ndarray) -> float | None:
    """Length-weighted mean orientation of a centerline in degrees [0, 180).

    0 deg = horizontal (image x axis). Uses the double-angle trick so that
    opposite directions (axial data) average correctly."""
    d = np.diff(np.asarray(path_rc, dtype=np.float64), axis=0)
    L = np.linalg.norm(d, axis=1)
    ok = L > 1e-9
    if not ok.any():
        return None
    # screen convention: angle measured from +x (col) axis, y (row) downward
    theta = np.arctan2(-d[ok, 0], d[ok, 1])
    s = float(np.sum(L[ok] * np.sin(2 * theta)))
    c = float(np.sum(L[ok] * np.cos(2 * theta)))
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return None
    ang = 0.5 * np.arctan2(s, c)
    return float(np.rad2deg(ang) % 180.0)


def mean_axial_deg(angles_deg: np.ndarray, weights: np.ndarray | None = None) -> float | None:
    a = np.deg2rad(np.asarray(angles_deg, dtype=np.float64) * 2.0)
    if a.size == 0:
        return None
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=np.float64)
    s, c = float(np.sum(w * np.sin(a))), float(np.sum(w * np.cos(a)))
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return None
    return float(np.rad2deg(0.5 * np.arctan2(s, c)) % 180.0)


@dataclass
class StatsResult:
    n_filaments: int = 0
    n_blobs: int = 0
    fil_lengths: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fil_widths: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fil_angles: np.ndarray = field(default_factory=lambda: np.zeros(0))
    blob_diameters: np.ndarray = field(default_factory=lambda: np.zeros(0))
    blob_total_area: int = 0
    coverage_fil: float = 0.0
    coverage_blob: float = 0.0
    coverage_all: float = 0.0
    overlap_px: int = 0
    n_crossings: int = 0
    total_fil_length: float = 0.0
    mean_angle: float | None = None

    def summary_text(self) -> str:
        lines = []
        lines.append(
            f"filaments: {self.n_filaments}    total length {self.total_fil_length:.0f} px"
        )
        if self.fil_lengths.size:
            lines.append(
                f"    length {np.mean(self.fil_lengths):.0f} ± {np.std(self.fil_lengths):.0f} px"
                f"   (median {np.median(self.fil_lengths):.0f})"
            )
        if self.fil_widths.size:
            lines.append(
                f"    width {np.mean(self.fil_widths):.2f} ± {np.std(self.fil_widths):.2f} px"
                f"   (median {np.median(self.fil_widths):.2f})"
            )
        if self.mean_angle is not None:
            lines.append(f"    mean orientation {self.mean_angle:.0f}° (axial, 0° = horizontal)")
        lines.append(f"blobs: {self.n_blobs}    total area {self.blob_total_area} px²")
        if self.blob_diameters.size:
            lines.append(
                f"    eq. diameter {np.mean(self.blob_diameters):.1f} ± "
                f"{np.std(self.blob_diameters):.1f} px"
            )
        lines.append(
            f"coverage: filaments {100 * self.coverage_fil:.2f}%   "
            f"blobs {100 * self.coverage_blob:.2f}%   all {100 * self.coverage_all:.2f}%"
        )
        lines.append(
            f"filament crossings: {self.n_crossings} region(s), {self.overlap_px} shared px"
        )
        return "\n".join(lines)


def compute_stats(model: AnnotationModel, per_filament) -> StatsResult:
    """`per_filament(cid) -> (length_px, width_px, angle_deg | None) | None`
    supplies the per-instance measurements (the caller caches them)."""
    H, W = model.shape
    n = H * W
    res = StatsResult()

    fil_ids = [cid for cid in model.ids() if not model.is_blob(cid)]
    blob_ids = [cid for cid in model.ids() if model.is_blob(cid)]
    res.n_filaments = len(fil_ids)
    res.n_blobs = len(blob_ids)

    lengths, widths, angles = [], [], []
    for cid in fil_ids:
        got = per_filament(cid)
        if got is None:
            continue
        length, width, angle = got
        if length and np.isfinite(length):
            lengths.append(length)
        if width and np.isfinite(width):
            widths.append(width)
        if angle is not None and np.isfinite(angle):
            angles.append(angle)
    res.fil_lengths = np.asarray(lengths)
    res.fil_widths = np.asarray(widths)
    res.fil_angles = np.asarray(angles)
    res.total_fil_length = float(res.fil_lengths.sum())
    if res.fil_angles.size:
        w = res.fil_lengths if res.fil_lengths.size == res.fil_angles.size else None
        res.mean_angle = mean_axial_deg(res.fil_angles, w)

    diams = []
    blob_mask = np.zeros(n, dtype=bool)
    for cid in blob_ids:
        area = model.area(cid)
        diams.append(2.0 * np.sqrt(area / np.pi))
        blob_mask[model.instances[cid]] = True
    res.blob_diameters = np.asarray(diams)
    res.blob_total_area = int(blob_mask.sum())

    count_fil = np.zeros(n, dtype=np.int32)
    for cid in fil_ids:
        count_fil[model.instances[cid]] += 1
    fil_mask = count_fil > 0
    res.coverage_fil = float(fil_mask.sum()) / n
    res.coverage_blob = float(blob_mask.sum()) / n
    res.coverage_all = float((fil_mask | blob_mask).sum()) / n

    overlap = (count_fil >= 2).reshape(H, W)
    res.overlap_px = int(overlap.sum())
    if res.overlap_px:
        _lab, ncomp = ndi.label(overlap, structure=np.ones((3, 3), dtype=bool))
        res.n_crossings = int(ncomp)
    return res


# ---------------------------------------------------------------------------
# areal-density heatmap
# ---------------------------------------------------------------------------

_VIRIDIS_ANCHORS = [
    (0.00, (68, 1, 84)),
    (0.25, (59, 82, 139)),
    (0.50, (33, 145, 140)),
    (0.75, (94, 201, 98)),
    (1.00, (253, 231, 37)),
]


def _colormap(t: np.ndarray) -> np.ndarray:
    """t in [0,1] (any shape) -> uint8 RGB via viridis-like anchors."""
    t = np.clip(np.asarray(t, dtype=np.float32), 0.0, 1.0)
    xs = np.array([a for a, _c in _VIRIDIS_ANCHORS], dtype=np.float32)
    cols = np.array([c for _a, c in _VIRIDIS_ANCHORS], dtype=np.float32)
    out = np.stack(
        [np.interp(t, xs, cols[:, k]) for k in range(3)], axis=-1
    )
    return (out + 0.5).astype(np.uint8)


def build_density_rgba(model: AnnotationModel, sigma: float = 32.0) -> tuple[np.ndarray, float]:
    """Areal-density heatmap of all annotated pixels (filaments + blobs) vs
    background. Alpha ramps with density so empty regions stay transparent.

    Returns (rgba (H, W, 4) uint8, peak). The density at a pixel is the
    gaussian-weighted local fraction of annotated pixels, so `peak` in [0, 1]
    is the maximum local coverage — the value at the top of the colour scale."""
    H, W = model.shape
    mask = np.zeros(H * W, dtype=bool)
    for flat in model.instances.values():
        mask[flat] = True
    den = ndi.gaussian_filter(mask.reshape(H, W).astype(np.float32), sigma=float(sigma))
    peak = float(den.max())
    t = den / peak if peak > 0 else den
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[..., :3] = _colormap(t)
    rgba[..., 3] = (np.clip(t, 0, 1) * 235).astype(np.uint8)
    return rgba, peak


# ---------------------------------------------------------------------------
# widgets
# ---------------------------------------------------------------------------


class ColorbarWidget(QtWidgets.QWidget):
    """Horizontal colorbar for the density heatmap: 0 -> peak local coverage."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.peak: float | None = None
        self.setFixedHeight(40)

    def set_peak(self, peak: float | None) -> None:
        self.peak = peak if (peak is not None and peak > 0) else None
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        fg = self.palette().color(QtGui.QPalette.ColorRole.WindowText)
        fm = p.fontMetrics()
        left, right = 6, self.width() - 6
        bar_top, bar_h = 4, 14

        if self.peak is None:
            p.setPen(fg)
            p.drawText(left, bar_top + bar_h, "heatmap off")
            p.end()
            return

        grad = QtGui.QLinearGradient(left, 0, right, 0)
        for pos, (r, g, b) in _VIRIDIS_ANCHORS:
            grad.setColorAt(pos, QtGui.QColor(r, g, b))
        p.setPen(QtGui.QPen(fg, 1))
        p.setBrush(QtGui.QBrush(grad))
        p.drawRect(left, bar_top, right - left, bar_h)

        y = bar_top + bar_h + fm.ascent() + 3
        p.setPen(fg)
        p.drawText(left, y, "0%")
        hi = f"{self.peak * 100:.1f}%  local coverage"
        hi_x = right - fm.horizontalAdvance(hi)
        p.drawText(hi_x, y, hi)
        mid = f"{self.peak * 50:.1f}%"
        mid_x = (left + right - fm.horizontalAdvance(mid)) // 2
        if mid_x > left + fm.horizontalAdvance("0%") + 12 and mid_x + fm.horizontalAdvance(mid) < hi_x - 12:
            p.drawText(mid_x, y, mid)
        p.end()


class HistogramWidget(QtWidgets.QWidget):
    """Small self-drawn histogram with mean line and range labels."""

    def __init__(self, title: str, unit: str = "px", fixed_range=None, parent=None):
        super().__init__(parent)
        self.title = title
        self.unit = unit
        self.fixed_range = fixed_range  # (lo, hi) or None = data range
        self.values = np.zeros(0)
        self.mean_override: float | None = None  # e.g. axial mean for angles
        self.setMinimumHeight(130)

    def set_values(self, values: np.ndarray, mean_override: float | None = None) -> None:
        self.values = np.asarray(values, dtype=np.float64)
        self.values = self.values[np.isfinite(self.values)]
        self.mean_override = mean_override
        self.setVisible(True)
        self.update()

    def paintEvent(self, _ev):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        fg = self.palette().color(QtGui.QPalette.ColorRole.WindowText)
        p.setPen(fg)
        fm = p.fontMetrics()

        n = self.values.size
        if n == 0:
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{self.title}: no data")
            p.end()
            return

        if self.mean_override is not None:
            mean = float(self.mean_override)
            label = f"{self.title}:  n={n}   axial mean {mean:.4g} {self.unit}"
        else:
            mean = float(np.mean(self.values))
            std = float(np.std(self.values))
            label = f"{self.title}:  n={n}   mean {mean:.4g} ± {std:.3g} {self.unit}"
        p.drawText(6, fm.ascent() + 2, label)

        lo, hi = self.fixed_range or (float(self.values.min()), float(self.values.max()))
        if hi <= lo:
            hi = lo + 1.0
        bins = int(np.clip(n // 2 + 3, 6, 18))
        hist, edges = np.histogram(self.values, bins=bins, range=(lo, hi))
        peak = max(int(hist.max()), 1)

        top = fm.height() + 8
        bottom = rect.height() - fm.height() - 4
        left, right = 8, rect.width() - 8
        plot_w = right - left
        plot_h = bottom - top

        bar_col = QtGui.QColor(70, 130, 180, 210)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bar_col)
        for k, hcount in enumerate(hist):
            if hcount == 0:
                continue
            x0 = left + plot_w * k / bins
            x1 = left + plot_w * (k + 1) / bins
            bh = plot_h * hcount / peak
            p.drawRect(QtCore.QRectF(x0 + 0.5, bottom - bh, max(x1 - x0 - 1.0, 1.0), bh))

        # mean marker
        mx = left + plot_w * (mean - lo) / (hi - lo)
        p.setPen(QtGui.QPen(QtGui.QColor(220, 80, 60), 1.5))
        p.drawLine(QtCore.QPointF(mx, top), QtCore.QPointF(mx, bottom))

        p.setPen(fg)
        p.drawLine(QtCore.QPointF(left, bottom), QtCore.QPointF(right, bottom))
        p.drawText(left, rect.height() - 3, f"{lo:.4g}")
        txt = f"{hi:.4g} {self.unit}"
        p.drawText(right - fm.horizontalAdvance(txt), rect.height() - 3, txt)
        p.end()


class StatsPanel(QtWidgets.QWidget):
    """Contents of the Statistics dock."""

    refreshRequested = QtCore.pyqtSignal()
    heatmapToggled = QtCore.pyqtSignal(bool)
    heatmapSigmaChanged = QtCore.pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(PAD, PAD, PAD, PAD)

        self.refresh_btn = QtWidgets.QPushButton("Refresh statistics")
        self.refresh_btn.clicked.connect(self.refreshRequested.emit)
        outer.addWidget(self.refresh_btn)

        self.heatmap = QtWidgets.QCheckBox("Areal-density heatmap (filaments + blobs)")
        self.heatmap.toggled.connect(self.heatmapToggled.emit)
        outer.addWidget(self.heatmap)
        self.heat_sigma = _SliderRow("heatmap radius", 8.0, 128.0, 32.0, "{:.0f}")
        self.heat_sigma.valueChanged.connect(self.heatmapSigmaChanged.emit)
        outer.addWidget(self.heat_sigma)
        self.colorbar = ColorbarWidget()
        outer.addWidget(self.colorbar)

        self.summary = QtWidgets.QLabel("no statistics yet — press Refresh")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        f = self.summary.font()
        f.setFamily("Consolas")
        self.summary.setFont(f)
        outer.addWidget(self.summary)

        self.hist_length = HistogramWidget("filament length", "px")
        self.hist_width = HistogramWidget("filament width", "px")
        self.hist_angle = HistogramWidget("filament orientation", "°", fixed_range=(0.0, 180.0))
        self.hist_blob = HistogramWidget("blob eq. diameter", "px")
        for h in (self.hist_length, self.hist_width, self.hist_angle, self.hist_blob):
            outer.addWidget(h)
        outer.addStretch(1)

    def set_stats(self, res: StatsResult) -> None:
        self.summary.setText(res.summary_text())
        self.hist_length.set_values(res.fil_lengths)
        self.hist_width.set_values(res.fil_widths)
        self.hist_angle.set_values(res.fil_angles, mean_override=res.mean_angle)
        self.hist_blob.set_values(res.blob_diameters)
