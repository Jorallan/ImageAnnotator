"""Per-instance segmentation-quality scoring.

Grey levels in SEM images are not consistent across the frame, so every
measure here is LOCAL: intensity is compared against the smoothed local
background at the same coordinates and normalised by a robust (MAD-based)
noise scale. Scores are advisory (0-100) and never saved to disk.

Filament score =
    0.45 * support   (fraction of perpendicular profiles with a significant
                      local peak — robust to dense mats, where a global
                      background comparison fails)
  + 0.30 * contrast  (median profile-peak height in pixel-noise units,
                      saturating; bias of noise maxima subtracted)
  + 0.25 * width     (FWHM width consistency along the length + agreement
                      with the painted width)

Blob score =
    0.75 * contrast  (robust effect size between the blob interior and a
                      surrounding ring, either polarity)
  + 0.25 * fill      (1 - hole fraction: real blobs are solid)

Polarity for filament scoring is calibrated from the annotation itself
(consensus_polarity): the median intensity relationship at all annotated
centerlines decides bright-vs-dark, so a wrong auto-guess on dense mats
cannot zero every score.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import processing as proc
from .qt_compat import Qt, QtCore, QtGui, QtWidgets, contrasting_text


def consensus_polarity(
    image: np.ndarray,
    background: np.ndarray,
    paths: list[np.ndarray],
    fallback: int = 1,
) -> int:
    """Bright (+1) or dark (-1) filaments, decided by the annotation itself:
    median of (image - background) sampled along all annotated centerlines."""
    img = image.astype(np.float32)
    bg = background.astype(np.float32)
    vals = []
    for path in paths:
        if path is None or len(path) < 2:
            continue
        dense = proc.densify_polyline(np.asarray(path, dtype=np.float64), spacing=4.0)
        I = ndi.map_coordinates(img, [dense[:, 0], dense[:, 1]], order=1, mode="nearest")
        B = ndi.map_coordinates(bg, [dense[:, 0], dense[:, 1]], order=1, mode="nearest")
        vals.append(I - B)
    if not vals:
        return fallback
    med = float(np.median(np.concatenate(vals)))
    return 1 if med >= 0 else -1


def score_filament(
    image: np.ndarray,
    background: np.ndarray,
    noise: float,
    path_rc: np.ndarray,
    painted_width: float,
    polarity: int,
) -> tuple[float, dict]:
    if len(np.asarray(path_rc)) < 2:
        return 0.0, {"reason": "too small to score"}

    prof = proc.measure_widths_fwhm(
        image, background, path_rc, polarity=polarity, noise=noise,
        profile_halfwidth=float(np.clip(1.8 * painted_width + 4.0, 12.0, 48.0)),
    )
    if prof.width.size == 0:
        return 0.0, {"reason": "too small to score"}

    valid = np.isfinite(prof.width)
    valid_frac = float(valid.mean())

    peaks = prof.peak[np.isfinite(prof.peak)] if prof.peak is not None else np.zeros(0)
    median_peak_z = float(np.median(peaks) / noise) if peaks.size else 0.0
    # subtract ~2 (the typical max-of-noise within the search window) so
    # pure-noise "peaks" score ~0
    contrast = float(np.clip((median_peak_z - 2.0) / 3.5, 0.0, 1.0))

    width_cv = float("nan")
    if valid.sum() >= 3:
        w = prof.width[valid]
        width_cv = float(np.std(w) / max(np.mean(w), 1e-6))
        consistency = float(np.clip(1.0 - width_cv, 0.0, 1.0))
        med_w = float(np.median(w))
        agreement = float(np.exp(-abs(painted_width - med_w) / max(med_w, 1.0)))
        width_score = 0.6 * consistency + 0.4 * agreement
    else:
        width_score = 0.25  # cannot verify width -> mildly suspicious

    score = 100.0 * (0.45 * valid_frac + 0.30 * contrast + 0.25 * width_score)
    details = {
        "profiles with real peak": f"{valid_frac:.0%}",
        "median peak height": f"{median_peak_z:.1f}x noise",
        "width CV": "n/a" if not np.isfinite(width_cv) else f"{width_cv:.2f}",
        "painted width": f"{painted_width:.1f}px",
    }
    return float(np.clip(score, 0.0, 100.0)), details


def score_blob(
    image: np.ndarray,
    background: np.ndarray,
    noise: float,
    mask: np.ndarray,
    origin: tuple[int, int],
) -> tuple[float, dict]:
    """`mask`: cropped boolean blob mask (with padding); `origin`: its (r0, c0)."""
    r0, c0 = origin
    h, w = mask.shape
    img = image[r0 : r0 + h, c0 : c0 + w].astype(np.float32)
    bg = background[r0 : r0 + h, c0 : c0 + w].astype(np.float32)
    rel = img - bg
    ring = ndi.binary_dilation(mask, iterations=6) & ~mask
    if not mask.any() or not ring.any():
        return 0.0, {"reason": "too small to score"}
    med_in = float(np.median(rel[mask]))
    med_ring = float(np.median(rel[ring]))
    # blobs may be brighter OR darker than surroundings -> absolute effect
    effect = abs(med_in - med_ring) / noise
    contrast = float(np.clip(effect / 3.0, 0.0, 1.0))
    filled = ndi.binary_fill_holes(mask)
    fill_ratio = float(mask.sum()) / max(int(filled.sum()), 1)
    score = 100.0 * (0.75 * contrast + 0.25 * fill_ratio)
    details = {
        "interior vs ring effect (z)": f"{effect:.2f}",
        "interior median Δ": f"{med_in - med_ring:+.1f}",
        "hole-free fraction": f"{fill_ratio:.0%}",
    }
    return float(np.clip(score, 0.0, 100.0)), details


# ---------------------------------------------------------------------------
# panel
# ---------------------------------------------------------------------------


# Score bands. The marker and word carry the meaning on their own, so the
# colour is reinforcement rather than the only signal (colour-blind readers,
# greyscale printouts). Text colour is derived for contrast, not hard-coded.
_SCORE_BANDS = [
    (70.0, "●", "good", QtGui.QColor(46, 160, 67)),
    (40.0, "▲", "check", QtGui.QColor(222, 155, 22)),
    (-1.0, "■", "poor", QtGui.QColor(202, 60, 48)),
]


def _score_band(score: float):
    """(marker, word, colour) for a 0-100 score."""
    for threshold, marker, word, color in _SCORE_BANDS:
        if score >= threshold:
            return marker, word, color
    return _SCORE_BANDS[-1][1:]


class ScorePanel(QtWidgets.QWidget):
    """Per-instance quality scores, worst first. Advisory only."""

    scoreRequested = QtCore.pyqtSignal()
    instanceClicked = QtCore.pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.score_btn = QtWidgets.QPushButton("Score all instances")
        self.score_btn.clicked.connect(self.scoreRequested.emit)
        self.info = QtWidgets.QLabel(
            "0–100, local-contrast based: does each instance sit on real image "
            "structure? Worst first — review ■ poor and ▲ check rows (● good ≥ 70). "
            "Hover a row for the breakdown. Advisory only, never saved."
        )
        self.info.setWordWrap(True)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["id", "class", "score"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setStretchLastSection(True)
        self.table.cellClicked.connect(self._on_cell_clicked)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.score_btn)
        lay.addWidget(self.info)
        lay.addWidget(self.table)

    def _on_cell_clicked(self, row: int, _col: int):
        item = self.table.item(row, 0)
        if item is not None:
            self.instanceClicked.emit(item.data(Qt.ItemDataRole.UserRole))

    def highlight_instance(self, cid: int | None) -> None:
        """Select and scroll to the row of `cid` (canvas-side selection sync).
        Programmatic selection does not emit cellClicked, so no feedback loop."""
        self.table.clearSelection()
        if cid is None:
            return
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == cid:
                self.table.selectRow(row)
                self.table.scrollToItem(item)
                break

    def set_scores(self, rows: list[tuple[int, str, float, str]]) -> None:
        """`rows`: [(cid, class_name, score, tooltip)], displayed worst first."""
        rows = sorted(rows, key=lambda r: r[2])
        self.table.setRowCount(len(rows))
        for k, (cid, cls, score, tip) in enumerate(rows):
            id_item = QtWidgets.QTableWidgetItem(str(cid))
            id_item.setData(Qt.ItemDataRole.UserRole, cid)
            self.table.setItem(k, 0, id_item)
            self.table.setItem(k, 1, QtWidgets.QTableWidgetItem(cls))
            marker, word, color = _score_band(score)
            sc = QtWidgets.QTableWidgetItem(f"{marker} {score:.0f}")
            sc.setBackground(color)
            sc.setForeground(contrasting_text(color))
            sc.setData(Qt.ItemDataRole.UserRole, float(score))  # unformatted value
            sc.setData(Qt.ItemDataRole.AccessibleTextRole, f"score {score:.0f} of 100, {word}")
            self.table.setItem(k, 2, sc)
            for col in range(3):
                self.table.item(k, col).setToolTip(f"#{cid} — {word} ({score:.0f}/100)\n{tip}")
