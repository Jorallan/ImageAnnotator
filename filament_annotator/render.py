"""Image loading, display LUT and overlay compositing for the canvas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from .colors import id_color_u8
from .model import AnnotationModel
from .qt_compat import QtGui


def load_grayscale_raw(path: Path) -> np.ndarray:
    """Load any supported image as 2D greyscale, keeping the original dtype
    where possible (RGB inputs are averaged and cast back to integer)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
    else:
        arr = np.asarray(Image.open(path))
    arr = np.asarray(arr)
    if arr.ndim == 3:
        if arr.shape[0] in (3, 4) and arr.shape[0] < min(arr.shape[1:]):  # CHW
            arr = np.moveaxis(arr, 0, -1)
        dtype = arr.dtype
        arr = arr[..., :3].astype(np.float32).mean(axis=2)
        if np.issubdtype(dtype, np.integer):
            arr = np.round(arr).astype(dtype)
    return arr


def load_grayscale(path: Path) -> np.ndarray:
    """Load any supported image as float32 greyscale (original value range)."""
    return load_grayscale_raw(path).astype(np.float32)


def to_display_u8(image: np.ndarray) -> np.ndarray:
    """Percentile-normalised 8-bit version for display and overlay PNGs."""
    lo, hi = np.percentile(image, (0.5, 99.5))
    if hi <= lo:
        lo, hi = float(image.min()), float(image.max())
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)
    out = (image - lo) / (hi - lo)
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def display_lut(brightness: float, contrast: float, gamma: float) -> np.ndarray:
    """256-entry uint8 LUT. brightness in [-1,1], contrast multiplier > 0,
    gamma > 0. View-only — never touches saved data."""
    x = np.linspace(0.0, 1.0, 256)
    y = (x - 0.5) * contrast + 0.5 + brightness
    y = np.clip(y, 0.0, 1.0) ** (1.0 / max(gamma, 1e-3))
    return (y * 255.0 + 0.5).astype(np.uint8)


def gray_qimage(gray_u8: np.ndarray) -> QtGui.QImage:
    h, w = gray_u8.shape
    arr = np.ascontiguousarray(gray_u8)
    img = QtGui.QImage(arr.data, w, h, arr.strides[0], QtGui.QImage.Format.Format_Grayscale8)
    return img.copy()  # detach from numpy buffer


def rgba_qimage(rgba_u8: np.ndarray) -> QtGui.QImage:
    h, w = rgba_u8.shape[:2]
    arr = np.ascontiguousarray(rgba_u8)
    img = QtGui.QImage(arr.data, w, h, arr.strides[0], QtGui.QImage.Format.Format_RGBA8888)
    return img.copy()


class OverlayRenderer:
    """Composites the instance overlay (average colour where instances
    overlap) into an RGBA buffer.

    Incremental: persistent per-pixel count / colour-sum accumulators are
    updated by DIFFING the visible instances against the last-rendered set.
    Instance pixel arrays are immutable by convention (every mutation replaces
    the array), so an `is` identity check detects change in O(1) per instance
    and only edited instances touch the accumulators — undo, redo and huge
    annotations all update in time proportional to what actually changed."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        H, W = shape
        self.rgba = np.zeros((H, W, 4), dtype=np.uint8)
        self._count = np.zeros(H * W, dtype=np.int32)
        self._csum = np.zeros((H * W, 3), dtype=np.float32)
        self._shown: dict[int, np.ndarray] = {}  # what the accumulators contain

    def _add(self, cid: int, flat: np.ndarray) -> None:
        col = np.asarray(id_color_u8(cid), dtype=np.float32)
        self._count[flat] += 1
        self._csum[flat] += col

    def _remove(self, cid: int, flat: np.ndarray) -> None:
        col = np.asarray(id_color_u8(cid), dtype=np.float32)
        self._count[flat] -= 1
        self._csum[flat] -= col

    def recompute(
        self,
        model: AnnotationModel,
        hidden: set[int],
        selected: set[int],
    ) -> np.ndarray:
        H, W = self.shape
        n = H * W

        visible = {
            cid: flat for cid, flat in model.instances.items() if cid not in hidden
        }
        for cid in list(self._shown):
            if cid not in visible:
                self._remove(cid, self._shown.pop(cid))
        for cid, flat in visible.items():
            prev = self._shown.get(cid)
            if prev is flat:  # unchanged (arrays are immutable by convention)
                continue
            if prev is not None:
                self._remove(cid, prev)
            self._add(cid, flat)
            self._shown[cid] = flat

        count = self._count
        csum = self._csum
        nz = count > 0
        rgb = np.zeros((n, 3), dtype=np.float32)
        rgb[nz] = csum[nz] / count[nz, None]

        # selection: pull colour toward white so it pops without changing hue much
        if selected:
            sel = np.zeros(n, dtype=bool)
            for cid in selected:
                flat = model.instances.get(cid)
                if flat is not None and cid not in hidden:
                    sel[flat] = True
            rgb[sel] = rgb[sel] * 0.55 + 255.0 * 0.45

        out = self.rgba
        out[..., :3] = (np.clip(rgb, 0, 255) + 0.5).astype(np.uint8).reshape(H, W, 3)
        out[..., 3] = (nz.astype(np.uint8) * 255).reshape(H, W)
        return out

    def selection_rgba(
        self,
        model: AnnotationModel,
        hidden: set[int],
        selected: set[int],
    ) -> np.ndarray | None:
        """RGBA layer containing ONLY the selected instances, meant to be
        drawn at full opacity above the main overlay so the selection stands
        out however low the overlay-opacity slider is. Returns None when
        nothing (visible) is selected."""
        H, W = self.shape
        n = H * W
        count = np.zeros(n, dtype=np.int32)
        csum = np.zeros((n, 3), dtype=np.float32)
        for cid in selected:
            flat = model.instances.get(cid)
            if flat is None or cid in hidden:
                continue
            col = np.asarray(id_color_u8(cid), dtype=np.float32)
            count[flat] += 1
            csum[flat] += col
        nz = count > 0
        if not nz.any():
            return None
        out = np.zeros((n, 4), dtype=np.uint8)
        rgb = csum[nz] / count[nz, None]
        rgb = rgb * 0.7 + 255.0 * 0.3  # slight white pull so it reads as "selected"
        out[nz, :3] = (np.clip(rgb, 0, 255) + 0.5).astype(np.uint8)
        out[nz, 3] = 255
        return out.reshape(H, W, 4)
