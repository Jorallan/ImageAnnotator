"""Deterministic instance-ID -> colour mapping (must match downstream pipeline)."""

from __future__ import annotations

import numpy as np


def id_color(cid: int) -> tuple[float, float, float]:
    """RGB in [0, 1], a deterministic function of instance ID."""
    return (
        (cid * 53) % 256 / 255.0,
        (cid * 97) % 256 / 255.0,
        (cid * 193) % 256 / 255.0,
    )


def id_color_u8(cid: int) -> tuple[int, int, int]:
    return ((cid * 53) % 256, (cid * 97) % 256, (cid * 193) % 256)


def id_colors_u8(ids: np.ndarray) -> np.ndarray:
    """Vectorised id_color for an array of ids -> (N, 3) uint8."""
    ids = np.asarray(ids, dtype=np.int64)
    return np.stack(
        [(ids * 53) % 256, (ids * 97) % 256, (ids * 193) % 256], axis=-1
    ).astype(np.uint8)
