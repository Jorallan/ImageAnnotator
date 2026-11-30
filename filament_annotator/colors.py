"""Deterministic instance-ID -> colour mapping (shared with the PLECTA annotation tooling)."""

from __future__ import annotations


def id_color(cid: int) -> tuple[float, float, float]:
    """RGB in [0, 1], a deterministic function of instance ID."""
    return (
        (cid * 53) % 256 / 255.0,
        (cid * 97) % 256 / 255.0,
        (cid * 193) % 256 / 255.0,
    )


def id_color_u8(cid: int) -> tuple[int, int, int]:
    return ((cid * 53) % 256, (cid * 97) % 256, (cid * 193) % 256)
