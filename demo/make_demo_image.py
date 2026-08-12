#!/usr/bin/env python
"""Generate a synthetic SEM-like test image of crossing filaments.

Writes demo/demo_sem.png (1024x1024 uint8). Useful for trying the annotator
without real microscope data:  python demo/make_demo_image.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def make_demo(shape=(1024, 1024), n_filaments=14, seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    H, W = shape
    canvas = np.zeros(shape, dtype=np.float32)

    for _ in range(n_filaments):
        # random smooth curve: start point + smoothly varying heading
        p = np.array([rng.uniform(0, H), rng.uniform(0, W)])
        heading = rng.uniform(0, 2 * np.pi)
        curvature = rng.normal(0, 0.004)
        sigma = rng.uniform(1.6, 3.2)  # cross-section width
        brightness = rng.uniform(0.55, 1.0)
        pts = []
        for _step in range(rng.integers(400, 1400)):
            pts.append(p.copy())
            heading += curvature + rng.normal(0, 0.01)
            p = p + np.array([np.sin(heading), np.cos(heading)])
            if not (-50 <= p[0] <= H + 50 and -50 <= p[1] <= W + 50):
                break
        pts = np.asarray(pts)
        rr = np.round(pts[:, 0]).astype(int)
        cc = np.round(pts[:, 1]).astype(int)
        ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        rr, cc = rr[ok], cc[ok]
        if len(rr) < 30:
            continue
        line = np.zeros(shape, dtype=np.float32)
        line[rr, cc] = 1.0
        canvas = np.maximum(canvas, brightness * ndi.gaussian_filter(line, sigma) * (sigma * 2.2))

    canvas = np.clip(canvas, 0, 1)
    # uneven illumination + noise, like a quick SEM scan
    yy, xx = np.mgrid[0:H, 0:W]
    illum = 0.75 + 0.25 * np.sin(yy / H * 2.1) * np.cos(xx / W * 1.7)
    img = 0.18 * illum + 0.72 * canvas * illum
    img += rng.normal(0, 0.035, shape)
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


if __name__ == "__main__":
    out = Path(__file__).parent / "demo_sem.png"
    Image.fromarray(make_demo()).save(out)
    print(f"wrote {out}")
