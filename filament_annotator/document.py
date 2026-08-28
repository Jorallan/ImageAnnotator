"""Per-image annotation document: everything that belongs to ONE image.

Several documents stay open at once (the Images panel); the main window
operates on the active one through thin property delegation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import io_formats as iof
from . import processing as proc
from .model import AnnotationModel
from .render import OverlayRenderer, to_display_u8


@dataclass
class Document:
    name: str
    source_path: Path | None
    image: np.ndarray  # float32 working image
    raw_image: np.ndarray  # original dtype, tracks crops
    display_u8: np.ndarray
    background: np.ndarray
    auto_polarity: int
    noise: float
    snapper: proc.RidgeSnapper
    model: AnnotationModel
    renderer: OverlayRenderer
    session: iof.SaveSession
    history: list = field(default_factory=list)
    selected: set = field(default_factory=set)
    hidden: set = field(default_factory=set)
    undo: list = field(default_factory=list)
    redo: list = field(default_factory=list)
    skel_cache: dict = field(default_factory=dict)
    stats_cache: dict = field(default_factory=dict)
    score_cache: dict = field(default_factory=dict)
    consensus_pol: int | None = None
    was_cropped: bool = False
    dirty: bool = False
    view_transform: object | None = None  # QTransform saved across switches
    thumbnail: object | None = None  # QPixmap, built lazily by the Images panel

    @classmethod
    def create(
        cls,
        image: np.ndarray,
        raw: np.ndarray,
        instances: dict,
        session: iof.SaveSession,
        history: list,
        blob_ids: set | None = None,
        source_path: Path | None = None,
    ) -> "Document":
        image = image.astype(np.float32)
        background = proc.estimate_background(image)
        model = AnnotationModel(
            shape=tuple(image.shape),
            instances=dict(instances),
            blob_ids=set(blob_ids or ()),
        )
        model.next_id = max(instances, default=0) + 1
        auto_polarity = proc.estimate_polarity(image, background)
        return cls(
            name=session.base_stem,
            source_path=source_path,
            image=image,
            raw_image=raw,
            display_u8=to_display_u8(image),
            background=background,
            auto_polarity=auto_polarity,
            noise=proc.estimate_noise(image),
            snapper=proc.RidgeSnapper(image, background, auto_polarity),
            model=model,
            renderer=OverlayRenderer(model.shape),
            session=session,
            history=list(history),
        )

    def clear_caches(self) -> None:
        """Drop every derived-measurement cache (one place, so a new cache
        cannot be forgotten by a caller)."""
        self.skel_cache.clear()
        self.stats_cache.clear()
        self.score_cache.clear()

    def apply_crop(self, r0: int, r1: int, c0: int, c1: int) -> None:
        """Crop image + annotation in place (undo stacks become invalid)."""
        self.model = self.model.cropped(r0, r1, c0, c1)
        self.raw_image = np.ascontiguousarray(self.raw_image[r0:r1, c0:c1])
        self.image = self.raw_image.astype(np.float32)
        self.display_u8 = to_display_u8(self.image)
        self.background = proc.estimate_background(self.image)
        self.auto_polarity = proc.estimate_polarity(self.image, self.background)
        self.noise = proc.estimate_noise(self.image)
        self.snapper = proc.RidgeSnapper(self.image, self.background, self.auto_polarity)
        self.renderer = OverlayRenderer(self.model.shape)
        self.was_cropped = True
        self.undo.clear()
        self.redo.clear()
        self.clear_caches()
        self.consensus_pol = None
        self.thumbnail = None
        self.dirty = True
