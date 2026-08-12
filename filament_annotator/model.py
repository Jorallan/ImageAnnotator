"""Overlap-aware instance store.

Each instance is a sorted int64 array of flat row-major pixel indices
(idx = row * W + col). Arrays are treated as immutable: every mutation
replaces the array, so undo snapshots are cheap shallow copies of the dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi

_STRUCT8 = np.ones((3, 3), dtype=bool)  # 8-connectivity for split/components


@dataclass
class AnnotationModel:
    """Instances share one ID space; `blob_ids` marks which of them are blob
    (area-like) instances rather than filaments."""

    shape: tuple[int, int]
    instances: dict[int, np.ndarray] = field(default_factory=dict)
    next_id: int = 1
    blob_ids: set[int] = field(default_factory=set)

    def is_blob(self, cid: int) -> bool:
        return cid in self.blob_ids

    def class_name(self, cid: int) -> str:
        return "blob" if cid in self.blob_ids else "filament"

    def set_class(self, cid: int, blob: bool) -> None:
        if blob:
            self.blob_ids.add(cid)
        else:
            self.blob_ids.discard(cid)

    # ---------------- basic queries ----------------

    @property
    def height(self) -> int:
        return self.shape[0]

    @property
    def width(self) -> int:
        return self.shape[1]

    def ids(self) -> list[int]:
        return sorted(self.instances)

    def area(self, cid: int) -> int:
        return int(self.instances[cid].size)

    def mask_for(self, cid: int) -> np.ndarray:
        m = np.zeros(self.height * self.width, dtype=bool)
        m[self.instances[cid]] = True
        return m.reshape(self.shape)

    def bbox_for(self, cid: int, pad: int = 0) -> tuple[int, int, int, int]:
        """(r0, r1, c0, c1) half-open bounding box of an instance."""
        flat = self.instances[cid]
        rows = flat // self.width
        cols = flat % self.width
        r0 = max(int(rows.min()) - pad, 0)
        r1 = min(int(rows.max()) + 1 + pad, self.height)
        c0 = max(int(cols.min()) - pad, 0)
        c1 = min(int(cols.max()) + 1 + pad, self.width)
        return r0, r1, c0, c1

    def crop_mask(self, cid: int, pad: int = 0):
        """Boolean mask cropped to the instance bbox. Returns (mask, (r0, c0))."""
        r0, r1, c0, c1 = self.bbox_for(cid, pad)
        flat = self.instances[cid]
        rows = flat // self.width - r0
        cols = flat % self.width - c0
        m = np.zeros((r1 - r0, c1 - c0), dtype=bool)
        m[rows, cols] = True
        return m, (r0, c0)

    def owners_of(self, row: int, col: int) -> list[int]:
        """Instance ids owning a pixel (sorted)."""
        if not (0 <= row < self.height and 0 <= col < self.width):
            return []
        idx = row * self.width + col
        out = []
        for cid, flat in self.instances.items():
            k = np.searchsorted(flat, idx)
            if k < flat.size and flat[k] == idx:
                out.append(cid)
        return sorted(out)

    def owners_near(self, row: int, col: int, radius: int = 3) -> list[int]:
        """Instance ids with any pixel within `radius` of (row, col), sorted by
        distance of their closest pixel (ties: smaller area first)."""
        r0 = max(row - radius, 0)
        r1 = min(row + radius + 1, self.height)
        c0 = max(col - radius, 0)
        c1 = min(col + radius + 1, self.width)
        cand: list[tuple[float, int, int]] = []
        for cid, flat in self.instances.items():
            lo = np.searchsorted(flat, r0 * self.width)
            hi = np.searchsorted(flat, (r1 - 1) * self.width + self.width)
            sub = flat[lo:hi]
            if sub.size == 0:
                continue
            rows = sub // self.width
            cols = sub % self.width
            sel = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
            if not sel.any():
                continue
            d2 = (rows[sel] - row) ** 2 + (cols[sel] - col) ** 2
            cand.append((float(d2.min()), self.area(cid), cid))
        cand.sort()
        return [cid for _, _, cid in cand]

    # ---------------- mutations (all return pixels_changed) ----------------

    def allocate_id(self) -> int:
        cid = self.next_id
        self.next_id += 1
        return cid

    def create_instance(
        self, flat: np.ndarray, cid: int | None = None, blob: bool = False
    ) -> tuple[int, int]:
        flat = np.unique(np.asarray(flat, dtype=np.int64))
        if cid is None:
            cid = self.allocate_id()
        else:
            self.next_id = max(self.next_id, cid + 1)
        self.instances[cid] = flat
        if blob:
            self.blob_ids.add(cid)
        return cid, int(flat.size)

    def add_pixels(self, cid: int, flat: np.ndarray) -> int:
        flat = np.asarray(flat, dtype=np.int64)
        old = self.instances[cid]
        new = np.union1d(old, flat)
        self.instances[cid] = new
        return int(new.size - old.size)

    def remove_pixels(self, cid: int, flat: np.ndarray) -> int:
        """Removes pixels; deletes the instance if it becomes empty."""
        flat = np.asarray(flat, dtype=np.int64)
        old = self.instances[cid]
        new = np.setdiff1d(old, flat, assume_unique=False)
        changed = int(old.size - new.size)
        if new.size == 0:
            del self.instances[cid]
            self.blob_ids.discard(cid)
        else:
            self.instances[cid] = new
        return changed

    def replace_pixels(self, cid: int, flat: np.ndarray) -> int:
        flat = np.unique(np.asarray(flat, dtype=np.int64))
        old = self.instances.get(cid, np.empty(0, dtype=np.int64))
        changed = int(np.setxor1d(old, flat).size)
        if flat.size == 0:
            self.instances.pop(cid, None)
            self.blob_ids.discard(cid)
        else:
            self.instances[cid] = flat
        return changed

    def delete_instance(self, cid: int) -> int:
        n = self.area(cid)
        del self.instances[cid]
        self.blob_ids.discard(cid)
        return n

    def join(self, ids: list[int]) -> tuple[int, int]:
        """Merge instances into the lowest id (keeps that id's class).
        Returns (kept_id, merged_area)."""
        ids = sorted(set(ids))
        keep = ids[0]
        merged = self.instances[keep]
        for cid in ids[1:]:
            merged = np.union1d(merged, self.instances[cid])
            del self.instances[cid]
            self.blob_ids.discard(cid)
        self.instances[keep] = merged
        return keep, int(merged.size)

    def components_of(self, cid: int) -> list[np.ndarray]:
        """8-connected components of an instance, as flat-index arrays,
        largest first."""
        mask, (r0, c0) = self.crop_mask(cid)
        lab, n = ndi.label(mask, structure=_STRUCT8)
        if n <= 1:
            return [self.instances[cid]]
        comps = []
        for k in range(1, n + 1):
            rows, cols = np.nonzero(lab == k)
            comps.append(np.sort((rows + r0) * self.width + (cols + c0)).astype(np.int64))
        comps.sort(key=lambda a: -a.size)
        return comps

    def split_components(self, cid: int) -> list[int]:
        """If the instance has >1 connected component, keep the largest under
        `cid` and give each remaining component a fresh id. Returns new ids."""
        comps = self.components_of(cid)
        if len(comps) <= 1:
            return []
        self.instances[cid] = comps[0]
        new_ids = []
        for comp in comps[1:]:  # split parts inherit the parent's class
            nid, _ = self.create_instance(comp, blob=self.is_blob(cid))
            new_ids.append(nid)
        return new_ids

    def cropped(self, r0: int, r1: int, c0: int, c1: int) -> "AnnotationModel":
        """New model remapped to the crop window (half-open rows/cols).
        Pixels outside the window are dropped; emptied instances disappear.
        `next_id` is preserved so IDs are never reused after a crop."""
        new_w = c1 - c0
        out: dict[int, np.ndarray] = {}
        for cid, flat in self.instances.items():
            rows = flat // self.width
            cols = flat % self.width
            keep = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
            if not keep.any():
                continue
            out[cid] = np.sort((rows[keep] - r0) * new_w + (cols[keep] - c0))
        return AnnotationModel(
            shape=(r1 - r0, new_w),
            instances=out,
            next_id=self.next_id,
            blob_ids=self.blob_ids & set(out),
        )

    # ---------------- snapshots ----------------

    def snapshot(self) -> tuple[dict[int, np.ndarray], int, set[int]]:
        return dict(self.instances), self.next_id, set(self.blob_ids)

    def restore(self, snap: tuple[dict[int, np.ndarray], int, set[int]]) -> None:
        self.instances = dict(snap[0])
        self.next_id = snap[1]
        self.blob_ids = set(snap[2])
