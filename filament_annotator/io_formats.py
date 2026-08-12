"""File formats and naming conventions of the downstream analysis pipeline.

All formats here are contract-fixed — see README. The CSR ``.npz`` is the
primary overlap-aware format; the flat label TIFF, multi-page TIFF + JSON
sidecar, preview PNGs, history CSV and centerline JSON are companions.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from .colors import id_color_u8

# ---------------------------------------------------------------------------
# CSR multilabel .npz
# ---------------------------------------------------------------------------


def save_multilabel_npz(path: Path, instances: dict[int, np.ndarray], shape: tuple[int, int]) -> None:
    """`instances`: {id: sorted flat row-major indices}."""
    ids = sorted(instances)
    indptr = np.zeros(len(ids) + 1, dtype=np.int64)
    chunks = []
    for k, cid in enumerate(ids):
        flat = np.asarray(instances[cid], dtype=np.int64)
        indptr[k + 1] = indptr[k] + flat.size
        chunks.append(flat)
    indices = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
    np.savez_compressed(
        str(path),
        ids=np.asarray(ids, dtype=np.int64),
        indptr=indptr,
        indices=indices,
        shape=np.asarray(shape, dtype=np.int64),
    )


def load_multilabel_npz(path: Path) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    """Returns ({id: sorted flat indices}, (H, W))."""
    d = np.load(str(path), allow_pickle=False)
    shape = tuple(int(v) for v in d["shape"])
    ids = [int(v) for v in d["ids"]]
    indptr = np.asarray(d["indptr"]).astype(np.int64)
    indices = np.asarray(d["indices"]).astype(np.int64)
    instances = {}
    for k, cid in enumerate(ids):
        instances[cid] = np.sort(indices[indptr[k] : indptr[k + 1]])
    return instances, shape


# ---------------------------------------------------------------------------
# flat label TIFF (overlap resolved by rule)
# ---------------------------------------------------------------------------

OVERLAP_RULES = ("longest", "lowest", "highest", "random", "brightest", "darkest")


def render_flat_labels(
    instances: dict[int, np.ndarray],
    shape: tuple[int, int],
    rule: str = "longest",
    image: np.ndarray | None = None,
) -> np.ndarray:
    """Flat label image; overlapping pixels resolved so the rule's winner is
    painted last. 'longest' = largest-area instance wins. 'brightest'/
    'darkest' = the instance with the higher/lower median underlying grey
    value wins (requires `image`) — i.e. the brighter filament sits on top."""
    if rule not in OVERLAP_RULES:
        raise ValueError(f"unknown overlap rule {rule!r}")
    ids = sorted(instances)
    if rule == "longest":  # paint small first so large overwrite
        order = sorted(ids, key=lambda i: instances[i].size)
    elif rule == "lowest":  # paint high ids first so low overwrite
        order = sorted(ids, reverse=True)
    elif rule == "highest":
        order = sorted(ids)
    elif rule in ("brightest", "darkest"):
        if image is None:
            raise ValueError(f"overlap rule {rule!r} needs the greyscale image")
        flat_img = np.asarray(image, dtype=np.float32).ravel()
        med = {cid: float(np.median(flat_img[instances[cid]])) for cid in ids}
        # winner painted last: ascending medians for brightest, descending for darkest
        order = sorted(ids, key=lambda i: med[i], reverse=(rule == "darkest"))
    else:  # random winner, reproducible
        rng = np.random.default_rng(0)
        order = list(rng.permutation(ids))
    max_id = max(ids, default=0)
    dtype = np.uint16 if max_id <= 65535 else np.uint32
    lab = np.zeros(shape[0] * shape[1], dtype=dtype)
    for cid in order:
        lab[instances[cid]] = cid
    return lab.reshape(shape)


def save_labels_tif(
    path: Path, instances, shape, rule: str = "longest", image: np.ndarray | None = None
) -> None:
    tifffile.imwrite(
        str(path),
        render_flat_labels(instances, shape, rule, image=image),
        photometric="minisblack",
    )


def load_labels_tif(path: Path) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    lab = tifffile.imread(str(path))
    if lab.ndim == 3:  # unexpected multi-channel; take first plane
        lab = lab[..., 0] if lab.shape[-1] in (3, 4) else lab[0]
    lab = lab.astype(np.int64)
    shape = lab.shape
    flatlab = lab.ravel()
    instances: dict[int, np.ndarray] = {}
    for cid in np.unique(flatlab):
        if cid <= 0:
            continue
        instances[int(cid)] = np.flatnonzero(flatlab == cid).astype(np.int64)
    return instances, (int(shape[0]), int(shape[1]))


# ---------------------------------------------------------------------------
# multi-page TIFF + sidecar JSON
# ---------------------------------------------------------------------------


def save_multilabel_tif(path: Path, sidecar: Path, instances, shape) -> None:
    ids = sorted(instances)
    max_id = max(ids, default=0)
    dtype = np.uint16 if max_id <= 65535 else np.uint32
    pages = np.zeros((max(len(ids), 1), shape[0] * shape[1]), dtype=dtype)
    for k, cid in enumerate(ids):
        pages[k, instances[cid]] = cid
    # explicit photometric: a 3/4-page stack must not be stored as RGB planes
    tifffile.imwrite(
        str(path), pages.reshape(-1, shape[0], shape[1]), photometric="minisblack"
    )
    sidecar.write_text(json.dumps({"page_to_id": [int(i) for i in ids]}), encoding="utf-8")


def load_multilabel_tif(path: Path, sidecar: Path | None) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    pages = tifffile.imread(str(path))
    if pages.ndim == 2:
        pages = pages[None]
    shape = (int(pages.shape[1]), int(pages.shape[2]))
    page_to_id = None
    if sidecar is not None and sidecar.exists():
        page_to_id = json.loads(sidecar.read_text(encoding="utf-8"))["page_to_id"]
    instances: dict[int, np.ndarray] = {}
    for k in range(pages.shape[0]):
        flat = np.flatnonzero(pages[k].ravel()).astype(np.int64)
        if flat.size == 0:
            continue
        if page_to_id is not None:
            cid = int(page_to_id[k])
        else:  # fall back to the page's own pixel value
            cid = int(pages[k].ravel()[flat[0]])
        if cid > 0:
            instances[cid] = np.union1d(instances.get(cid, np.empty(0, np.int64)), flat)
    return instances, shape


# ---------------------------------------------------------------------------
# preview PNGs
# ---------------------------------------------------------------------------


def instance_color_field(instances, shape) -> tuple[np.ndarray, np.ndarray]:
    """Returns (rgb float32 (H,W,3) in [0,1] averaged over owners, count (H,W))."""
    H, W = shape
    count = np.zeros(H * W, dtype=np.int32)
    csum = np.zeros((H * W, 3), dtype=np.float32)
    for cid, flat in instances.items():
        col = np.asarray(id_color_u8(cid), dtype=np.float32) / 255.0
        count[flat] += 1
        csum[flat] += col
    rgb = np.zeros_like(csum)
    nz = count > 0
    rgb[nz] = csum[nz] / count[nz, None]
    return rgb.reshape(H, W, 3), count.reshape(H, W)


def save_preview_pngs(
    dir_path: Path,
    stem: str,
    instances,
    shape,
    background_u8: np.ndarray | None,
    alpha: float = 0.72,
    dim: float = 1.0,
    gain: float = 1.0,
    overlay_extra: dict | None = None,
) -> None:
    """Writes <stem>_overlay.png, <stem>_instances_color.png, <stem>_overlap.png.

    `background_u8`: greyscale uint8 (H, W) SEM display image, or None.
    `dim` scales the background, `gain` scales instance colours before the
    alpha blend. `overlay_extra` (e.g. blob instances) is blended into the
    human-preview overlay PNG only — the colour-field and overlap PNGs keep
    their filament-only contract."""
    rgb, count = instance_color_field(instances, shape)
    rgb_gained = np.clip(rgb * gain, 0.0, 1.0)

    color_u8 = (rgb_gained * 255.0 + 0.5).astype(np.uint8)
    color_u8[count == 0] = 0
    Image.fromarray(color_u8).save(dir_path / f"{stem}_instances_color.png")

    overlap = ((count > 1) * 255).astype(np.uint8)
    Image.fromarray(overlap).save(dir_path / f"{stem}_overlap.png")

    if overlay_extra:
        rgb, count = instance_color_field({**instances, **overlay_extra}, shape)
        rgb_gained = np.clip(rgb * gain, 0.0, 1.0)

    if background_u8 is None:
        base = np.zeros((*shape, 3), dtype=np.float32)
    else:
        base = np.repeat(
            (background_u8.astype(np.float32) / 255.0 * dim)[..., None], 3, axis=2
        )
        base = np.clip(base, 0.0, 1.0)
    blend = base.copy()
    m = count > 0
    blend[m] = (1.0 - alpha) * base[m] + alpha * rgb_gained[m]
    Image.fromarray((np.clip(blend, 0, 1) * 255.0 + 0.5).astype(np.uint8)).save(
        dir_path / f"{stem}_overlay.png"
    )


def save_classes_json(path: Path, filament_ids: list[int], blob_ids: list[int]) -> None:
    path.write_text(
        json.dumps(
            {
                "filament_ids": [int(i) for i in sorted(filament_ids)],
                "blob_ids": [int(i) for i in sorted(blob_ids)],
            }
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# history CSV
# ---------------------------------------------------------------------------

HISTORY_COLUMNS = ["step", "action", "ids_before", "id_after", "pixels_changed", "note"]


@dataclass
class HistoryEntry:
    step: int
    action: str
    ids_before: list[int] = field(default_factory=list)
    id_after: int | None = None
    pixels_changed: int = 0
    note: str = ""

    def row(self) -> list[str]:
        return [
            str(self.step),
            self.action,
            ";".join(str(i) for i in self.ids_before),
            "" if self.id_after is None else str(self.id_after),
            str(self.pixels_changed),
            self.note,
        ]


def save_history_csv(path: Path, entries: list[HistoryEntry]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HISTORY_COLUMNS)
        for e in entries:
            w.writerow(e.row())


def load_history_csv(path: Path) -> list[HistoryEntry]:
    out: list[HistoryEntry] = []
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        header = next(rd, None)
        if header is None:
            return out
        for row in rd:
            if len(row) < 6:
                continue
            ids_before = [int(v) for v in row[2].split(";") if v.strip()]
            out.append(
                HistoryEntry(
                    step=int(row[0]),
                    action=row[1],
                    ids_before=ids_before,
                    id_after=int(row[3]) if row[3].strip() else None,
                    pixels_changed=int(row[4]) if row[4].strip() else 0,
                    note=row[5],
                )
            )
    return out


# ---------------------------------------------------------------------------
# centerline JSON (optional interchange format)
# ---------------------------------------------------------------------------


def save_centerline_json(
    path: Path,
    shape: tuple[int, int],
    filaments: list[dict],
    default_width_px: float = 5.0,
) -> None:
    """`filaments`: [{"id", "centerline_xy" [(x,y)...], "width_px"}, ...]."""
    doc = {
        "image_shape_rc": [int(shape[0]), int(shape[1])],
        "default_width_px": float(default_width_px),
        "filaments": [
            {
                "id": int(f["id"]),
                "centerline_xy": [[float(x), float(y)] for x, y in f["centerline_xy"]],
                "width_px": float(f.get("width_px", default_width_px)),
            }
            for f in filaments
        ],
    }
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def load_centerline_json(path: Path) -> tuple[tuple[int, int], float, list[dict]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    shape = (int(doc["image_shape_rc"][0]), int(doc["image_shape_rc"][1]))
    dw = float(doc.get("default_width_px", 5.0))
    return shape, dw, doc.get("filaments", [])


# ---------------------------------------------------------------------------
# folder discovery / session naming
# ---------------------------------------------------------------------------

LABEL_PATTERNS = [
    "*_manual_labels.tif",
    "*_post_labels.tif",
    "*_reconnect_labels.tif",
    "*_labels.tif",
    "*.tif",
]
BACKGROUND_PATTERNS = [
    "*_original.*",
    "*_post_overlay.png",
    "*_reconnect_overlay.png",
    "*_overlay.png",
    "*_preview.png",
]
# suffixes stripped from a discovered filename to recover the base stem
_KNOWN_SUFFIXES = [
    "_manual_labels",
    "_post_labels",
    "_reconnect_labels",
    "_multilabel_ids",
    "_multilabel",
    "_labels",
    "_original",
    "_post_overlay",
    "_reconnect_overlay",
    "_overlay",
    "_preview",
    "_instances_color",
    "_overlap",
    "_history",
    "_centerlines",
    "_blobs",
    "_classes",
]


def strip_artifact_suffix(stem: str) -> str:
    for suf in _KNOWN_SUFFIXES:
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    if stem.endswith("_manual"):  # session infix, e.g. img_manual_multilabel -> img
        stem = stem[: -len("_manual")]
    return stem


@dataclass
class DiscoveredInputs:
    folder: Path
    label_tif: Path | None = None
    multilabel_npz: Path | None = None
    multilabel_tif: Path | None = None
    multilabel_ids_json: Path | None = None
    background: Path | None = None
    history_csv: Path | None = None
    base_stem: str | None = None
    blobs_npz: Path | None = None
    blobs_tif: Path | None = None


def discover_inputs(folder: Path) -> DiscoveredInputs:
    """Auto-discover annotation inputs in a folder per the pipeline's
    filename conventions (first matching pattern wins, sorted within)."""
    folder = Path(folder)
    out = DiscoveredInputs(folder=folder)

    for pat in LABEL_PATTERNS:
        matches = sorted(folder.glob(pat))
        if pat == "*.tif":  # generic fallback: skip page stacks and blob files
            matches = [
                m for m in matches
                if not m.stem.endswith("_multilabel") and not m.stem.endswith("_blobs")
            ]
        if matches:
            out.label_tif = matches[0]
            break

    if out.label_tif is not None:
        out.base_stem = strip_artifact_suffix(out.label_tif.stem)

    for pat in BACKGROUND_PATTERNS:
        matches = sorted(folder.glob(pat))
        matches = [m for m in matches if m.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")]
        if matches:
            preferred = [m for m in matches if out.base_stem and strip_artifact_suffix(m.stem) == out.base_stem]
            out.background = (preferred or matches)[0]
            break

    # prefer overlap-aware companions with the same base stem
    def same_stem(p: Path) -> bool:
        return out.base_stem is None or strip_artifact_suffix(p.stem) == out.base_stem

    npzs = [p for p in sorted(folder.glob("*_multilabel.npz")) if same_stem(p)]
    if npzs:
        out.multilabel_npz = npzs[0]
    mtifs = [p for p in sorted(folder.glob("*_multilabel.tif")) if same_stem(p)]
    if mtifs:
        out.multilabel_tif = mtifs[0]
        sidecar = mtifs[0].with_name(mtifs[0].stem + "_ids.json")
        if sidecar.exists():
            out.multilabel_ids_json = sidecar

    hists = [p for p in sorted(folder.glob("*_history.csv")) if same_stem(p)]
    if hists:
        out.history_csv = hists[0]

    # blob companions (never candidates for the filament inputs above)
    bnpz = [p for p in sorted(folder.glob("*_blobs.npz")) if same_stem(p)]
    if bnpz:
        out.blobs_npz = bnpz[0]
    btif = [p for p in sorted(folder.glob("*_blobs.tif")) if same_stem(p)]
    if btif:
        out.blobs_tif = btif[0]
    return out


@dataclass
class SaveSession:
    """Where and under what names artifacts get written.

    For source image ``<dir>/<stem>.<ext>`` everything goes to the sibling
    folder ``<dir>/<stem>_manual/`` as ``<stem>_manual_<artifact>.<ext>``."""

    source_image: Path | None
    base_stem: str
    out_dir: Path

    @property
    def stem(self) -> str:  # effective artifact stem
        return f"{self.base_stem}_manual"

    def path(self, artifact: str, ext: str) -> Path:
        return self.out_dir / f"{self.stem}_{artifact}.{ext}"

    @classmethod
    def for_image(cls, image_path: Path) -> "SaveSession":
        image_path = Path(image_path)
        base = strip_artifact_suffix(image_path.stem)
        if base.endswith("_manual"):
            base = base[: -len("_manual")]
        return cls(
            source_image=image_path,
            base_stem=base,
            out_dir=image_path.parent / f"{base}_manual",
        )

    @classmethod
    def for_folder(cls, folder: Path, base_stem: str, background: Path | None) -> "SaveSession":
        folder = Path(folder)
        base = base_stem
        if base.endswith("_manual"):
            base = base[: -len("_manual")]
        # if we're already inside "<base>_manual", keep writing there;
        # otherwise create the sibling folder next to the inputs
        if folder.name == f"{base}_manual":
            out_dir = folder
        else:
            out_dir = folder / f"{base}_manual"
        return cls(source_image=background, base_stem=base, out_dir=out_dir)


def copy_original_into_session(session: SaveSession) -> None:
    """Copy the source/background image into the output folder as
    <stem>_manual_original.<ext> so the folder is self-contained and
    re-discoverable for later correction rounds."""
    src = session.source_image
    if src is None or not src.exists():
        return
    dst = session.path("original", src.suffix.lstrip("."))
    if dst.resolve() == src.resolve():
        return
    shutil.copyfile(src, dst)


def save_original_array(session: SaveSession, raw: np.ndarray) -> Path:
    """Write the working image itself as <stem>_manual_original.<ext> — used
    when the in-app image no longer matches the source file (e.g. after a
    crop). Removes stale _original files with other extensions so folder
    discovery cannot pick up the uncropped one."""
    suffix = session.source_image.suffix.lower() if session.source_image else ".tif"
    if suffix in (".tif", ".tiff"):
        ext = suffix.lstrip(".")
    elif raw.dtype in (np.uint8, np.uint16) and suffix in (".png", ".jpg", ".jpeg", ".bmp"):
        ext = "png"  # lossless; jpg/bmp sources get upgraded
    else:
        ext = "tif"
    dst = session.path("original", ext)
    for stale in session.out_dir.glob(f"{session.stem}_original.*"):
        if stale != dst:
            stale.unlink(missing_ok=True)
    if ext == "tif":
        tifffile.imwrite(str(dst), raw, photometric="minisblack")
    else:
        Image.fromarray(raw).save(dst)
    return dst
