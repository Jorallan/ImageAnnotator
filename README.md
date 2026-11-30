# PLECTA Annotator Demo

Interactive instance-segmentation tool for greyscale SEM images of thin, curved,
crossing filaments.

Each filament is painted as its own numbered instance, and **overlapping pixels
can belong to several instances at once** — the data model is a set of
per-instance masks, not a flat label image. A second class, **blobs** (area-like
regions such as contamination or fused bundles), can be annotated alongside
filaments and is kept strictly separate on disk.

Output files use the multilabel NPZ format and naming read by PLECTA's evaluation
code. Blob data lives only in extra `_blobs` files that older scripts never
match, so tools unaware of blobs keep working unchanged.

## Relation to PLECTA

PLECTA (github.com/Jorallan/PLECTA) reconstructs filament instances from a mask
without reading ground truth. The manual annotations made with this tool are the
reference readings PLECTA is scored against: the `*_multilabel.npz` written here
is the format of the reference annotations. The tool is machine-assisted (ridge
snapping, FWHM widths, suggested gap bridges the annotator accepts or rejects),
and the PLECTA annotation deposit describes how it was used.

Pipeline context: CNT SEM (github.com/Jorallan/CNT_SEM; synthetic SEM and
segmentation) and this tool supply images and annotations -> PLECTA (SEM mask to
filament instances) -> PLECTA app (local web UI around PLECTA) -> PLECTA-DEM
(reconstruction to DEM film geometry) -> CNT DEM / waLBerla (mesoscopic film
simulation, separate repository). This repository is standalone: PLECTA is not
required to run it.

## Setup & run

Requirements: Python 3.10+ and a PyQt desktop app (PyQt5 or PyQt6, auto-detected)
using numpy / scipy / scikit-image / tifffile / Pillow (see `requirements.txt`).
Developed on Windows; the launcher script is Windows-only, the Python code is not.

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Linux/macOS: .venv/bin/pip
.venv/Scripts/python run_annotator.py
```

`PLECTA Annotator.bat` (Windows) covers the three common cases (it uses a shared
environment if present, else a local `.venv`):

| Action | Result |
| ------ | ------ |
| double-click | start the app; creates a local `.venv` first if no environment is found |
| drag an image onto it | start with that image open |
| `"PLECTA Annotator.bat" build` | build `dist\PLECTA_Annotator\` (~240 MB), which runs with **no Python installed** — zip the folder and send it |

A file or folder can also be passed directly:

```bash
python run_annotator.py path/to/image.tif      # open an SEM image
python run_annotator.py path/to/results_dir    # correction mode (auto-discover)
```

**Inputs:** a greyscale SEM image (PNG/TIFF/JPG, 8 or 16 bit), or a previous
`<stem>_manual/` folder. **Outputs:** the `<stem>_manual/` folder described under
*What gets saved*.

Small example (no real data needed):

```bash
python demo/make_demo_image.py        # writes demo/demo_sem.png
python run_annotator.py demo/demo_sem.png
# paint a filament (P), Ctrl+S -> demo/demo_sem_manual/demo_sem_manual_multilabel.npz
```

## Opening images and existing annotations

- **Open image** (`Ctrl+O`) — greyscale PNG/TIFF/JPG, 8- or 16-bit. If a sibling
  `<stem>_manual/` folder from an earlier session exists, its annotation and
  history are **resumed automatically**. Images and folders can also be dropped
  onto the window.
- **Open folder** (`Ctrl+Shift+O`) — correction mode. The folder is scanned by
  filename convention, first match wins:
  - labels: `*_manual_labels.tif`, `*_post_labels.tif`, `*_reconnect_labels.tif`,
    `*_labels.tif`, `*.tif`
  - background: `*_original.*`, `*_post_overlay.png`, `*_reconnect_overlay.png`,
    `*_overlay.png`, `*_preview.png`
  - a same-stem `*_multilabel.npz` (or `*_multilabel.tif` + `*_multilabel_ids.json`)
    is **preferred** over the flat label TIFF, so per-instance overlap is recovered.

Pan with middle-drag or Space+drag; zoom with the wheel. Brightness / contrast /
gamma affect the display only, never the saved data.

**Cropping** (e.g. removing the SEM info banner): *Auto-crop* detects the bottom
banner strip, or the Crop tool (`K`) drags the region to keep. Annotations are
remapped into the new frame — pixels outside are dropped, instance IDs preserved
— and the undo history is cleared, since older snapshots no longer fit the frame.
On save the **cropped** image is written as `<stem>_manual_original.*`, so
reopening the `_manual` folder matches the annotation shape.

## Tools & keyboard shortcuts

Toolbar buttons show their plain-key shortcut as an underlined letter (J̲oin →
press `J`); where the label lacks the letter it is appended (Paint (B̲)).

| Key | Action |
| --- | ------ |
| `P` / `B` | Paint — freehand stroke |
| `L` | Line — drag a straight segment |
| `A` | Path — click vertices; `Enter` / double-click / *Rasterize* renders through the smoothing + width pipeline, `Backspace` drops the last vertex, `Esc` cancels |
| `E` | Erase (brush) — optionally restricted to the selected instance(s) |
| `C` | Cut — erases, then splits any instance left disconnected |
| `S` | Select — click an instance (`Ctrl`/`Shift`+click multi-selects; repeated clicks on an overlap cycle through its owners) |
| `K` | Crop — drag the region to **keep** (confirmed before applying) |
| `V` | Blob mode — strokes create **blob** instances instead of filaments |
| `T` | Statistics panel |
| `M` | Smooth / cleanup re-render of the selection |
| `J` | Join the selection into the lowest ID |
| `G` | Gap-bridge suggestions |
| `Del` | Delete the selection (undoable) |
| `R` | Toggle ridge snapping |
| `H` | Toggle overlay visibility |
| `[` / `]` or `Ctrl`+wheel | Brush radius down / up |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo (50-step stack) |
| `Ctrl+S` / `Ctrl+Alt+S` | Save current image / save all dirty images |
| `F` / `1` | Fit view / 100% zoom |
| `Esc` | Clear selection |

## Panels

Every panel is a dock: drag to rearrange, close what you don't need, and reopen
it from **View → Panels**. Window size and panel layout persist between
sessions; **View → Reset layout** restores the defaults.

- **Images** — one thumbnail per open image, with a ● marker when it has unsaved
  changes. Each image keeps its own annotation, history, undo stack and view.
- **Instances** — class, colour swatch, visibility, pixel area and delete per
  instance. *Convert class* flips the selection between filament and blob
  (undoable, logged as `reclass`) — useful when Blob mode was left on by mistake.
- **Bridges** — gap-bridge suggestions, accepted one at a time.
- **Scores** — segmentation-quality scores (below).
- **History** — the audit log, the same rows written to the CSV.
- **Statistics** (`T`) — counts, coverage, crossings, histograms of filament
  length / width / orientation and blob equivalent diameter, plus a toggleable
  **areal-density heatmap** layer with a colour-scale legend on the canvas. All
  values are in pixels; nothing extra is written on save.

Selected instances render at **full opacity** on their own layer above the main
overlay, so they stay visible however low the overlay-opacity slider is.
Selection is synchronised in both directions between the canvas and the
Instances and Scores tables.

## Assists

The Controls dock greys out any knob that currently has no effect, so
conflicting combinations cannot be dialled in. Each control's tooltip explains
it; the summary:

- **Auto-smoothing on placement** — a finished stroke's centerline is fitted with
  a smoothing spline and re-rendered as a clean ribbon. `M` applies the same on
  demand (blobs are instead skeletonised, or morphologically cleaned). With
  *Auto-center centerline on ridge*, the centerline additionally shifts onto the
  measured intensity crest, correcting strokes painted slightly off the filament.
  Corrections stay small (≤ ~8 px) and are skipped where no consistent crest is
  found, so the placement is never dragged onto a neighbouring fibre.
- **Width detection** — perpendicular intensity profiles are cut across the
  centerline and the width is the full width at half max, referenced to the
  **local profile minima** on each side of the peak (immune to the elevated
  background of dense mats). The reported width is **2× the nearer half-width**,
  so a crossing filament fusing into one side cannot bias it wide. Pick one of
  *dynamic* (per-sample, tapering), *consistent* (one median FWHM per instance)
  or *painted* (area / length, image ignored). Both FWHM methods fall back to
  painted width where the image gives no reliable signal.
- **Ridge snapping** (`R`) — while painting, each point is pulled perpendicular
  to the drawing direction onto an intensity ridge and then **tracks** it: the
  image is smoothed at brush scale, the first point prefers ridges near the
  cursor, later points may only drift a little, and the lock is subpixel-refined.
  Turn it off to draw exactly where you point.
- **Auto-segment stroke (Otsu)** — scribble roughly over a structure with a fat
  brush; an Otsu threshold computed from the pixels **under the stroke** keeps
  only the structure itself and never leaks outside the scribble. Optional
  morphological *Smooth* and *Force connectivity* (keep the largest piece).
  While on it replaces ribbon smoothing and ridge snapping; logged as `otsu=1`.
- **Gap bridges** (`G`) — endpoint pairs of different instances that are close
  and roughly collinear are drawn as dashed suggestions. Accepting joins the two
  and paints the connecting segment. Nothing is ever applied automatically.
- **Auto-increment instance after each stroke** (default on) — every stroke
  starts a fresh instance. Turn it off to build one instance from several
  strokes.

Blobs share the ID counter with filaments, so IDs are globally unique. Erase,
cut, select, undo and crop treat them like any instance, but blob↔filament joins
are refused, ridge snapping and bridges don't apply, and the width readout shows
area / equivalent diameter instead of FWHM.

## Segmentation scores

Scores answer "does this annotation sit on real image structure?", tuned for
inconsistent grey levels and dense mats: intensity is always compared against the
smoothed *local* background, the noise scale comes from the high-pass residual
(true pixel noise, which dense coverage cannot inflate), and bright-vs-dark
polarity is calibrated from the annotation itself, so a wrong global guess cannot
zero every score.

- **filaments** — 45% profile support (fraction of profiles with a significant
  local peak), 30% peak contrast, 25% width plausibility.
- **blobs** — 75% interior-vs-surroundings contrast, 25% hole-free solidity.

Rows are sorted worst-first and marked ■ poor (< 40) / ▲ check (40–69) / ● good
(≥ 70) — the marker carries the meaning, not the colour alone. Hover for the
per-measure breakdown, click to select and centre the instance. Scores recompute
while the tab is open and are cached per instance. Advisory only, never saved.

## What gets saved (`Ctrl+S`)

For a source image `<dir>/<stem>.<ext>`, everything goes to `<dir>/<stem>_manual/`:

| File | Contents |
| ---- | -------- |
| `<stem>_manual_multilabel.npz` | **Primary format.** CSR-style overlap-aware instance set: `ids` (N), `indptr` (N+1), `indices` (flat row-major pixel indices, concatenated), `shape` = [H, W] |
| `<stem>_manual_overlay.png` | SEM image with instances alpha-blended at `id_color(id)` (alpha / background-dim / colour-gain adjustable in Save options) |
| `<stem>_manual_instances_color.png` | Per-instance colour field alone on black; overlap pixels average their owners' colours |
| `<stem>_manual_history.csv` | Audit log: `step,action,ids_before,id_after,pixels_changed,note` |
| `<stem>_manual_centerlines.json` | Interchange (used for nnU-Net labels): `{"id", "centerline_xy" [(x,y)…], "width_px"}` per filament |
| `<stem>_manual_original.<ext>` | Copy of the source image, so the folder is self-contained for later correction rounds |
| `<stem>_manual_blobs.npz` | Blob instances only (same CSR format) — written only when blobs exist, deleted when the last one is removed |
| `<stem>_manual_classes.json` | `{"filament_ids": [...], "blob_ids": [...]}` |

Instance colours are the deterministic
`id_color(id) = ((id*53)%256, (id*97)%256, (id*193)%256) / 255`, identical across
sessions and tools.

**Backward compatibility:** the standard multilabel NPZ contains filaments only.
A blob-aware script merges the two with `{**load(multilabel), **load(blobs)}` —
IDs never collide. The only shared artifact showing blobs is the human-preview
`_overlay.png`. Existing flat and layered TIFF annotations can still be opened,
but the app no longer writes TIFF companions.

## Preparing nnU-Net training data

Annotated real SEM images can be added to the nnU-Net line-segmentation training
set of [CNT_SEM](https://github.com/Jorallan/CNT_SEM):

1. Annotate each image here and save (`Ctrl+S`); this writes `<stem>_manual/`
   including `<stem>_manual_centerlines.json`.
2. In CNT_SEM, stage the annotated images next to the synthetic pairs. The
   line labels are rasterised from the per-instance centrelines, not
   skeletonised from the union mask:
   `python tools/stage_real_pairs.py --exclude <held-out stem> --repeat 8`
   Keep at least one annotated image out with `--exclude` to score on.
3. Train with `UNet/adaptive/train_nnunet_lines.py` (see the CNT_SEM README).

## Tests

```bash
.venv/Scripts/python -m pytest tests -q        # GUI tests run offscreen, no display needed
```

97 tests cover the `.npz` round-trip through the reference loader
verbatim, label/multipage TIFF rules, discovery priorities and naming, smoothing,
FWHM accuracy on synthetic filaments, ridge snapping, bridge geometry, scoring,
panel recovery and drag-and-drop, and a full offscreen GUI cycle (paint → erase →
cut → join → smooth → bridge → undo/redo → save → reopen).
`tools/offscreen_check.py` runs the same end-to-end check without pytest.

## Citation and licence

If annotations made with this tool contribute to published work, cite the PLECTA
paper and this repository (github.com/Jorallan/ImageAnnotator); no separate
citation file is provided. Author: Oday Allan.

Licence: MIT, see [LICENSE](LICENSE).
