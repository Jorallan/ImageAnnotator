# PLECTA Annotator Demo

Interactive instance-segmentation tool for greyscale SEM images of thin, curved,
crossing filaments. **v2** adds a ribbon UI (Home / Annotate / Analyze / View), a
multi-image viewer bar (annotate several images side by side, each saved to its
own `_manual` folder), Line and Path tools with one-keystroke rasterization,
Otsu-based "auto-segment stroke", an auto-increment-instance toggle and an
incremental overlay compositor for snappier editing. The stable single-image
v1 is preserved as the git tag `v1.0` (`git checkout v1.0`). Each filament is painted as its own numbered instance;
**overlapping pixels can belong to several instances at once** (the data model is
per-instance masks, not a flat label image). A second instance class, **blobs**
(area-like regions), can be annotated alongside filaments and is kept strictly
separate on disk. Output files match the existing Python analysis pipeline's
formats and naming exactly — blob data lives only in extra `_blobs` files that
old scripts never match, so pipelines unaware of blobs keep working unchanged.

## Setup & run

The app is a PyQt desktop application (PyQt5 or PyQt6 — auto-detected) using
numpy / scipy / scikit-image / tifffile / Pillow.

**Option A — existing environment** (e.g. `C:\Repos\venv_cnt`, which already has
everything needed):

```bash
C:/Repos/venv_cnt/Scripts/python.exe run_annotator.py
```

**Option B — fresh environment:**

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python run_annotator.py
```

**Launchers (Windows):**

- `PLECTA Annotator.bat` — double-click to start (you can also drag an image
  file onto it to open that image directly). Uses `venv_cnt` if present, else
  a local `.venv`, else `pythonw` on PATH.
- `setup_and_run.bat` — for a machine that has Python 3.10+ but no
  dependencies: creates a private `.venv` in this folder (one time) and starts
  the app.
- `build_exe.bat` — builds a fully standalone app in `dist\PLECTA_Annotator\`
  (~240 MB) with **no Python required** on the target machine: zip that folder,
  send it, the recipient runs `PLECTA_Annotator.exe`.

You can pass a file or folder directly:

```bash
python run_annotator.py path/to/image.tif      # open an SEM image
python run_annotator.py path/to/results_dir    # correction mode (auto-discover)
```

No real data handy? Generate a synthetic test image:

```bash
python demo/make_demo_image.py
python run_annotator.py demo/demo_sem.png
```

## Opening images and existing annotations

- **Open image** (`Ctrl+O`): loads a greyscale image (PNG/TIFF/JPG, 8- or 16-bit).
  If a sibling folder `<stem>_manual/` from an earlier session exists, the saved
  annotation and history are **resumed automatically**.
- **Open folder** (`Ctrl+Shift+O`): correction mode. The folder is scanned for
  inputs by filename convention, first match wins:
  - label image: `*_manual_labels.tif`, `*_post_labels.tif`,
    `*_reconnect_labels.tif`, `*_labels.tif`, `*.tif`
  - background image: `*_original.*`, `*_post_overlay.png`,
    `*_reconnect_overlay.png`, `*_overlay.png`, `*_preview.png`
  - if a same-stem `*_multilabel.npz` (or `*_multilabel.tif` +
    `*_multilabel_ids.json`) exists, it is **preferred** over the flat label
    TIFF so per-instance overlap is recovered.

Pan with middle-drag (or hold Space and drag); zoom with the mouse wheel.
Brightness / contrast / gamma sliders in the Controls dock affect the display
only, never the saved data.

**Cropping** (e.g. removing the SEM info banner at the bottom): use *Auto-crop*
to detect the banner strip automatically, or the Crop tool (`K`) to drag the
region to keep. Existing annotations are remapped into the cropped frame
(pixels outside are dropped, instance IDs preserved); the undo history is
cleared because snapshots from the old frame no longer apply. On save, the
**cropped** image is written as `<stem>_manual_original.*`, so reopening the
`_manual` folder (correction mode) matches the annotation shape. If you
accidentally annotated an uncropped image: open it again (the annotation
auto-resumes), crop — the annotations follow — and save.

## Tools & keyboard shortcuts

Toolbar buttons show their plain-key shortcut as an underlined letter (J̲oin →
press `J`); buttons whose label doesn't contain the letter show it in
parentheses (Paint (B̲)).

| Key | Action |
| --- | ------ |
| `P` (or `B`) | Paint tool — freehand stroke |
| `L` | Line tool — drag a straight segment |
| `A` | Path tool — click to place vertices; `Enter` / double-click / the *Rasterize* button renders the path through the smoothing + width pipeline; `Backspace` removes the last vertex, `Esc` cancels |
| `E` | Erase tool (brush) — optionally restricted to the selected instance(s) |
| `C` | Cut tool — erases like the erase brush, then auto-splits any instance that got disconnected into separate instances |
| `S` | Select tool — click an instance (`Ctrl`/`Shift`+click to multi-select; repeated clicks on an overlap cycle through its owners) |
| `K` | Crop tool — drag a rectangle over the region to **keep** (confirm before applying); the *Auto-crop* toolbar button instead detects and removes a SEM info banner / scale-bar strip at the bottom |
| `V` | Blob mode toggle — while on, paint strokes create **blob** instances instead of filaments |
| `T` | Open/close the Statistics panel |
| `M` | Smooth / cleanup re-render of the selected instance(s) |
| `J` | Join the selected instances into the lowest ID |
| `G` | Find gap-bridge suggestions |
| `Del` | Delete selected instance(s) |
| `R` | Toggle ridge snapping |
| `H` | Toggle overlay visibility |
| `[` / `]` or `Ctrl`+wheel | Brush radius down / up |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo (50-step snapshot stack) |
| `Ctrl+S` | Save all artifacts |
| `F` / `1` | Fit view / 100% zoom |
| `Esc` | Clear selection |

The **Instances** panel lists every instance with its class, deterministic
colour swatch, a visibility checkbox, its pixel area and a delete button; the
*Convert class* button at the bottom toggles the selected instances between
filament and blob (undoable, logged as `reclass`) — handy when strokes were
painted with Blob mode accidentally on. The
**History** panel shows the audit log (same rows that get saved to the CSV).

Selected instances always render at **full opacity** on a layer above the
main overlay, so they stand out clearly even with the overlay-opacity slider
turned far down. Selection is synchronised in every direction: clicking an
instance on the canvas highlights and scrolls to its row in both the
Instances and Scores tables, and clicking a table row selects (and, from the
Scores tab, centres) the instance on the canvas.

## Smart assists

- **Auto-smoothing on placement** (toggle: *Auto-smooth strokes on placement*;
  *centerline smoothing* slider): a finished stroke's centerline is fitted with
  a smoothing spline and re-rendered as a clean ribbon, so jittery mouse input
  reads like a real filament. `M` applies the same treatment on demand to
  selected instances — including rough blobs, which are first skeletonised to
  find the dominant path between the two farthest endpoints (cleanup
  re-render). With *Auto-center centerline on ridge* enabled (default, FWHM
  width methods only), the re-rendered centerline is additionally shifted onto
  the measured intensity crest — correcting strokes painted slightly off the
  filament. Corrections are small (≤ ~8 px) and applied only when the detected
  crest is consistent along the stroke; where no crest is found (empty/noisy
  space) or the profiles lock onto different neighbouring fibres (a stroke
  much wider than the underlying structures), the placement is kept exactly
  as painted.
- **Width detection** (*ribbon width* selector — pick exactly one method):
  perpendicular intensity profiles are cut across the centerline; local width
  = full width at half max, referenced to the **local profile minima** on each
  side of the peak (immune to the elevated background of dense mats, which
  would otherwise bias widths narrow), with the profile window auto-scaled to
  the painted width so wide fibres are measured correctly. The reported width
  is **2x the nearer half-width from the peak** — identical on a symmetric
  profile, but immune to the one-sided widening where a crossing filament
  fuses into the profile (which would otherwise bias widths slightly wide).
  - *dynamic (FWHM profile)* — default: each instance gets a locally varying
    width (per-sample FWHM, despiked, interpolated across crossings, smoothed
    along the length), so ribbons taper like the real filament; the *width
    smoothing* slider controls how much the local profile is pulled toward the
    instance median (0 = fully local, 1 = uniform);
  - *consistent (FWHM median)* — one width per instance, the median FWHM;
  - *painted (area/length)* — constant width from what you painted, image
    ignored.
  The measured width is shown in the Controls dock when one instance is
  selected (per-sample width-vs-arclength in its tooltip). Both FWHM methods
  fall back to painted width where the image gives no reliable signal.
- **Ridge snapping** (`R`; strength slider; polarity auto/bright/dark): while
  painting, each stroke point is pulled perpendicular to the drawing direction
  onto an intensity ridge — and then **tracks that ridge**: the image is
  smoothed at the brush scale (wide blurry fibres present one clean crest),
  the first point prefers ridges near the cursor (no teleporting onto a
  brighter neighbour), later points may only drift a little per event, and the
  lock is subpixel-refined. Polarity in `auto` mode is calibrated from your
  existing annotations. Turn snapping off to draw exactly where you point
  (e.g. through noisy or broken regions).
- **Gap bridges** (`G` or the Bridges tab): endpoint pairs of different
  instances that are close and roughly collinear are suggested as dashed lines.
  Double-click (or *Accept*) joins the two instances and paints the connecting
  segment — nothing is ever applied automatically.

## Multiple images (Images panel)

*Open image(s)* accepts several files at once; each open image appears as a
thumbnail in the **Images** dock with a ● marker when it has unsaved changes.
Every image keeps its own independent annotation, history, undo stack and view;
click a thumbnail to switch. `Ctrl+S` saves the current image,
*Save all* (`Ctrl+Alt+S`) saves every dirty one. Opening an already-open file
just switches to it.

## Auto-segment stroke (Otsu)

Enable *Snap strokes to the structure underneath* in the Controls dock and
scribble roughly over a structure with a fat brush: an Otsu threshold computed
from the pixels **under the stroke** keeps only the actual structure (bright or
dark per the polarity setting), never leaking outside the scribble. Options:
*Smooth* (morphological closing, radius slider) and *Force connectivity* (keep
only the largest connected piece — discards specks of neighbouring structures
the scribble grazed). While enabled it replaces ribbon smoothing — press `M`
afterwards if you also want the centerline cleanup. Works for filaments and
blobs alike; logged as `otsu=1` in the history.

## Instance numbering

*Auto-increment instance after each stroke* (Brush section, default on): every
stroke starts a fresh instance. Turn it **off** to build one instance from
several strokes — each stroke keeps adding to the currently selected instance
(the last painted one is selected automatically).

## Blob instances

Some images contain blob-like areas (contamination, bundles fused into a mass)
that are not filaments. Toggle **Blob mode** (`V`) and paint them — scribble to
fill, then `M` to clean up (blob "smoothing" is morphological: closes gaps,
fills holes, smooths the boundary — no skeletonisation). Blobs share the same
ID counter as filaments (so IDs are globally unique) and show up in the
instance panel with class `blob`; *Show filament instances* / *Show blob
instances* checkboxes in the Display group let you display either class alone.

The Controls dock greys out any knob that currently has no effect (e.g. while
Auto-segment is on, stroke smoothing and ridge snapping are bypassed and shown
disabled; the Otsu sub-options enable only with Auto-segment; snap strength
only with snapping; width smoothing only with dynamic width), so conflicting
combinations cannot be dialled in. Erase, cut, select, undo and crop treat blobs
like any instance, but blob↔filament joins are refused, ridge snapping and
gap bridges don't apply to blobs, and the width readout shows area /
equivalent diameter instead of FWHM width.

**Backward compatibility:** every standard artifact below contains *only
filaments*, exactly as before. Blobs are written to two extra files —
`<stem>_manual_blobs.npz` (same CSR format) and `<stem>_manual_blobs.tif`
(flat labels) — whose names match none of the pipeline's discovery globs
(`*_multilabel.npz`, `*_labels.tif`, ...), plus `<stem>_manual_classes.json`
listing which IDs belong to which class. Old scripts pointed at the folder see
a normal filament-only annotation; a blob-aware script can merge the two npz
files with `{**load(multilabel), **load(blobs)}` — IDs never collide. The only
shared artifact that shows blobs is the human-preview `_overlay.png`.

## Segmentation scores (Scores tab)

The third tab in the Instances dock scores every instance 0–100 for "does this
annotation sit on real image structure?", designed for inconsistent grey
levels and dense mats:

- intensity is always compared against the smoothed *local* background, so
  illumination gradients cancel out;
- the noise scale comes from the **high-pass residual** (true pixel noise),
  not from full-image statistics that dense filament coverage would inflate;
- bright-vs-dark polarity is **calibrated from the annotation itself** (median
  intensity relationship along all annotated centerlines), so a wrong global
  auto-guess cannot zero every score.

Score composition — **filaments**: 45% profile support (fraction of
perpendicular FWHM profiles with a significant local peak), 30% peak contrast
(median peak height in noise units, noise-maximum bias subtracted), 25% width
plausibility (FWHM consistency along the length + agreement with the painted
width). **Blobs**: 75% interior-vs-surroundings contrast (robust effect size,
either polarity), 25% hole-free solidity.

Rows are sorted worst-first and colour-coded (green ≥ 70, amber 40–69, red
< 40) — review the red rows: they're likely hallucinated, misplaced, or far
wider/narrower than the underlying structure. Hover a row for the per-measure
breakdown; click it to select and centre that instance on the canvas. Scores
recompute automatically when the tab is open (cached per instance, so only
edited instances are re-measured). Advisory only — never saved to disk.

## Statistics panel (`T`)

A closable dock with live annotation statistics (auto-refreshes after each
edit while open):

- counts: filaments, blobs, total filament length, coverage % per class,
  filament crossings (connected overlap regions) and shared-pixel count;
- histograms with means: filament length, filament width (FWHM-based unless
  ribbon width is set to *painted*), filament orientation (axial, 0° =
  horizontal, circular mean), blob equivalent diameter;
- **areal-density heatmap**: a toggleable canvas layer (between the SEM image
  and the instance overlay) showing the local density of annotated pixels
  (filaments + blobs) vs background, viridis-coloured with transparency in
  empty regions; the smoothing radius is adjustable. Enabling it shows a
  colour-scale legend both in the panel and pinned to the canvas corner: the
  scale runs from 0% to the peak **local coverage** (gaussian-weighted
  fraction of annotated pixels). The heatmap stays live even with the panel
  closed.

All measurements are in pixels (multiply by your pixel size for physical
units). Statistics are display-only — nothing extra is written on save.

## What gets saved (`Ctrl+S`)

For a source image `<dir>/<stem>.<ext>`, everything is written to the sibling
folder `<dir>/<stem>_manual/`:

| File | Contents |
| ---- | -------- |
| `<stem>_manual_multilabel.npz` | **Primary format.** CSR-style overlap-aware instance set: `ids` (N), `indptr` (N+1), `indices` (flat row-major pixel indices, all instances concatenated), `shape` = [H, W] |
| `<stem>_manual_labels.tif` | Flat uint16 label image (uint32 if any ID > 65535), 0 = background. A flat image can hold only ONE id per pixel, so pixels shared by crossing filaments must pick a winner — the *label overlap rule* in Save options decides: `longest` = largest-area instance wins (default), `lowest`/`highest` = smallest/largest ID wins, `random` = reproducible random winner, `brightest`/`darkest` = the instance with the higher/lower median grey value in the SEM image wins (brighter filament on top). Only this TIFF (and `_blobs.tif`) is affected; the `.npz` always keeps the full overlap |
| `<stem>_manual_multilabel.tif` + `<stem>_manual_multilabel_ids.json` | One page per instance (pixels valued at the instance's ID) + `{"page_to_id": [...]}` sidecar |
| `<stem>_manual_overlay.png` | SEM image with instances alpha-blended at `id_color(id)`, opacity 0.72 by default (alpha / background-dim / colour-gain adjustable in Save options) |
| `<stem>_manual_instances_color.png` | Per-instance colour field alone, black background; overlap pixels are the average of the owners' colours |
| `<stem>_manual_overlap.png` | 0/255 mask of pixels owned by more than one instance |
| `<stem>_manual_history.csv` | Audit log, columns `step,action,ids_before,id_after,pixels_changed,note` — one row per mutating action (paint/erase/cut/join/smooth/delete, plus undo/redo markers) |
| `<stem>_manual_centerlines.json` | Optional interchange: smoothed per-filament polylines `{"id", "centerline_xy" [(x,y)…], "width_px"}` |
| `<stem>_manual_original.<ext>` | Copy of the source image, so the folder is self-contained for later correction rounds |
| `<stem>_manual_blobs.npz` / `.tif` | Blob instances only (CSR npz + flat labels) — written only when blobs exist, deleted when the last blob is removed |
| `<stem>_manual_classes.json` | `{"filament_ids": [...], "blob_ids": [...]}` |

Instance colours are the pipeline's deterministic function
`id_color(id) = ((id*53)%256, (id*97)%256, (id*193)%256) / 255`, identical
across sessions and tools.

## Tests

```bash
.venv/Scripts/python -m pytest tests -q
```

39 tests cover the `.npz` round-trip through the pipeline's reference loader
verbatim, label/multipage TIFF rules, discovery priorities, naming, smoothing,
FWHM accuracy on synthetic filaments, ridge snapping, bridge geometry, and a
full offscreen GUI cycle (paint → erase → cut → join → smooth → bridge →
undo/redo → save → reopen). `tools/offscreen_check.py` runs a self-contained
end-to-end check without pytest.
