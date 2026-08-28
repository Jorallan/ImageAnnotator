"""Main window: tools, undo/redo, smart assists, file I/O and panel wiring."""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np

from . import io_formats as iof
from . import processing as proc
from .canvas import AnnotatorCanvas, Tool
from .colors import id_color_u8
from .document import Document
from .model import AnnotationModel
from .panels import BridgePanel, ControlsPanel, HistoryPanel, ImagesPanel, InstancePanel
from .ribbon import RibbonBar
from . import scoring
from .scoring import ScorePanel
from .stats import StatsPanel, build_density_rgba, compute_stats
from .stats import axial_angle_deg
from .qt_compat import QAction, Qt, QtCore, QtGui, QtWidgets, QShortcut
from .render import (
    OverlayRenderer,
    display_lut,
    gray_qimage,
    load_grayscale_raw,
    rgba_qimage,
    to_display_u8,
)

UNDO_DEPTH = 50

_UL = "̲"  # combining low line: underlines the preceding character.
# Used instead of Qt "&" mnemonics because (a) Windows hides mnemonic
# underlines until Alt is pressed and (b) forcing them via a Python
# QProxyStyle subclass crashes PyQt5 at interpreter shutdown.


def underline(label: str, letter: str) -> str:
    """Underline the first occurrence of `letter` in `label` (the plain-key
    shortcut); appends '(X̲)' if the letter does not occur."""
    idx = label.lower().find(letter.lower())
    if idx < 0:
        return f"{label} ({letter.upper()}{_UL})"
    return label[: idx + 1] + _UL + label[idx + 1 :]


class MainWindow(QtWidgets.QMainWindow):
    APP_NAME = "PLECTA Annotator Demo"

    def __init__(self):
        super().__init__()
        self.setWindowTitle(self.APP_NAME)
        self.resize(1500, 950)

        # everything per-image lives in Document; the properties below
        # delegate to whichever one is active
        self.documents: list[Document] = []
        self._doc: Document | None = None
        self._doc_index: int = -1

        self._suggestions: list[proc.BridgeSuggestion] = []
        self._bridge_items: list[QtWidgets.QGraphicsLineItem] = []
        self._last_click: tuple[float, float] | None = None
        self._click_cycle = 0

        # ---- widgets ----
        self.canvas = AnnotatorCanvas()
        self.setCentralWidget(self.canvas)
        self.setAcceptDrops(True)
        self.controls = ControlsPanel()
        self.instances_panel = InstancePanel()
        self.history_panel = HistoryPanel()
        self.bridge_panel = BridgePanel()

        self.score_panel = ScorePanel()
        self.right_tabs = QtWidgets.QTabWidget()
        self.right_tabs.addTab(self.instances_panel, "Instances")
        self.right_tabs.addTab(self.bridge_panel, "Bridges")
        self.right_tabs.addTab(self.score_panel, "Scores")
        self.dock_instances = QtWidgets.QDockWidget("Instances")
        self.dock_instances.setObjectName("dock_instances")
        self.dock_instances.setWidget(self.right_tabs)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_instances)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(self.controls)
        scroll.setWidgetResizable(True)
        self.dock_controls = QtWidgets.QDockWidget("Controls")
        self.dock_controls.setObjectName("dock_controls")
        self.dock_controls.setWidget(scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_controls)

        self.dock_history = QtWidgets.QDockWidget("History")
        self.dock_history.setObjectName("dock_history")
        self.dock_history.setWidget(self.history_panel)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_history)
        self.dock_history.setMaximumHeight(220)

        self.stats_panel = StatsPanel()
        stats_scroll = QtWidgets.QScrollArea()
        stats_scroll.setWidget(self.stats_panel)
        stats_scroll.setWidgetResizable(True)
        self.dock_stats = QtWidgets.QDockWidget("Statistics")
        self.dock_stats.setObjectName("dock_stats")
        self.dock_stats.setWidget(stats_scroll)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_stats)
        self.dock_stats.hide()  # opened on demand via the Stats button (T)

        self.images_panel = ImagesPanel()
        self.dock_images = QtWidgets.QDockWidget("Images")
        self.dock_images.setObjectName("dock_images")
        self.dock_images.setWidget(self.images_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_images)
        self.dock_images.setMaximumWidth(190)

        self._build_toolbar()
        self._wire_signals()
        # Controls need 318px of content: any narrower and the dock shows a
        # permanent horizontal scrollbar. Give the instance/score tables the
        # larger share of the column — they are what gets read while working.
        self.resizeDocks([self.dock_controls], [360], Qt.Orientation.Horizontal)
        self.resizeDocks(
            [self.dock_instances, self.dock_controls], [560, 420], Qt.Orientation.Vertical
        )
        # captured before any restore, so "Reset layout" always has a target
        self._default_geometry = self.saveGeometry()
        self._default_state = self.saveState()
        self._restore_layout()
        self.statusBar().showMessage("Open an image (Ctrl+O) or a results folder (Ctrl+Shift+O) to start")

    # ------------------------------------------------------------------
    # window layout persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _settings():
        # offscreen runs are tests and packaging checks: never let them read or
        # write the real user's saved layout
        import os

        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return None
        return QtCore.QSettings("PLECTA", "Annotator")

    def _restore_layout(self) -> None:
        """Reopen with the window size and panel arrangement of last session."""
        try:
            s = self._settings()
            if s is None:
                return
            geom, state = s.value("geometry"), s.value("state")
            if geom is not None:
                self.restoreGeometry(geom)
            if state is not None:
                self.restoreState(state)
        except Exception:  # a stale/corrupt value must never block startup
            traceback.print_exc()

    def _save_layout(self) -> None:
        try:
            s = self._settings()
            if s is None:
                return
            s.setValue("geometry", self.saveGeometry())
            s.setValue("state", self.saveState())
        except Exception:
            traceback.print_exc()

    def reset_layout(self) -> None:
        self.restoreGeometry(self._default_geometry)
        self.restoreState(self._default_state)
        self.dock_stats.hide()
        self.statusBar().showMessage("Window layout reset to defaults")

    # ------------------------------------------------------------------
    # drag & drop
    # ------------------------------------------------------------------

    IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

    def dragEnterEvent(self, ev):
        if any(self._droppable(u) for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def _droppable(self, url) -> bool:
        if not url.isLocalFile():
            return False
        p = Path(url.toLocalFile())
        return p.is_dir() or p.suffix.lower() in self.IMAGE_SUFFIXES

    def dropEvent(self, ev):
        paths = [Path(u.toLocalFile()) for u in ev.mimeData().urls() if self._droppable(u)]
        if not paths:
            return
        ev.acceptProposedAction()
        for p in paths:
            self.open_folder(p) if p.is_dir() else self.open_image(p)

    # ------------------------------------------------------------------
    # active-document delegation (self.<name> -> self._doc.<field>)
    # ------------------------------------------------------------------

    def _mk(field, default):  # noqa: N805 — descriptor factory, not a method
        def fget(self):
            if self._doc is not None:
                return getattr(self._doc, field)
            return default() if isinstance(default, type) else default

        def fset(self, value):
            if self._doc is not None:
                setattr(self._doc, field, value)

        return property(fget, fset)

    image = _mk("image", None)
    raw_image = _mk("raw_image", None)
    display_u8 = _mk("display_u8", None)
    background = _mk("background", None)
    auto_polarity = _mk("auto_polarity", 1)
    snapper = _mk("snapper", None)
    model = _mk("model", None)
    renderer = _mk("renderer", None)
    session = _mk("session", None)
    history = _mk("history", list)
    _undo = _mk("undo", list)
    _redo = _mk("redo", list)
    _skel_cache = _mk("skel_cache", dict)
    _stats_cache = _mk("stats_cache", dict)
    _score_cache = _mk("score_cache", dict)
    _noise = _mk("noise", 1.0)
    _consensus_pol = _mk("consensus_pol", None)
    _was_cropped = _mk("was_cropped", False)
    _dirty = _mk("dirty", False)

    del _mk

    @property
    def selected(self) -> set:
        return self._doc.selected if self._doc is not None else set()

    @selected.setter
    def selected(self, value: set):
        if self._doc is not None:
            self._doc.selected = set(value)

    @property
    def hidden(self) -> set:
        return self._doc.hidden if self._doc is not None else set()

    @hidden.setter
    def hidden(self, value: set):
        if self._doc is not None:
            self._doc.hidden = set(value)

    # ------------------------------------------------------------------
    # UI assembly
    # ------------------------------------------------------------------

    def _build_toolbar(self):
        def act(text, slot, shortcut=None, checkable=False, tip=None):
            a = QAction(text, self)
            if shortcut:
                keys = shortcut if isinstance(shortcut, (list, tuple)) else [shortcut]
                a.setShortcuts([QtGui.QKeySequence(k) for k in keys])
                shortcut_tip = "/".join(keys)
            else:
                shortcut_tip = None
            a.triggered.connect(slot)
            a.setCheckable(checkable)
            if tip:
                a.setToolTip(tip + (f"  [{shortcut_tip}]" if shortcut_tip else ""))
            self.addAction(a)  # window-level, so shortcuts work from the ribbon
            return a

        act_open = act("Open image", self.open_image_dialog, "Ctrl+O")
        act_folder = act("Open folder", self.open_folder_dialog, "Ctrl+Shift+O",
                         tip="Auto-discover labels/background in a results folder (correction mode)")
        self.act_save = act("Save", self.save_all, "Ctrl+S", tip="Save the current image's annotation")
        act_save_all = act("Save all", self.save_all_documents, "Ctrl+Alt+S",
                           tip="Save every open image with unsaved changes")

        self.tool_group = QtGui.QActionGroup(self) if hasattr(QtGui, "QActionGroup") else QtWidgets.QActionGroup(self)
        self.tool_actions: dict[Tool, QAction] = {}
        # the underlined letter is the (primary) plain-key shortcut
        for tool, label, key, keys in [
            (Tool.PAINT, "Paint", "P", ["P", "B"]),  # B kept for muscle memory
            (Tool.LINE, "Line", "L", ["L"]),
            (Tool.PATH, "Path", "A", ["A"]),
            (Tool.ERASE, "Erase", "E", ["E"]),
            (Tool.CUT, "Cut", "C", ["C"]),
            (Tool.SELECT, "Select", "S", ["S"]),
            (Tool.CROP, "Crop", "K", ["K"]),
        ]:
            a = act(underline(label, key), lambda _=False, t=tool: self.set_tool(t), keys,
                    checkable=True, tip=f"{label} tool")
            self.tool_group.addAction(a)
            self.tool_actions[tool] = a
        self.tool_actions[Tool.PAINT].setChecked(True)
        self.act_blob_mode = act(
            underline("Blob mode", "V"), self._on_blob_mode, "V", checkable=True,
            tip="New paint strokes create BLOB instances (area-like regions) instead of "
                "filaments. Blobs skip ribbon smoothing and ridge snapping, and are saved "
                "to separate _blobs files that old pipeline scripts never see.",
        )
        act_rasterize = act("Rasterize", self.canvas.finish_path,
                            tip="Render the open Path as an instance at the measured width "
                                "(same as Enter / double-click)")
        act_autocrop = act("Auto-crop", self.auto_crop_banner,
                           tip="Detect the SEM info banner / scale bar strip at the bottom and crop it off")

        act_undo = act("Undo", self.undo, "Ctrl+Z")
        act_redo = act("Redo", self.redo, "Ctrl+Y")
        act_smooth = act(underline("Smooth", "M"), self.smooth_selected, "M",
                         tip="Skeletonise + spline-smooth the selected instance(s) and re-render as a clean ribbon")
        act_join = act(underline("Join", "J"), self.join_selected, "J",
                       tip="Merge selected instances into the lowest ID")
        act_delete = act("Delete", self.delete_selected, "Del")
        act_class = act("Convert class", self.toggle_selected_class,
                        tip="Toggle selected instance(s) between filament and blob")
        act_bridges = act(underline("Bridges", "G"), self.refresh_bridges, "G",
                          tip="Suggest gap bridges between nearby collinear endpoints")
        act_stats = act(underline("Stats", "T"), self.toggle_stats, "T",
                        tip="Open/close the statistics panel (counts, length/width/orientation "
                            "distributions, crossings, areal-density heatmap)")
        act_scores = act("Score all", self.refresh_scores,
                         tip="Compute segmentation-quality scores for every instance (Scores tab)")
        act_fit = act(underline("Fit", "F"), self.canvas.fit_view, "F")
        act_11 = act("1:1", self.canvas.zoom_reset, "1")
        self.act_overlay = act("Overlay", self._toggle_overlay, "H", checkable=True,
                               tip="Show/hide the instance overlay")
        self.act_overlay.setChecked(True)

        # ---- ribbon assembly ----
        self.ribbon = RibbonBar()
        wordmark = QtWidgets.QLabel(f"  {self.APP_NAME}  ")
        wordmark.setStyleSheet("font-weight: 600; color: palette(mid);")
        self.ribbon.setCornerWidget(wordmark, Qt.Corner.TopRightCorner)
        home = self.ribbon.add_ribbon_tab("Home")
        self.ribbon.add_group(home, "File", [act_open, act_folder, self.act_save, act_save_all])
        self.ribbon.add_group(home, "History", [act_undo, act_redo])
        self.ribbon.add_group(home, "Image", [act_autocrop])
        self.ribbon.finish_tab(home)

        annotate = self.ribbon.add_ribbon_tab("Annotate")
        self.ribbon.add_group(
            annotate, "Tools", [self.tool_actions[t] for t in (
                Tool.PAINT, Tool.LINE, Tool.PATH, Tool.ERASE, Tool.CUT, Tool.SELECT, Tool.CROP
            )]
        )
        self.ribbon.add_group(annotate, "Mode", [self.act_blob_mode, act_rasterize])
        self.ribbon.add_group(annotate, "Instance", [act_smooth, act_join, act_delete, act_class])
        self.ribbon.add_group(annotate, "Assists", [act_bridges])
        self.ribbon.finish_tab(annotate)

        analyze = self.ribbon.add_ribbon_tab("Analyze")
        self.ribbon.add_group(analyze, "Statistics", [act_stats])
        self.ribbon.add_group(analyze, "Quality", [act_scores])
        self.ribbon.finish_tab(analyze)

        view = self.ribbon.add_ribbon_tab("View")
        self.ribbon.add_group(view, "Zoom", [act_fit, act_11])
        self.ribbon.add_group(view, "Layers", [self.act_overlay])
        # without these a closed dock could not be brought back
        panel_acts = []
        for dock, label in (
            (self.dock_images, "Images"),
            (self.dock_instances, "Instances"),
            (self.dock_controls, "Controls"),
            (self.dock_history, "History"),
            (self.dock_stats, "Statistics"),
        ):
            a = dock.toggleViewAction()
            a.setText(label)
            a.setToolTip(f"Show/hide the {label} panel")
            panel_acts.append(a)
        self.ribbon.add_group(view, "Panels", panel_acts)
        act_reset_layout = act("Reset layout", self.reset_layout,
                               tip="Restore the default window size and panel arrangement")
        self.ribbon.add_group(view, "Window", [act_reset_layout])
        self.ribbon.finish_tab(view)

        self.ribbon.setCurrentIndex(1)  # Annotate is the working tab
        self.setMenuWidget(self.ribbon)

        # extra shortcuts without toolbar buttons
        QShortcut(QtGui.QKeySequence("Ctrl+Shift+Z"), self, activated=self.redo)
        QShortcut(QtGui.QKeySequence("["), self, activated=lambda: self.canvas.set_brush_radius(self.canvas.brush_radius / 1.2))
        QShortcut(QtGui.QKeySequence("]"), self, activated=lambda: self.canvas.set_brush_radius(self.canvas.brush_radius * 1.2))
        QShortcut(QtGui.QKeySequence("R"), self, activated=lambda: self.controls.ridge_snap.toggle())
        QShortcut(QtGui.QKeySequence("Escape"), self, activated=self._clear_selection)

    def _wire_signals(self):
        c = self.controls
        self.canvas.strokeFinished.connect(self.on_stroke)
        self.canvas.selectClicked.connect(self.on_select_click)
        self.canvas.cropSelected.connect(self.on_crop_selected)
        self.canvas.cursorMoved.connect(self.on_cursor_moved)
        self.canvas.brushRadiusChanged.connect(lambda r: c.brush_radius.set_value(r))
        self.canvas.pending_color_fn = self._pending_color

        c.brush_radius.valueChanged.connect(lambda v: setattr(self.canvas, "brush_radius", v))
        c.overlay_opacity.valueChanged.connect(self.canvas.set_overlay_opacity)
        for w in (c.brightness, c.contrast, c.gamma):
            w.valueChanged.connect(lambda _v: self._refresh_background())
        c.ridge_snap.toggled.connect(lambda _on: self._update_snap_fn())
        c.otsu_enabled.toggled.connect(lambda _on: self._update_snap_fn())
        c.snap_strength.valueChanged.connect(lambda _v: self._update_snap_fn())
        c.polarity.currentTextChanged.connect(lambda _t: self._on_polarity_changed())
        c.show_blobs.toggled.connect(lambda _on: self._refresh_overlay())
        c.show_filaments.toggled.connect(lambda _on: self._refresh_overlay())
        c.width_method.currentIndexChanged.connect(lambda _i: self._stats_cache.clear())

        self.stats_panel.refreshRequested.connect(self.refresh_stats)
        self.stats_panel.heatmapToggled.connect(self._on_heatmap_toggled)
        self.stats_panel.heatmapSigmaChanged.connect(lambda _v: self._update_heatmap())

        self.score_panel.scoreRequested.connect(self.refresh_scores)
        self.score_panel.instanceClicked.connect(self._on_score_row_clicked)
        self.right_tabs.currentChanged.connect(self._on_right_tab_changed)

        self.instances_panel.selectionChanged.connect(self.on_panel_selection)
        self.instances_panel.visibilityChanged.connect(self.on_visibility_changed)
        self.instances_panel.deleteRequested.connect(lambda cid: self.delete_instances([cid]))
        self.instances_panel.classToggleRequested.connect(self.toggle_selected_class)
        self.instances_panel.connect_item_changed()

        self.bridge_panel.refreshRequested.connect(self.refresh_bridges)
        self.bridge_panel.acceptRequested.connect(self.accept_bridge)
        self.bridge_panel.hoveredChanged.connect(self._highlight_bridge)

        self.images_panel.openRequested.connect(self.open_image_dialog)
        self.images_panel.docSelected.connect(self.switch_document)
        self.images_panel.docCloseRequested.connect(self.close_document)

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------

    def open_image_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Open SEM image(s)", "", "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        for path in paths:
            self.open_image(Path(path))

    def open_folder_dialog(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Open results folder")
        if path:
            self.open_folder(Path(path))

    def open_image(self, path: Path):
        path = Path(path)
        for i, doc in enumerate(self.documents):  # already open -> just switch
            if doc.source_path is not None and doc.source_path == path:
                self.switch_document(i)
                return
        try:
            raw = load_grayscale_raw(path)
            image = raw.astype(np.float32)
        except Exception as e:
            self._error(f"Could not load {path}:\n{e}")
            return
        session = iof.SaveSession.for_image(path)
        instances: dict[int, np.ndarray] = {}
        history: list[iof.HistoryEntry] = []
        # resume an earlier annotation of this image if present
        blob_ids: set[int] = set()
        if session.out_dir.is_dir():
            found = iof.discover_inputs(session.out_dir)
            instances, blob_ids, shape, note = self._load_annotation(found, image.shape)
            if instances and tuple(shape) != image.shape:
                self._error(
                    f"Existing annotation in {session.out_dir.name} has shape {shape}, "
                    f"image is {image.shape} — it was probably annotated on a cropped "
                    f"version. Use 'Open folder' on {session.out_dir} to resume it. "
                    f"Starting blank here."
                )
                instances, blob_ids = {}, set()
            elif instances:
                if found.history_csv:
                    history = iof.load_history_csv(found.history_csv)
                self.statusBar().showMessage(f"Resumed existing annotation: {note}")
        self._init_document(image, raw, instances, session, history, blob_ids,
                            source_path=path)

    def open_folder(self, folder: Path):
        found = iof.discover_inputs(folder)
        if found.label_tif is None and found.multilabel_npz is None:
            self._error(f"No label image or multilabel npz found in {folder}")
            return
        raw = None
        if found.background is not None:
            try:
                raw = load_grayscale_raw(found.background)
            except Exception:
                raw = None
        instances, blob_ids, shape, note = self._load_annotation(found, raw.shape if raw is not None else None)
        if shape is None:
            self._error(f"Could not load annotation from {folder}")
            return
        if raw is None or raw.shape != tuple(shape):
            if raw is not None:
                self._error(
                    f"Background {found.background.name} shape {raw.shape} does not match "
                    f"labels {shape}; showing black background."
                )
            raw = np.zeros(shape, dtype=np.uint8)
        image = raw.astype(np.float32)
        base_stem = found.base_stem or folder.name
        session = iof.SaveSession.for_folder(folder, base_stem, found.background)
        history = iof.load_history_csv(found.history_csv) if found.history_csv else []
        self._init_document(image, raw, instances, session, history, blob_ids,
                            source_path=found.background)
        self.statusBar().showMessage(f"Loaded {note} — saving to {session.out_dir}")

    def _load_annotation(self, found: iof.DiscoveredInputs, image_shape):
        """Prefer overlap-aware formats; fall back to the flat label TIFF.
        Blob instances load from their companion _blobs file into the same
        ID space. Returns (instances, blob_ids, shape, note)."""
        inst: dict[int, np.ndarray] = {}
        shape = None
        note = "blank annotation"
        try:
            if found.multilabel_npz is not None:
                inst, shape = iof.load_multilabel_npz(found.multilabel_npz)
                note = found.multilabel_npz.name
            elif found.multilabel_tif is not None:
                inst, shape = iof.load_multilabel_tif(found.multilabel_tif, found.multilabel_ids_json)
                note = found.multilabel_tif.name
            elif found.label_tif is not None:
                inst, shape = iof.load_labels_tif(found.label_tif)
                note = found.label_tif.name
        except Exception:
            traceback.print_exc()
            inst, shape = {}, None

        blob_ids: set[int] = set()
        try:
            blobs = None
            if found.blobs_npz is not None:
                blobs, bshape = iof.load_multilabel_npz(found.blobs_npz)
            elif found.blobs_tif is not None:
                blobs, bshape = iof.load_labels_tif(found.blobs_tif)
            if blobs and (shape is None or tuple(bshape) == tuple(shape)):
                shape = shape or bshape
                nid = max(inst, default=0) + 1
                for cid in sorted(blobs):
                    if cid in inst:  # shouldn't happen (shared counter); be safe
                        while nid in inst or nid in blobs:
                            nid += 1
                        inst[nid], blob_ids = blobs[cid], blob_ids | {nid}
                        nid += 1
                    else:
                        inst[cid] = blobs[cid]
                        blob_ids.add(cid)
                note += f" + {len(blobs)} blob(s)"
        except Exception:
            traceback.print_exc()

        return inst, blob_ids, (shape if shape is not None else image_shape), note

    def _init_document(self, image, raw, instances, session, history, blob_ids=None,
                       source_path: Path | None = None):
        doc = Document.create(
            image, raw, instances, session, history, blob_ids, source_path=source_path
        )
        self.documents.append(doc)
        self._set_active(len(self.documents) - 1, fit=True)

    # ------------------------------------------------------------------
    # multi-document handling (Images panel)
    # ------------------------------------------------------------------

    def _set_active(self, index: int, fit: bool = False):
        self._doc = self.documents[index]
        self._doc_index = index
        self._last_click = None
        self._clear_bridges()
        self._refresh_background()
        self._refresh_overlay()
        self._refresh_panel()
        self.history_panel.set_entries(self.history)
        self._update_snap_fn()
        self._update_heatmap()
        if self.dock_stats.isVisible():
            self.refresh_stats()
        if self.right_tabs.currentWidget() is self.score_panel:
            self.refresh_scores()
        if not fit and self._doc.view_transform is not None:
            self.canvas.setTransform(self._doc.view_transform)
        else:
            self.canvas.fit_view()
        ses = self._doc.session
        self.setWindowTitle(
            f"{self.APP_NAME} — {ses.base_stem}  →  {ses.out_dir.name}/"
        )
        self.images_panel.refresh(self.documents, self._doc_index)

    def switch_document(self, index: int):
        if not (0 <= index < len(self.documents)) or index == self._doc_index:
            return
        if self._doc is not None:
            self._doc.view_transform = self.canvas.transform()
        self._set_active(index)

    def close_document(self, index: int):
        if not (0 <= index < len(self.documents)):
            return
        doc = self.documents[index]
        if doc.dirty:
            ret = QtWidgets.QMessageBox.question(
                self,
                "Unsaved changes",
                f"'{doc.name}' has unsaved changes. Save before closing?",
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if ret == QtWidgets.QMessageBox.StandardButton.Cancel:
                return
            if ret == QtWidgets.QMessageBox.StandardButton.Save:
                cur = self._doc_index
                self.switch_document(index)
                self.save_all()
                self.switch_document(cur)
        self.documents.pop(index)
        if not self.documents:
            self._doc = None
            self._doc_index = -1
            self.canvas.clear_content()
            self.history_panel.set_entries([])
            self._refresh_panel_empty()
            self.images_panel.refresh([], -1)
            self.setWindowTitle(self.APP_NAME)
            return
        self._doc = None  # force reactivation
        self._set_active(min(index, len(self.documents) - 1))

    def _refresh_panel_empty(self):
        self.instances_panel.refresh([], set(), set())
        self.score_panel.set_scores([])
        self.canvas.set_overlay(QtGui.QImage())

    def save_all_documents(self):
        cur = self._doc_index
        for i, doc in enumerate(self.documents):
            if doc.dirty:
                self.switch_document(i)
                self.save_all()
        if cur >= 0:
            self.switch_document(cur)

    # ------------------------------------------------------------------
    # settings helpers
    # ------------------------------------------------------------------

    def _polarity(self) -> int:
        text = self.controls.polarity.currentText()
        if text == "bright":
            return 1
        if text == "dark":
            return -1
        return self.auto_polarity

    def _scoring_polarity(self) -> int:
        """Polarity for measurement/snapping/scoring: manual choice wins;
        otherwise the consensus from existing annotations (robust on dense
        mats, where the global auto-guess can flip); else the auto guess."""
        if self.controls.polarity.currentText() != "auto":
            return self._polarity()
        if self._consensus_pol is not None:
            return self._consensus_pol
        return self.auto_polarity

    def _ensure_consensus_polarity(self) -> None:
        """Compute consensus polarity from cached centerlines if not known."""
        if (
            self._consensus_pol is not None
            or self.model is None
            or not self.model.instances
        ):
            return
        fil_ids = [c for c in self.model.ids() if not self.model.is_blob(c)][:20]
        paths = [self._centerline(c) for c in fil_ids]
        if any(p is not None for p in paths):
            self._consensus_pol = scoring.consensus_polarity(
                self.image, self.background, paths, fallback=self.auto_polarity
            )

    def _on_polarity_changed(self):
        if self.snapper is not None:
            self.snapper.polarity = self._polarity()
        # measured widths and scores are polarity-dependent
        self._stats_cache.clear()
        self._score_cache.clear()

    def _on_blob_mode(self):
        self._update_snap_fn()
        if self.act_blob_mode.isChecked():
            self.set_tool(Tool.PAINT)
            self.statusBar().showMessage(
                "Blob mode: strokes create blob instances (no ribbon smoothing / ridge snap)"
            )

    def _snap_stroke_begin(self):
        """Reset ridge tracking and refresh polarity at each stroke start."""
        if self.snapper is None:
            return
        self._ensure_consensus_polarity()
        self.snapper.polarity = self._scoring_polarity()
        self.snapper.begin_stroke()

    def _update_snap_fn(self):
        if (
            self.controls.ridge_snap.isChecked()
            and self.snapper is not None
            and not self.act_blob_mode.isChecked()  # snapping is a filament assist
            and not self.controls.otsu_enabled.isChecked()  # Otsu defines the shape
        ):
            self.canvas.snap_fn = lambda p, d: self.snapper.snap(
                p,
                d,
                radius=max(self.canvas.brush_radius * 1.5, 5.0),
                strength=self.controls.snap_strength.value(),
                width_hint=self.canvas.brush_radius * 2.0,
            )
            self.canvas.snap_begin_fn = self._snap_stroke_begin
        else:
            self.canvas.snap_fn = None
            self.canvas.snap_begin_fn = None

    def _pending_color(self) -> QtGui.QColor:
        cid = None
        if not self.controls.auto_increment.isChecked() and len(self.selected) == 1:
            cid = next(iter(self.selected))
        elif self.model is not None:
            cid = self.model.next_id
        return QtGui.QColor(*id_color_u8(cid)) if cid else QtGui.QColor(255, 255, 255)

    def set_tool(self, tool: Tool):
        self.canvas.set_tool(tool)
        self.tool_actions[tool].setChecked(True)
        if tool == Tool.PATH:
            self.statusBar().showMessage(
                "Path: click to place vertices — Enter/double-click rasterizes at the "
                "measured width, Backspace removes the last vertex, Esc cancels."
            )
        elif tool == Tool.LINE:
            self.statusBar().showMessage("Line: drag from start to end; release to place.")
        if tool == Tool.CROP:
            self.statusBar().showMessage(
                "Crop: drag a rectangle over the region to KEEP (Esc cancels). "
                "Use Auto-crop to remove a bottom info banner automatically."
            )

    def _toggle_overlay(self):
        self.canvas.set_overlay_visible(self.act_overlay.isChecked())

    def _clear_selection(self):
        self.selected = set()
        self._refresh_overlay()
        self._refresh_panel()

    # ------------------------------------------------------------------
    # refresh
    # ------------------------------------------------------------------

    def _refresh_background(self):
        if self.display_u8 is None:
            return
        c = self.controls
        lut = display_lut(c.brightness.value(), c.contrast.value(), c.gamma.value())
        self.canvas.set_background(gray_qimage(lut[self.display_u8]))

    def _effective_hidden(self) -> set[int]:
        hidden = set(self.hidden)
        if not self.controls.show_blobs.isChecked():
            hidden |= self.model.blob_ids
        if not self.controls.show_filaments.isChecked():
            hidden |= set(self.model.instances) - self.model.blob_ids
        return hidden

    def _refresh_overlay(self):
        if self.model is None:
            return
        hidden = self._effective_hidden()
        rgba = self.renderer.recompute(self.model, hidden, self.selected)
        self.canvas.set_overlay(rgba_qimage(rgba))
        sel = self.renderer.selection_rgba(self.model, hidden, self.selected)
        self.canvas.set_selection_overlay(None if sel is None else rgba_qimage(sel))

    def _refresh_panel(self):
        if self.model is None:
            return
        ids_areas = [
            (cid, self.model.area(cid), self.model.class_name(cid))
            for cid in self.model.ids()
        ]
        self.instances_panel.refresh(ids_areas, self.selected, self.hidden)
        self.score_panel.highlight_instance(min(self.selected) if self.selected else None)
        self._update_width_label()

    def _after_mutation(self, changed_ids):
        for cid in changed_ids:
            self._skel_cache.pop(cid, None)
            self._stats_cache.pop(cid, None)
            self._score_cache.pop(cid, None)
        self._clear_bridges()
        if not self._dirty:  # first change: show the dirty badge in Images
            self._dirty = True
            self.images_panel.refresh(self.documents, self._doc_index)
        self._dirty = True
        self._refresh_overlay()
        self._refresh_panel()
        if self.dock_stats.isVisible():
            self.refresh_stats()
        elif self.stats_panel.heatmap.isChecked():  # heatmap stays live even if
            self._update_heatmap()  # the stats dock itself is closed
        if self.right_tabs.currentWidget() is self.score_panel:
            self.refresh_scores()

    # ------------------------------------------------------------------
    # undo / redo / history
    # ------------------------------------------------------------------

    def _push_undo(self):
        self._undo.append(self.model.snapshot())
        if len(self._undo) > UNDO_DEPTH:
            self._undo.pop(0)
        self._redo.clear()

    def _log(self, action, ids_before=(), id_after=None, pixels_changed=0, note=""):
        step = (self.history[-1].step + 1) if self.history else 1
        entry = iof.HistoryEntry(step, action, sorted(ids_before), id_after, int(pixels_changed), note)
        self.history.append(entry)
        self.history_panel.append_entry(entry)

    def _step_history(self, take: list, put: list, action: str) -> None:
        """Move one snapshot between the undo and redo stacks."""
        if not take or self.model is None:
            return
        put.append(self.model.snapshot())
        self.model.restore(take.pop())
        self._sanitise_viewstate()
        self._doc.clear_caches()  # a restored frame invalidates every measurement
        self._log(action)
        self._after_mutation(())

    def undo(self):
        self._step_history(self._undo, self._redo, "undo")

    def redo(self):
        self._step_history(self._redo, self._undo, "redo")

    def _sanitise_viewstate(self):
        live = set(self.model.instances)
        self.selected &= live
        self.hidden &= live

    # ------------------------------------------------------------------
    # centerline / width helpers
    # ------------------------------------------------------------------

    def _centerline(self, cid: int) -> np.ndarray | None:
        """Cached skeleton main path of an instance (full-image rc coords)."""
        if cid in self._skel_cache:
            return self._skel_cache[cid]
        path = None
        try:
            mask, (r0, c0) = self.model.crop_mask(cid, pad=2)
            p = proc.skeleton_main_path(mask)
            if p is not None and len(p) >= 2:
                path = p + np.array([r0, c0], dtype=np.float64)
        except Exception:
            traceback.print_exc()
        self._skel_cache[cid] = path
        return path

    def _width_method(self) -> str:
        return self.controls.width_method.currentData()

    def _ribbon_from_smoothed(self, smoothed: np.ndarray, area: int):
        """(flat_indices, median_width, method) for an already-smoothed
        centerline: optional auto-centering onto the measured ridge crest,
        then radii per the selected width method.

        'dynamic': locally varying width from the FWHM profile (despiked,
        interpolated across crossings, smoothed; 'width smoothing' blends it
        toward the median). 'consistent': one width per instance (FWHM
        median). 'painted': area/length, image ignored. The FWHM methods fall
        back to painted when the image gives no signal."""
        method = self._width_method()
        fallback_w = proc.width_from_area(area, smoothed)
        prof = None
        if method != "painted" and self.image is not None:
            hw = float(np.clip(1.8 * fallback_w + 4.0, 12.0, 48.0))
            prof = proc.measure_widths_fwhm(
                self.image, self.background, smoothed,
                polarity=self._scoring_polarity(), noise=self._noise,
                profile_halfwidth=hw,
            )
            if self.controls.auto_center.isChecked():
                # slight corrections only — never enough to wander onto a
                # neighbouring filament, whatever the brush size
                max_shift = float(np.clip(0.75 * fallback_w, 3.0, 8.0))
                recentered = proc.recenter_path(smoothed, prof, max_shift=max_shift)
                if recentered is not None:
                    # re-fit the spline AFTER recentering, so any residual
                    # wiggle in the measured offsets can never survive into
                    # the final centerline (the "snaky centerline" fix)
                    smoothed = proc.smooth_path(
                        recentered, strength=self.controls.smooth_strength.value()
                    )
        dense = proc.densify_polyline(smoothed, spacing=0.75)

        if prof is not None:
            good = np.isfinite(prof.width)
            if good.sum() >= max(3, 0.25 * prof.width.size):
                if method == "dynamic":
                    got = proc.dynamic_radii(
                        prof, dense, uniformity=self.controls.width_smooth.value()
                    )
                    if got is not None:
                        radii, med = got
                        flat = proc.stroke_to_flat(
                            dense, np.maximum(radii, 0.75), self.model.shape
                        )
                        return flat, float(med), "fwhm-dyn"
                med = max(float(np.median(prof.width[good])), 1.0)
                flat = proc.stroke_to_flat(dense, max(med / 2.0, 0.75), self.model.shape)
                return flat, med, "fwhm"
        flat = proc.stroke_to_flat(dense, max(fallback_w / 2.0, 0.75), self.model.shape)
        return flat, float(fallback_w), "area"

    def _render_smooth_ribbon(self, centerline: np.ndarray, area: int):
        """(flat_indices, median_width, method) for a raw centerline."""
        smoothed = proc.smooth_path(centerline, strength=self.controls.smooth_strength.value())
        return self._ribbon_from_smoothed(smoothed, area)

    def _update_width_label(self):
        lbl = self.controls.width_label
        if self.model is None or len(self.selected) != 1:
            lbl.setText("width: — (select one instance)")
            return
        cid = next(iter(self.selected))
        if cid not in self.model.instances:
            lbl.setText("width: —")
            return
        if self.model.is_blob(cid):
            area = self.model.area(cid)
            eq_d = 2.0 * np.sqrt(area / np.pi)
            lbl.setText(f"#{cid} (blob): area {area}px², eq. diameter {eq_d:.1f}px")
            return
        path = self._centerline(cid)
        if path is None:
            lbl.setText(f"width #{cid}: n/a (too small)")
            return
        area = self.model.area(cid)
        if self._width_method() != "painted":
            painted_w = proc.width_from_area(area, path)
            prof = proc.measure_widths_fwhm(
                self.image, self.background, path,
                polarity=self._scoring_polarity(), noise=self._noise,
                profile_halfwidth=float(np.clip(1.8 * painted_w + 4.0, 12.0, 48.0)),
            )
            txt = f"#{cid}: {prof.summary()};  area/len {painted_w:.2f}px"
            good = np.isfinite(prof.width)
            if good.any():
                pairs = [f"{a:.0f}:{w:.1f}" for a, w in zip(prof.arclength[good], prof.width[good])]
                lbl.setToolTip("width vs arclength (px)\n" + "  ".join(pairs))
        else:
            txt = f"#{cid}: width (area/len) {proc.width_from_area(area, path):.2f}px, length {proc.path_length(path):.0f}px"
        lbl.setText(txt)

    # ------------------------------------------------------------------
    # stroke handling (paint / erase / cut)
    # ------------------------------------------------------------------

    def on_stroke(self, points_rc: np.ndarray, tool: Tool):
        if self.model is None or len(points_rc) == 0:
            return
        try:
            if tool == Tool.PAINT:
                self._finish_paint(points_rc)
            elif tool in (Tool.LINE, Tool.PATH):
                # vertices -> dense polyline so the full width/smooth pipeline applies
                self._finish_paint(proc.densify_polyline(points_rc, spacing=2.0))
            elif tool == Tool.ERASE:
                self._finish_erase(points_rc, split=False)
            elif tool == Tool.CUT:
                self._finish_erase(points_rc, split=True)
        except Exception as e:
            # the packaged app is built --windowed, so there is no console to
            # read: the message itself has to carry the reason
            traceback.print_exc()
            self.statusBar().showMessage(
                f"{tool.value} failed: {type(e).__name__}: {e} — the annotation is unchanged"
            )

    def _finish_paint(self, points: np.ndarray):
        radius = self.canvas.brush_radius
        target = None
        # auto-increment OFF: keep building the current (selected) instance
        if not self.controls.auto_increment.isChecked() and len(self.selected) == 1:
            target = next(iter(self.selected))

        # extending an instance keeps its class; new strokes follow blob mode
        blob = (
            self.model.is_blob(target)
            if target is not None
            else self.act_blob_mode.isChecked()
        )

        note = ""
        if self.controls.otsu_enabled.isChecked():
            # Auto-segment: snap the scribble onto the structure underneath
            raw_flat = proc.stroke_to_flat(points, radius, self.model.shape)
            flat = proc.otsu_segment_stroke(
                self.image,
                raw_flat,
                polarity=self._scoring_polarity(),
                smooth=self.controls.otsu_smooth.isChecked(),
                kernel_size=int(round(self.controls.otsu_kernel.value())),
                force_connectivity=self.controls.otsu_connectivity.isChecked(),
                background=self.background,  # illumination-independent level
            )
            if flat.size == 0:
                flat = raw_flat
                note = "otsu=empty"
            else:
                note = "otsu=1"
            if blob:
                note += ";class=blob"
        elif blob:  # blobs are areas — no centerline smoothing
            flat = proc.stroke_to_flat(points, radius, self.model.shape)
            note = "class=blob"
        elif self.controls.auto_smooth.isChecked() and len(points) >= 4:
            raw_flat = proc.stroke_to_flat(points, radius, self.model.shape)
            smoothed = proc.smooth_path(points, strength=self.controls.smooth_strength.value())
            flat, med, method = self._ribbon_from_smoothed(smoothed, area=raw_flat.size)
            note = f"smoothed=1;width={med:.2f};wmethod={method}"
        else:
            flat = proc.stroke_to_flat(points, radius, self.model.shape)
            note = "smoothed=0"
        if flat.size == 0:
            return

        self._push_undo()
        if target is None:
            cid, n = self.model.create_instance(flat, blob=blob)
            self._log("paint", (), cid, n, note)
            self.selected = {cid}
        else:
            n = self.model.add_pixels(target, flat)
            self._log("paint", (target,), target, n, note + ";extended=1")
        self._after_mutation((target,) if target is not None else ())
        self.statusBar().showMessage(f"paint → #{target if target is not None else cid}  ({note})")

    def _finish_erase(self, points: np.ndarray, split: bool):
        flat = proc.stroke_to_flat(points, self.canvas.brush_radius, self.model.shape)
        if flat.size == 0:
            return
        active_only = self.controls.erase_active_only.isChecked() and self.selected
        targets = sorted(self.selected) if active_only else self.model.ids()

        affected: list[int] = []
        removed = 0
        snap = self.model.snapshot()  # only pushed if something changes
        for cid in targets:
            if cid not in self.model.instances:
                continue
            inter = np.intersect1d(self.model.instances[cid], flat, assume_unique=True)
            if inter.size == 0:
                continue
            if not affected:
                self._undo.append(snap)
                if len(self._undo) > UNDO_DEPTH:
                    self._undo.pop(0)
                self._redo.clear()
            affected.append(cid)
            removed += self.model.remove_pixels(cid, inter)
        if not affected:
            return

        note = "active_only=1" if active_only else ""
        new_ids: list[int] = []
        if split:
            for cid in affected:
                if cid in self.model.instances:
                    new_ids.extend(self.model.split_components(cid))
            if new_ids:
                note = (note + ";" if note else "") + "new_ids=" + ";".join(map(str, new_ids))
        action = "cut" if split else "erase"
        self._log(action, affected, None, removed, note)
        self._after_mutation(affected)
        msg = f"{action}: {removed}px from #{';#'.join(map(str, affected))}"
        if new_ids:
            msg += f" → new {', '.join('#' + str(i) for i in new_ids)}"
        self.statusBar().showMessage(msg)

    # ------------------------------------------------------------------
    # selection
    # ------------------------------------------------------------------

    def on_select_click(self, row: float, col: float, modifiers):
        if self.model is None:
            return
        r, c = int(round(row)), int(round(col))
        owners = self.model.owners_near(r, c, radius=3)
        additive = bool(modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        if not owners:
            if not additive:
                self._clear_selection()
            return
        # repeated clicks at the same spot cycle through overlapping owners
        if self._last_click and abs(self._last_click[0] - row) < 3 and abs(self._last_click[1] - col) < 3:
            self._click_cycle += 1
        else:
            self._click_cycle = 0
        self._last_click = (row, col)
        pick = owners[self._click_cycle % len(owners)]
        if additive:
            self.selected.symmetric_difference_update({pick})
        else:
            self.selected = {pick}
        self._refresh_overlay()
        self._refresh_panel()
        picked = ", ".join(f"#{i} ({self.model.class_name(i)})" for i in sorted(self.selected))
        self.statusBar().showMessage(
            f"selected {picked or 'nothing'}"
            + (f"  (pixel owners: {owners})" if len(owners) > 1 else "")
        )

    def on_panel_selection(self, sel: set):
        self.selected = set(sel)
        self._refresh_overlay()
        self._update_width_label()

    def on_visibility_changed(self, cid: int, visible: bool):
        if visible:
            self.hidden.discard(cid)
        else:
            self.hidden.add(cid)
        self._refresh_overlay()

    def on_cursor_moved(self, row: float, col: float):
        if self.image is None:
            return
        r, c = int(round(row)), int(round(col))
        if 0 <= r < self.image.shape[0] and 0 <= c < self.image.shape[1]:
            owners = self.model.owners_of(r, c) if self.model else []
            own = f"  instances {owners}" if owners else ""
            self.statusBar().showMessage(
                f"({r}, {c})  I={self.image[r, c]:.0f}{own}   zoom {self.canvas.transform().m11():.2f}x", 2000
            )

    # ------------------------------------------------------------------
    # instance operations
    # ------------------------------------------------------------------

    def delete_selected(self):
        if self.selected:
            self.delete_instances(sorted(self.selected))

    def delete_instances(self, ids: list[int]):
        if self.model is None:
            return
        ids = [i for i in ids if i in self.model.instances]
        if not ids:
            return
        self._push_undo()
        total = sum(self.model.delete_instance(cid) for cid in ids)
        self._log("delete", ids, None, total, "")
        self._sanitise_viewstate()
        self._after_mutation(ids)
        self.statusBar().showMessage(
            f"deleted {', '.join('#' + str(i) for i in ids)} ({total}px) — Ctrl+Z to undo"
        )

    def join_selected(self):
        if self.model is None or len(self.selected) < 2:
            self.statusBar().showMessage("Join needs 2+ selected instances")
            return
        ids = sorted(self.selected)
        if len({self.model.is_blob(i) for i in ids}) > 1:
            self.statusBar().showMessage(
                "Cannot join a filament with a blob — instances must be the same class"
            )
            return
        self._push_undo()
        absorbed = sum(self.model.area(i) for i in ids[1:])
        keep, merged_area = self.model.join(ids)
        self._log("join", ids, keep, absorbed, f"merged_area={merged_area}")
        self.selected = {keep}
        self._sanitise_viewstate()
        self._after_mutation(ids)
        self.statusBar().showMessage(f"joined {ids} → #{keep}")

    def toggle_selected_class(self):
        """Convert selected instances between filament and blob (each one is
        flipped, so a mixed selection swaps both ways)."""
        if self.model is None or not self.selected:
            self.statusBar().showMessage("Select instance(s) to convert first")
            return
        ids = [i for i in sorted(self.selected) if i in self.model.instances]
        if not ids:
            return
        self._push_undo()
        to_fil, to_blob = [], []
        for cid in ids:
            if self.model.is_blob(cid):
                self.model.set_class(cid, False)
                to_fil.append(cid)
            else:
                self.model.set_class(cid, True)
                to_blob.append(cid)
        parts = []
        if to_fil:
            parts.append("to_filament=" + ";".join(map(str, to_fil)))
        if to_blob:
            parts.append("to_blob=" + ";".join(map(str, to_blob)))
        self._log("reclass", ids, None, 0, ";".join(parts))
        self._after_mutation(ids)
        msg = []
        if to_fil:
            msg.append(f"{len(to_fil)} → filament")
        if to_blob:
            msg.append(f"{len(to_blob)} → blob")
        self.statusBar().showMessage("converted " + ", ".join(msg))

    def smooth_selected(self):
        """Cleanup re-render. Filaments: skeleton → spline → consistent-width
        ribbon. Blobs: morphological boundary smoothing + hole filling."""
        if self.model is None or not self.selected:
            self.statusBar().showMessage("Select instance(s) to smooth first")
            return
        ids = [i for i in sorted(self.selected) if i in self.model.instances]
        self._push_undo()
        any_change = False
        for cid in ids:
            if self.model.is_blob(cid):
                radius = max(1, int(round(self.controls.smooth_strength.value() / 2)))
                mask, (r0, c0) = self.model.crop_mask(cid, pad=radius + 2)
                cleaned = proc.cleanup_blob(mask, radius=radius)
                rows, cols = np.nonzero(cleaned)
                rows, cols = rows + r0, cols + c0
                H, W = self.model.shape
                ok = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
                flat = np.sort(rows[ok] * W + cols[ok]).astype(np.int64)
                if flat.size == 0:
                    continue
                changed = self.model.replace_pixels(cid, flat)
                any_change = True
                self._log("smooth", (cid,), cid, changed, f"class=blob;radius={radius}")
                continue
            path = self._centerline(cid)
            if path is None or len(path) < 3:
                continue
            area = self.model.area(cid)
            flat, med, method = self._render_smooth_ribbon(path, area)
            if flat.size == 0:
                continue
            changed = self.model.replace_pixels(cid, flat)
            any_change = True
            self._log("smooth", (cid,), cid, changed, f"width={med:.2f};wmethod={method}")
        if not any_change:
            self._undo.pop()
            self.statusBar().showMessage("Nothing to smooth (instances too small?)")
            return
        self._after_mutation(ids)
        self.statusBar().showMessage(f"smoothed {', '.join('#' + str(i) for i in ids)}")

    # ------------------------------------------------------------------
    # segmentation scoring
    # ------------------------------------------------------------------

    def _score_instance(self, cid: int) -> tuple[float, dict]:
        got = self._score_cache.get(cid)
        if got is not None:
            return got
        try:
            if self.model.is_blob(cid):
                mask, origin = self.model.crop_mask(cid, pad=10)
                got = scoring.score_blob(self.image, self.background, self._noise, mask, origin)
            else:
                path = self._centerline(cid)
                if path is None or len(path) < 3:
                    got = (0.0, {"reason": "too small to score"})
                else:
                    painted_w = proc.width_from_area(self.model.area(cid), path)
                    pol = self._consensus_pol if self._consensus_pol is not None else self._polarity()
                    got = scoring.score_filament(
                        self.image, self.background, self._noise,
                        path, painted_w, pol,
                    )
        except Exception:
            traceback.print_exc()
            got = (0.0, {"reason": "scoring failed"})
        self._score_cache[cid] = got
        return got

    def refresh_scores(self):
        if self.model is None:
            return
        self._begin_busy(f"Scoring {len(self.model.instances)} instance(s)…")
        try:
            # polarity calibrated from the annotation itself (robust on dense
            # mats where the global auto-guess can flip)
            paths = [
                self._centerline(cid)
                for cid in self.model.ids()
                if not self.model.is_blob(cid)
            ]
            new_pol = scoring.consensus_polarity(
                self.image, self.background, paths, fallback=self._polarity()
            )
            if new_pol != self._consensus_pol:
                self._score_cache.clear()
                self._consensus_pol = new_pol
            rows = []
            for cid in self.model.ids():
                score, details = self._score_instance(cid)
                tip = "\n".join(f"{k}: {v}" for k, v in details.items())
                rows.append((cid, self.model.class_name(cid), score, tip))
            self.score_panel.set_scores(rows)
        finally:
            self._end_busy()

    def _on_score_row_clicked(self, cid: int):
        if self.model is None or cid not in self.model.instances:
            return
        self.selected = {cid}
        self._refresh_overlay()
        self._refresh_panel()
        r0, r1, c0, c1 = self.model.bbox_for(cid)
        self.canvas.centerOn((c0 + c1) / 2.0, (r0 + r1) / 2.0)
        score, _d = self._score_instance(cid)
        self.statusBar().showMessage(
            f"selected #{cid} ({self.model.class_name(cid)}) — score {score:.0f}/100"
        )

    def _on_right_tab_changed(self, _index: int):
        if self.right_tabs.currentWidget() is self.score_panel and self.model is not None:
            self.refresh_scores()

    # ------------------------------------------------------------------
    # statistics
    # ------------------------------------------------------------------

    def toggle_stats(self):
        if self.dock_stats.isVisible():
            self.dock_stats.hide()
        else:
            self.dock_stats.show()
            self.refresh_stats()

    def _per_filament_stats(self, cid: int):
        """(length_px, width_px, angle_deg|None) for one filament, cached."""
        got = self._stats_cache.get(cid)
        if got is not None:
            return got
        path = self._centerline(cid)
        if path is None or len(path) < 2:
            # tiny instance: approximate as a dot
            area = self.model.area(cid)
            got = (float(np.sqrt(area)), float(np.sqrt(area)), None)
            self._stats_cache[cid] = got
            return got
        length = proc.path_length(path)
        area = self.model.area(cid)
        width = proc.width_from_area(area, path)
        if self._width_method() != "painted" and self.image is not None:
            prof = proc.measure_widths_fwhm(
                self.image, self.background, path,
                polarity=self._scoring_polarity(), noise=self._noise,
                profile_halfwidth=float(np.clip(1.8 * width + 4.0, 12.0, 48.0)),
            )
            good = np.isfinite(prof.width)
            if good.sum() >= 3:
                width = float(np.median(prof.width[good]))
        got = (float(length), float(width), axial_angle_deg(path))
        self._stats_cache[cid] = got
        return got

    def refresh_stats(self):
        if self.model is None:
            return
        self._begin_busy("Computing statistics…")
        try:
            res = compute_stats(self.model, self._per_filament_stats)
            self.stats_panel.set_stats(res)
            self._update_heatmap()
        except Exception as e:
            traceback.print_exc()
            self.statusBar().showMessage(f"Statistics failed: {type(e).__name__}: {e}")
        finally:
            self._end_busy()

    def _on_heatmap_toggled(self, on: bool):
        self.canvas.set_heatmap_visible(on)
        self._update_heatmap()  # off -> clears the layer, legend and colorbar

    def _update_heatmap(self):
        if self.model is None or not self.stats_panel.heatmap.isChecked():
            self.canvas.set_heatmap(None)
            self.canvas.set_heat_legend(None)
            self.stats_panel.colorbar.set_peak(None)
            return
        rgba, peak = build_density_rgba(self.model, sigma=self.stats_panel.heat_sigma.value())
        self.canvas.set_heatmap(rgba_qimage(rgba))
        self.canvas.set_heatmap_visible(True)
        self.canvas.set_heat_legend(peak)
        self.stats_panel.colorbar.set_peak(peak)

    # ------------------------------------------------------------------
    # cropping
    # ------------------------------------------------------------------

    def on_crop_selected(self, r0: int, r1: int, c0: int, c1: int):
        if self.model is None:
            return
        if (r0, c0) == (0, 0) and (r1, c1) == self.model.shape:
            return
        ret = QtWidgets.QMessageBox.question(
            self,
            "Crop image",
            f"Crop to rows {r0}..{r1}, columns {c0}..{c1} "
            f"({r1 - r0} x {c1 - c0} px)?\n\n"
            "Annotations are remapped into the new frame (pixels outside are "
            "dropped). This clears the undo history.",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        if ret == QtWidgets.QMessageBox.StandardButton.Yes:
            self._apply_crop(r0, r1, c0, c1)

    def auto_crop_banner(self):
        if self.display_u8 is None:
            return
        r_cut = proc.detect_bottom_banner(self.display_u8)
        if r_cut is None:
            self.statusBar().showMessage(
                "No bottom banner detected — use the Crop tool (K) to drag a region instead."
            )
            return
        H, W = self.model.shape
        self.on_crop_selected(0, r_cut, 0, W)

    def _apply_crop(self, r0: int, r1: int, c0: int, c1: int):
        before_px = sum(self.model.area(i) for i in self.model.ids())
        self._doc.apply_crop(r0, r1, c0, c1)  # clears undo/caches; new renderer
        after_px = sum(self.model.area(i) for i in self.model.ids())
        self._sanitise_viewstate()
        self._log(
            "crop", (), None, before_px - after_px,
            f"rect={r0}:{r1},{c0}:{c1};new_shape={r1 - r0}x{c1 - c0}",
        )
        self._dirty = True
        self._clear_bridges()
        self._refresh_background()
        self._refresh_overlay()
        self._refresh_panel()
        self._update_heatmap()
        if self.dock_stats.isVisible():
            self.refresh_stats()
        self.canvas.fit_view()
        self.images_panel.refresh(self.documents, self._doc_index)
        self.set_tool(Tool.SELECT)
        self.statusBar().showMessage(
            f"Cropped to {r1 - r0} x {c1 - c0}px"
            + (f" — {before_px - after_px} annotated px dropped" if before_px != after_px else "")
        )

    # ------------------------------------------------------------------
    # gap bridges
    # ------------------------------------------------------------------

    def _clear_bridges(self):
        for item in self._bridge_items:
            self.canvas.scene().removeItem(item)
        self._bridge_items = []
        self._suggestions = []
        self.bridge_panel.set_suggestions([])

    def refresh_bridges(self):
        if self.model is None:
            return
        self._begin_busy("Searching for gap bridges…")
        try:
            paths = {
                cid: self._centerline(cid)
                for cid in self.model.ids()
                if not self.model.is_blob(cid)  # bridging is filament-only
            }
            self._suggestions = proc.find_bridge_suggestions(paths)
        finally:
            self._end_busy()
        for item in self._bridge_items:
            self.canvas.scene().removeItem(item)
        self._bridge_items = []
        pen = QtGui.QPen(QtGui.QColor(255, 235, 60, 220), 0)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        for s in self._suggestions:
            line = QtWidgets.QGraphicsLineItem(
                s.end_a_rc[1] + 0.5, s.end_a_rc[0] + 0.5, s.end_b_rc[1] + 0.5, s.end_b_rc[0] + 0.5
            )
            line.setPen(pen)
            line.setZValue(4)
            self.canvas.scene().addItem(line)
            self._bridge_items.append(line)
        self.bridge_panel.set_suggestions([s.label() for s in self._suggestions])
        self.statusBar().showMessage(f"{len(self._suggestions)} bridge suggestion(s)")

    def _highlight_bridge(self, row: int):
        for k, item in enumerate(self._bridge_items):
            pen = item.pen()
            pen.setColor(QtGui.QColor(80, 255, 120, 255) if k == row else QtGui.QColor(255, 235, 60, 220))
            pen.setWidthF(2.0 if k == row else 0.0)
            item.setPen(pen)

    def accept_bridge(self, index: int):
        if self.model is None or not (0 <= index < len(self._suggestions)):
            return
        s = self._suggestions[index]
        if s.id_a not in self.model.instances or s.id_b not in self.model.instances:
            return
        self._push_undo()
        # connect the endpoints with a ribbon at the mean local width
        w = np.mean(
            [
                proc.width_from_area(self.model.area(cid), self._centerline(cid))
                for cid in (s.id_a, s.id_b)
                if self._centerline(cid) is not None
            ]
            or [3.0]
        )
        seg = np.array([s.end_a_rc, s.end_b_rc], dtype=np.float64)
        flat = proc.stroke_to_flat(seg, max(w / 2.0, 1.0), self.model.shape)
        ids = sorted({s.id_a, s.id_b})
        absorbed = self.model.area(ids[1])
        keep, merged_area = self.model.join(ids)
        self.model.add_pixels(keep, flat)
        self._log(
            "join", ids, keep, absorbed + flat.size,
            f"merged_area={merged_area};bridge_gap={s.gap_px:.1f}px",
        )
        self.selected = {keep}
        self._sanitise_viewstate()
        self._after_mutation(ids)
        self.refresh_bridges()
        self.statusBar().showMessage(f"bridged #{s.id_a} ↔ #{s.id_b} → #{keep}")

    # ------------------------------------------------------------------
    # saving
    # ------------------------------------------------------------------

    def save_all(self):
        if self.model is None or self.session is None:
            return
        ses = self.session
        try:
            ses.out_dir.mkdir(parents=True, exist_ok=True)
            shape = self.model.shape
            # every standard artifact is FILAMENT-ONLY (fixed downstream
            # contract); blobs go to separate _blobs files old scripts never match
            fil = {
                cid: v for cid, v in self.model.instances.items()
                if not self.model.is_blob(cid)
            }
            blobs = {
                cid: v for cid, v in self.model.instances.items()
                if self.model.is_blob(cid)
            }
            iof.save_multilabel_npz(ses.path("multilabel", "npz"), fil, shape)
            iof.save_preview_pngs(
                ses.out_dir, ses.stem, fil, shape,
                background_u8=self.display_u8,
                alpha=self.controls.save_alpha.value(),
                dim=self.controls.save_dim.value(),
                gain=self.controls.save_gain.value(),
                overlay_extra=blobs or None,
                save_overlap=False,
            )
            iof.save_history_csv(ses.path("history", "csv"), self.history)
            self._export_centerlines(ses.path("centerlines", "json"))
            iof.save_classes_json(ses.path("classes", "json"), list(fil), list(blobs))
            if blobs:
                iof.save_multilabel_npz(ses.path("blobs", "npz"), blobs, shape)
            else:  # all blobs deleted: drop stale files so reload can't resurrect them
                ses.path("blobs", "npz").unlink(missing_ok=True)
                ses.path("blobs", "tif").unlink(missing_ok=True)
            if self._was_cropped:  # source file no longer matches the frame
                iof.save_original_array(ses, self.raw_image)
            else:
                iof.copy_original_into_session(ses)
            self._dirty = False
            self.images_panel.refresh(self.documents, self._doc_index)
            msg = f"Saved {len(fil)} filament(s)"
            if blobs:
                msg += f" + {len(blobs)} blob(s)"
            self.statusBar().showMessage(f"{msg} → {ses.out_dir}")
        except Exception as e:
            traceback.print_exc()
            self._error(f"Save failed:\n{e}")

    def _export_centerlines(self, path: Path):
        filaments = []
        for cid in self.model.ids():
            if self.model.is_blob(cid):  # blobs have no meaningful centerline
                continue
            p = self._centerline(cid)
            if p is None or len(p) < 2:
                continue
            sm = proc.smooth_path(p, strength=self.controls.smooth_strength.value(), spacing=2.0)
            filaments.append(
                {
                    "id": cid,
                    "centerline_xy": [(pt[1], pt[0]) for pt in sm],
                    "width_px": proc.width_from_area(self.model.area(cid), p),
                }
            )
        iof.save_centerline_json(path, self.model.shape, filaments)

    # ------------------------------------------------------------------

    def _begin_busy(self, message: str) -> None:
        """Wait cursor + a status line saying what is running. Scoring a large
        annotation blocks for a second or two; a frozen window with no
        explanation reads as a hang."""
        self.statusBar().showMessage(message)
        QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(Qt.CursorShape.WaitCursor))
        QtWidgets.QApplication.processEvents()  # let the message actually paint

    def _end_busy(self) -> None:
        QtWidgets.QApplication.restoreOverrideCursor()

    def _error(self, msg: str):
        QtWidgets.QMessageBox.warning(self, self.APP_NAME, msg)

    def closeEvent(self, ev):
        dirty = [d for d in self.documents if d.dirty]
        if dirty:
            names = ", ".join(d.name for d in dirty[:4]) + ("…" if len(dirty) > 4 else "")
            ret = QtWidgets.QMessageBox.question(
                self,
                "Unsaved changes",
                f"{len(dirty)} image(s) have unsaved changes ({names}).\nSave before closing?",
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if ret == QtWidgets.QMessageBox.StandardButton.Save:
                self.save_all_documents()
            elif ret == QtWidgets.QMessageBox.StandardButton.Cancel:
                ev.ignore()
                return
        self._save_layout()
        ev.accept()
