"""Dock-panel widgets: instance list, controls, history log, bridge list."""

from __future__ import annotations

import numpy as np

from .colors import id_color_u8
from .io_formats import HISTORY_COLUMNS, HistoryEntry
from .qt_compat import Qt, QtCore, QtGui, QtWidgets


class CollapsibleBox(QtWidgets.QWidget):
    """Accordion-style section: arrow header + collapsible body (multi-open)."""

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        self.toggle = QtWidgets.QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.toggle.setStyleSheet(
            "QToolButton { border: none; font-weight: 600; padding: 4px 6px;"
            " background: palette(alternate-base); border-radius: 3px; }"
            "QToolButton:hover { background: palette(midlight); }"
        )
        self.toggle.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(8, 2, 2, 6)
        self.body_layout.setSpacing(2)
        self.body.setVisible(expanded)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.toggle)
        lay.addWidget(self.body)
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
        lay.addWidget(line)
        self.toggle.toggled.connect(self._on_toggled)

    def _on_toggled(self, on: bool) -> None:
        self.body.setVisible(on)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

    def addWidget(self, w: QtWidgets.QWidget) -> None:
        self.body_layout.addWidget(w)

    def addLayout(self, l) -> None:
        self.body_layout.addLayout(l)


class ImagesPanel(QtWidgets.QWidget):
    """Multi-image viewer bar: thumbnail list of open documents."""

    docSelected = QtCore.pyqtSignal(int)
    docCloseRequested = QtCore.pyqtSignal(int)
    openRequested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.open_btn = QtWidgets.QPushButton("Open image(s)…")
        self.open_btn.clicked.connect(self.openRequested.emit)
        self.list = QtWidgets.QListWidget()
        self.list.setIconSize(QtCore.QSize(72, 72))
        self.list.setSpacing(2)
        self.list.itemClicked.connect(
            lambda item: self.docSelected.emit(self.list.row(item))
        )
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.close_btn = QtWidgets.QPushButton("Close image")
        self.close_btn.clicked.connect(self._close_current)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.addWidget(self.open_btn)
        lay.addWidget(self.list, 1)
        lay.addWidget(self.close_btn)
        self._updating = False

    def _close_current(self):
        row = self.list.currentRow()
        if row >= 0:
            self.docCloseRequested.emit(row)

    def _menu(self, pos):
        row = self.list.row(self.list.itemAt(pos))
        if row < 0:
            return
        menu = QtWidgets.QMenu(self)
        act = menu.addAction("Close image")
        if menu.exec(self.list.mapToGlobal(pos)) == act:
            self.docCloseRequested.emit(row)

    def refresh(self, docs: list, current: int) -> None:
        """`docs`: Document list; thumbnails are built lazily and cached."""
        from .render import gray_qimage

        self._updating = True
        self.list.clear()
        for doc in docs:
            if doc.thumbnail is None:
                pm = QtGui.QPixmap.fromImage(gray_qimage(doc.display_u8))
                doc.thumbnail = pm.scaled(
                    96, 96,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            label = doc.name + ("  ●" if doc.dirty else "")
            n = len(doc.model.instances)
            item = QtWidgets.QListWidgetItem(QtGui.QIcon(doc.thumbnail), label)
            item.setToolTip(
                f"{doc.name}\n{doc.model.shape[1]} x {doc.model.shape[0]} px, "
                f"{n} instance(s)" + ("\nunsaved changes" if doc.dirty else "")
            )
            self.list.addItem(item)
        if 0 <= current < self.list.count():
            self.list.setCurrentRow(current)
        self._updating = False


class InstancePanel(QtWidgets.QWidget):
    """Table of instances: ID, colour swatch, visibility, area, delete."""

    selectionChanged = QtCore.pyqtSignal(object)  # set[int]
    visibilityChanged = QtCore.pyqtSignal(int, bool)
    deleteRequested = QtCore.pyqtSignal(int)
    classToggleRequested = QtCore.pyqtSignal()

    COLS = ["id", "class", "colour", "show", "area", ""]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_selection)
        self.class_btn = QtWidgets.QPushButton("Convert class (filament ⇄ blob)")
        self.class_btn.setToolTip(
            "Toggle the class of every selected instance — e.g. fix strokes "
            "accidentally painted with Blob mode on."
        )
        self.class_btn.clicked.connect(self.classToggleRequested.emit)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)
        lay.addWidget(self.class_btn)
        self._updating = False
        self._hidden: set[int] = set()

    def refresh(
        self,
        ids_areas: list[tuple[int, int, str]],
        selected: set[int],
        hidden: set[int],
    ) -> None:
        """`ids_areas`: [(id, area, class_name), ...]"""
        self._updating = True
        self._hidden = set(hidden)
        self.table.setRowCount(len(ids_areas))
        for row, (cid, area, cls) in enumerate(ids_areas):
            id_item = QtWidgets.QTableWidgetItem(str(cid))
            id_item.setData(Qt.ItemDataRole.UserRole, cid)
            self.table.setItem(row, 0, id_item)

            cls_item = QtWidgets.QTableWidgetItem(cls)
            if cls == "blob":
                cls_item.setForeground(QtGui.QColor(200, 120, 0))
            self.table.setItem(row, 1, cls_item)

            sw = QtWidgets.QTableWidgetItem()
            sw.setBackground(QtGui.QColor(*id_color_u8(cid)))
            sw.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(row, 2, sw)

            vis = QtWidgets.QTableWidgetItem()
            vis.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            vis.setCheckState(
                Qt.CheckState.Unchecked if cid in hidden else Qt.CheckState.Checked
            )
            self.table.setItem(row, 3, vis)

            self.table.setItem(row, 4, QtWidgets.QTableWidgetItem(str(area)))

            btn = QtWidgets.QPushButton("✕")
            btn.setFixedWidth(28)
            btn.setToolTip(f"Delete instance {cid}")
            btn.clicked.connect(lambda _=False, c=cid: self.deleteRequested.emit(c))
            self.table.setCellWidget(row, 5, btn)

        # programmatic multi-row selection (selectRow() would clear prior rows)
        sm = self.table.selectionModel()
        sm.clearSelection()
        selection = QtCore.QItemSelection()
        mdl = self.table.model()
        for row, (cid, _a, _c) in enumerate(ids_areas):
            if cid in selected:
                selection.select(mdl.index(row, 0), mdl.index(row, 0))
        sm.select(
            selection,
            QtCore.QItemSelectionModel.SelectionFlag.Select
            | QtCore.QItemSelectionModel.SelectionFlag.Rows,
        )
        # keep the (first) selected instance's row in view
        for row, (cid, _a, _c) in enumerate(ids_areas):
            if cid in selected:
                self.table.scrollToItem(self.table.item(row, 0))
                break
        self._updating = False

    def _row_id(self, row: int) -> int | None:
        item = self.table.item(row, 0)
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def _on_selection(self) -> None:
        if self._updating:
            return
        sel = set()
        for item in self.table.selectedItems():
            if item.column() == 0:
                sel.add(item.data(Qt.ItemDataRole.UserRole))
        self.selectionChanged.emit(sel)

    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._updating or item.column() != 3:
            return
        cid = self._row_id(item.row())
        if cid is not None:
            self.visibilityChanged.emit(cid, item.checkState() == Qt.CheckState.Checked)

    def connect_item_changed(self):
        self.table.itemChanged.connect(self._on_item_changed)


class HistoryPanel(QtWidgets.QWidget):
    """Read-only audit log matching the history CSV columns."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.table = QtWidgets.QTableWidget(0, len(HISTORY_COLUMNS))
        self.table.setHorizontalHeaderLabels(HISTORY_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)

    def set_entries(self, entries: list[HistoryEntry]) -> None:
        self.table.setRowCount(len(entries))
        for row, e in enumerate(entries):
            for col, val in enumerate(e.row()):
                self.table.setItem(row, col, QtWidgets.QTableWidgetItem(val))
        self.table.scrollToBottom()

    def append_entry(self, e: HistoryEntry) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, val in enumerate(e.row()):
            self.table.setItem(row, col, QtWidgets.QTableWidgetItem(val))
        self.table.scrollToBottom()


class BridgePanel(QtWidgets.QWidget):
    """Gap-bridge suggestions with one-click accept."""

    refreshRequested = QtCore.pyqtSignal()
    acceptRequested = QtCore.pyqtSignal(int)  # index into current suggestion list
    hoveredChanged = QtCore.pyqtSignal(int)  # -1 = none

    def __init__(self, parent=None):
        super().__init__(parent)
        self.refresh_btn = QtWidgets.QPushButton("Find gap bridges (G)")
        self.refresh_btn.clicked.connect(self.refreshRequested.emit)
        self.list = QtWidgets.QListWidget()
        self.list.currentRowChanged.connect(self.hoveredChanged.emit)
        self.accept_btn = QtWidgets.QPushButton("Accept selected bridge")
        self.accept_btn.clicked.connect(self._accept_current)
        self.list.itemDoubleClicked.connect(lambda _item: self._accept_current())
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.refresh_btn)
        lay.addWidget(self.list)
        lay.addWidget(self.accept_btn)

    def _accept_current(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.acceptRequested.emit(row)

    def set_suggestions(self, labels: list[str]) -> None:
        self.list.clear()
        self.list.addItems(labels)
        self.accept_btn.setEnabled(bool(labels))


class _SliderRow(QtWidgets.QWidget):
    """Labelled slider mapping an integer track to a float range."""

    valueChanged = QtCore.pyqtSignal(float)

    def __init__(self, label: str, lo: float, hi: float, value: float, fmt: str = "{:.2f}", steps: int = 200, parent=None):
        super().__init__(parent)
        self.lo, self.hi, self.steps, self.fmt = lo, hi, steps, fmt
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, steps)
        self.value_label = QtWidgets.QLabel()
        self.value_label.setMinimumWidth(44)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        name = QtWidgets.QLabel(label)
        name.setMinimumWidth(110)
        lay.addWidget(name)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.value_label)
        self.slider.valueChanged.connect(self._emit)
        self.set_value(value)

    def value(self) -> float:
        return self.lo + (self.hi - self.lo) * self.slider.value() / self.steps

    def set_value(self, v: float) -> None:
        t = int(round((v - self.lo) / (self.hi - self.lo) * self.steps))
        self.slider.setValue(int(np.clip(t, 0, self.steps)))
        self.value_label.setText(self.fmt.format(self.value()))

    def _emit(self) -> None:
        self.value_label.setText(self.fmt.format(self.value()))
        self.valueChanged.emit(self.value())


class ControlsPanel(QtWidgets.QWidget):
    """Brush / assist / view settings. MainWindow connects to the widgets."""

    @staticmethod
    def _hint(text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color: palette(mid); font-style: italic; font-size: 10px;")
        return lbl

    @staticmethod
    def _combo_row(label: str, combo: QtWidgets.QComboBox) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        name = QtWidgets.QLabel(label)
        name.setMinimumWidth(110)
        row.addWidget(name)
        row.addWidget(combo, 1)
        return row

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(0)

        def group(title: str, expanded: bool = True) -> CollapsibleBox:
            box = CollapsibleBox(title, expanded=expanded)
            lay.addWidget(box)
            return box

        # ---------------- Brush & strokes ----------------
        g = group("Brush && strokes")
        self.brush_radius = _SliderRow("radius (px)", 0.5, 40.0, 4.0, "{:.1f}")
        g.addWidget(self.brush_radius)
        self.auto_increment = QtWidgets.QCheckBox("Auto-increment instance after each stroke")
        self.auto_increment.setChecked(True)
        self.auto_increment.setToolTip(
            "On: every stroke starts a fresh instance (default).\n"
            "Off: strokes keep adding to the current (selected) instance — handy for\n"
            "building one filament from several strokes; toggle back on when done."
        )
        g.addWidget(self.auto_increment)
        self.erase_active_only = QtWidgets.QCheckBox("Erase/cut only the selected instance(s)")
        g.addWidget(self.erase_active_only)
        pol = QtWidgets.QComboBox()
        pol.addItems(["auto", "bright", "dark"])
        pol.setToolTip(
            "Are filaments brighter or darker than the background?\n"
            "auto: calibrated from your own annotations (recommended).\n"
            "Used by widths, snapping, auto-segment and scoring."
        )
        self.polarity = pol
        g.addLayout(self._combo_row("filament polarity", pol))

        # ---------------- Auto-segment (Otsu) ----------------
        g = group("Auto-segment stroke (Otsu)")
        self.otsu_enabled = QtWidgets.QCheckBox("Snap strokes to the structure underneath")
        self.otsu_enabled.setToolTip(
            "Scribble roughly over a structure; an Otsu threshold computed from the\n"
            "pixels UNDER the stroke keeps only the actual bright/dark structure\n"
            "(never leaking outside the scribble). Great for blobs and precise\n"
            "filament footprints."
        )
        g.addWidget(self.otsu_enabled)
        self._otsu_hint = self._hint(
            "While on: stroke smoothing and ridge snapping are bypassed — the "
            "threshold defines the shape. Press M later for centerline cleanup."
        )
        self._otsu_hint.setVisible(False)
        g.addWidget(self._otsu_hint)
        self.otsu_smooth = QtWidgets.QCheckBox("Smooth (morphological closing)")
        self.otsu_smooth.setChecked(True)
        g.addWidget(self.otsu_smooth)
        self.otsu_kernel = _SliderRow("smooth radius (px)", 1.0, 15.0, 3.0, "{:.0f}", steps=14)
        g.addWidget(self.otsu_kernel)
        self.otsu_connectivity = QtWidgets.QCheckBox("Force connectivity (keep largest piece)")
        self.otsu_connectivity.setChecked(True)
        self.otsu_connectivity.setToolTip(
            "Keep only the largest connected component of the thresholded stroke —\n"
            "discards specks of neighbouring structures caught by the scribble."
        )
        g.addWidget(self.otsu_connectivity)

        # ---------------- Smoothing & width ----------------
        g = group("Smoothing && width")
        self.auto_smooth = QtWidgets.QCheckBox("Auto-smooth strokes on placement")
        self.auto_smooth.setChecked(True)
        g.addWidget(self.auto_smooth)
        self.smooth_strength = _SliderRow("centerline smoothing", 0.0, 20.0, 4.0, "{:.1f}")
        self.smooth_strength.setToolTip(
            "Spline stiffness for stroke placement and the Smooth (M) action —\n"
            "higher = straighter idealised curve."
        )
        g.addWidget(self.smooth_strength)
        self.width_method = QtWidgets.QComboBox()
        self.width_method.addItem("dynamic (FWHM profile)", "dynamic")
        self.width_method.addItem("consistent (FWHM median)", "consistent")
        self.width_method.addItem("painted (area/length)", "painted")
        self.width_method.setToolTip(
            "How re-rendered ribbons get their width:\n"
            "dynamic — locally varying width from perpendicular FWHM profiles\n"
            "    (despiked, interpolated across crossings, smoothed along the length)\n"
            "consistent — one width per instance, the median FWHM\n"
            "painted — constant width = painted area / centerline length, image ignored"
        )
        g.addLayout(self._combo_row("ribbon width", self.width_method))
        self.width_smooth = _SliderRow("width smoothing", 0.0, 1.0, 0.35)
        self.width_smooth.setToolTip(
            "Dynamic width only: how much the local FWHM width profile is pulled\n"
            "toward the instance median. 0 = fully local variation, 1 = uniform width."
        )
        g.addWidget(self.width_smooth)
        self.auto_center = QtWidgets.QCheckBox("Auto-center centerline on ridge")
        self.auto_center.setChecked(True)
        self.auto_center.setToolTip(
            "On re-render, shift the centerline onto the measured intensity crest —\n"
            "corrects strokes painted slightly off the filament (small, consistent\n"
            "shifts only). Off: keep exactly where you painted."
        )
        g.addWidget(self.auto_center)

        # ---------------- Ridge snapping ----------------
        g = group("Ridge snapping")
        self.ridge_snap = QtWidgets.QCheckBox("Snap the brush to ridges while painting (R)")
        self.ridge_snap.setToolTip(
            "Track the nearest intensity ridge while you paint. Turn off to draw\n"
            "exactly where you point (noisy or broken regions)."
        )
        g.addWidget(self.ridge_snap)
        self.snap_strength = _SliderRow("snap strength", 0.0, 1.0, 0.85)
        g.addWidget(self.snap_strength)

        # ---------------- Display ----------------
        g = group("Display (view only)")
        self.overlay_opacity = _SliderRow("overlay opacity", 0.0, 1.0, 0.72)
        g.addWidget(self.overlay_opacity)
        self.show_filaments = QtWidgets.QCheckBox("Show filament instances")
        self.show_filaments.setChecked(True)
        g.addWidget(self.show_filaments)
        self.show_blobs = QtWidgets.QCheckBox("Show blob instances")
        self.show_blobs.setChecked(True)
        g.addWidget(self.show_blobs)
        self.brightness = _SliderRow("brightness", -0.5, 0.5, 0.0)
        g.addWidget(self.brightness)
        self.contrast = _SliderRow("contrast", 0.2, 3.0, 1.0)
        g.addWidget(self.contrast)
        self.gamma = _SliderRow("gamma", 0.2, 3.0, 1.0)
        g.addWidget(self.gamma)

        # ---------------- Saving ----------------
        g = group("Save options", expanded=False)
        self.overlap_rule = QtWidgets.QComboBox()
        self.overlap_rule.addItems(
            ["longest", "lowest", "highest", "random", "brightest", "darkest"]
        )
        self.overlap_rule.setToolTip(
            "The flat _labels.tif stores one ID per pixel, so crossings need a winner:\n"
            "longest — largest-area instance on top (default)\n"
            "lowest / highest — smallest / largest ID on top\n"
            "random — reproducible random winner\n"
            "brightest / darkest — instance with the higher / lower median grey value\n"
            "    in the SEM image on top (the npz always keeps the full overlap)"
        )
        g.addLayout(self._combo_row("label overlap rule", self.overlap_rule))
        self.save_alpha = _SliderRow("overlay alpha", 0.0, 1.0, 0.72)
        g.addWidget(self.save_alpha)
        self.save_dim = _SliderRow("background dim", 0.1, 1.0, 1.0)
        g.addWidget(self.save_dim)
        self.save_gain = _SliderRow("colour gain", 0.2, 2.0, 1.0)
        g.addWidget(self.save_gain)

        self.width_label = QtWidgets.QLabel("width: —")
        self.width_label.setWordWrap(True)
        self.width_label.setStyleSheet(
            "background: palette(alternate-base); border-radius: 3px; padding: 4px;"
        )
        lay.addSpacing(4)
        lay.addWidget(self.width_label)
        lay.addStretch(1)

        # ---------------- knob interactions ----------------
        # Some settings override others; grey out whatever currently has no
        # effect so conflicting combinations cannot be dialled in.
        for w in (self.otsu_enabled, self.otsu_smooth, self.ridge_snap):
            w.toggled.connect(self._sync_dependent_states)
        self.width_method.currentIndexChanged.connect(self._sync_dependent_states)
        self._sync_dependent_states()

    def _sync_dependent_states(self, *_args) -> None:
        otsu = self.otsu_enabled.isChecked()
        self._otsu_hint.setVisible(otsu)
        self.otsu_smooth.setEnabled(otsu)
        self.otsu_kernel.setEnabled(otsu and self.otsu_smooth.isChecked())
        self.otsu_connectivity.setEnabled(otsu)
        # Otsu replaces the stroke-time pipeline: smoothing-on-placement and
        # ridge snapping have no effect while it is on (M still uses the
        # smoothing/width knobs, so those stay live)
        self.auto_smooth.setEnabled(not otsu)
        self.ridge_snap.setEnabled(not otsu)
        self.snap_strength.setEnabled(not otsu and self.ridge_snap.isChecked())
        data = self.width_method.currentData()
        self.width_smooth.setEnabled(data == "dynamic")
        self.auto_center.setEnabled(data != "painted")
