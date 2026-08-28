"""Interactive QGraphicsView canvas: pan/zoom, brush strokes, selection."""

from __future__ import annotations

from enum import Enum

import numpy as np

from .qt_compat import Qt, QtCore, QtGui, QtWidgets, mouse_pos


class Tool(Enum):
    PAINT = "paint"
    LINE = "line"
    PATH = "path"
    ERASE = "erase"
    CUT = "cut"
    SELECT = "select"
    CROP = "crop"


_PREVIEW_COLORS = {
    Tool.ERASE: QtGui.QColor(255, 60, 60, 140),
    Tool.CUT: QtGui.QColor(255, 160, 30, 150),
}


class AnnotatorCanvas(QtWidgets.QGraphicsView):
    """Scene coordinates == image pixel coordinates (pixel (r, c) covers the
    unit square with top-left corner (x=c, y=r))."""

    strokeFinished = QtCore.pyqtSignal(object, object)  # (points_rc ndarray, Tool)
    selectClicked = QtCore.pyqtSignal(float, float, object)  # row, col, modifiers
    cursorMoved = QtCore.pyqtSignal(float, float)  # row, col
    brushRadiusChanged = QtCore.pyqtSignal(float)
    cropSelected = QtCore.pyqtSignal(int, int, int, int)  # r0, r1, c0, c1 (half-open)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self.setMouseTracking(True)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QtGui.QColor(24, 24, 28))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.bg_item = self._scene.addPixmap(QtGui.QPixmap())
        self.heatmap_item = self._scene.addPixmap(QtGui.QPixmap())
        self.heatmap_item.setZValue(0.5)  # above the SEM image, below instances
        self.heatmap_item.setOpacity(0.55)
        self.heatmap_item.setVisible(False)
        self.overlay_item = self._scene.addPixmap(QtGui.QPixmap())
        self.overlay_item.setZValue(1)
        self.overlay_item.setOpacity(0.72)
        # selected instances render on their own layer at full opacity so the
        # selection stays clearly visible however dim the main overlay is
        self.selection_item = self._scene.addPixmap(QtGui.QPixmap())
        self.selection_item.setZValue(1.2)
        self.selection_item.setOpacity(1.0)

        self.preview_item = QtWidgets.QGraphicsPathItem()
        self.preview_item.setZValue(2)
        self._scene.addItem(self.preview_item)

        self.cursor_item = QtWidgets.QGraphicsEllipseItem()
        pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 180))
        pen.setCosmetic(True)
        self.cursor_item.setPen(pen)
        self.cursor_item.setZValue(3)
        self.cursor_item.setVisible(False)
        self._scene.addItem(self.cursor_item)

        self.tool = Tool.PAINT
        self.brush_radius = 4.0
        self._heat_peak: float | None = None
        self.snap_fn = None  # callable(point_rc, direction_rc) -> point_rc, or None
        self.snap_begin_fn = None  # called at paint-stroke start (resets ridge tracking)
        self.pending_color_fn = None  # callable() -> QColor for paint preview

        self.crop_rect_item = QtWidgets.QGraphicsRectItem()
        crop_pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 220), 0)
        crop_pen.setStyle(Qt.PenStyle.DashLine)
        crop_pen.setCosmetic(True)
        self.crop_rect_item.setPen(crop_pen)
        self.crop_rect_item.setBrush(QtGui.QColor(255, 255, 255, 25))
        self.crop_rect_item.setZValue(5)
        self.crop_rect_item.setVisible(False)
        self._scene.addItem(self.crop_rect_item)
        self._crop_anchor: np.ndarray | None = None  # scene (x, y)

        self._stroke: list[np.ndarray] = []
        self._raw_last: np.ndarray | None = None
        self._line_anchor: np.ndarray | None = None  # LINE tool press point
        self._path_pts: list[np.ndarray] = []  # PATH tool vertices
        self._hover_rc: np.ndarray | None = None
        self._panning = False
        self._space_down = False
        self._pan_start = QtCore.QPoint()
        self._image_set = False

    # ---------------- content ----------------

    def set_background(self, qimage: QtGui.QImage) -> None:
        first = not self._image_set
        self.bg_item.setPixmap(QtGui.QPixmap.fromImage(qimage))
        self._scene.setSceneRect(0, 0, qimage.width(), qimage.height())
        self._image_set = True
        if first:
            self.fit_view()

    def set_overlay(self, qimage: QtGui.QImage) -> None:
        self.overlay_item.setPixmap(QtGui.QPixmap.fromImage(qimage))

    def clear_content(self) -> None:
        """Blank every layer (all documents closed)."""
        self.cancel_path()
        for item in (
            self.bg_item, self.overlay_item, self.selection_item, self.heatmap_item
        ):
            item.setPixmap(QtGui.QPixmap())
        self._heat_peak = None
        self._image_set = False
        self.viewport().update()  # repaint the empty state

    def set_overlay_opacity(self, opacity: float) -> None:
        self.overlay_item.setOpacity(opacity)

    def set_overlay_visible(self, on: bool) -> None:
        self.overlay_item.setVisible(on)
        self.selection_item.setVisible(on)

    def set_selection_overlay(self, qimage: QtGui.QImage | None) -> None:
        self.selection_item.setPixmap(
            QtGui.QPixmap() if qimage is None else QtGui.QPixmap.fromImage(qimage)
        )

    def set_heatmap(self, qimage: QtGui.QImage | None) -> None:
        self.heatmap_item.setPixmap(
            QtGui.QPixmap() if qimage is None else QtGui.QPixmap.fromImage(qimage)
        )

    def set_heatmap_visible(self, on: bool) -> None:
        self.heatmap_item.setVisible(on)
        self.viewport().update()  # legend is drawn in the foreground pass

    def set_heat_legend(self, peak: float | None) -> None:
        """Peak local-coverage value labelling the top of the heatmap scale."""
        self._heat_peak = peak if (peak is not None and peak > 0) else None
        self.viewport().update()

    EMPTY_TITLE = "No image open"
    EMPTY_LINES = [
        "Ctrl+O — open one or more SEM images",
        "Ctrl+Shift+O — open a results folder (correction mode)",
        "or drop an image file onto this window",
    ]

    def _draw_empty_state(self, p: QtGui.QPainter) -> None:
        """First-run guidance: a blank canvas should say what to do next."""
        p.save()
        p.resetTransform()
        vw, vh = self.viewport().width(), self.viewport().height()
        title_font = p.font()
        title_font.setPointSizeF(max(title_font.pointSizeF() * 1.6, 12.0))
        title_font.setWeight(QtGui.QFont.Weight.DemiBold)

        p.setFont(title_font)
        fm = p.fontMetrics()
        y = vh / 2 - fm.height() * 2
        p.setPen(QtGui.QColor(210, 212, 220))
        p.drawText(
            QtCore.QPointF((vw - fm.horizontalAdvance(self.EMPTY_TITLE)) / 2, y),
            self.EMPTY_TITLE,
        )

        p.setFont(self.font())
        fm = p.fontMetrics()
        p.setPen(QtGui.QColor(150, 153, 165))
        y += fm.height() * 1.8
        for line in self.EMPTY_LINES:
            p.drawText(QtCore.QPointF((vw - fm.horizontalAdvance(line)) / 2, y), line)
            y += fm.height() * 1.35
        p.restore()

    def drawForeground(self, p: QtGui.QPainter, rect) -> None:
        super().drawForeground(p, rect)
        if not self._image_set:
            self._draw_empty_state(p)
            return
        peak = getattr(self, "_heat_peak", None)
        if peak is None or not self.heatmap_item.isVisible():
            return
        from .stats import _VIRIDIS_ANCHORS  # local import avoids cycle at load

        p.save()
        p.resetTransform()
        vw, vh = self.viewport().width(), self.viewport().height()
        bar_w, bar_h = 160, 12
        x1 = vw - 14
        x0 = x1 - bar_w
        y0 = vh - 40

        fm = p.fontMetrics()
        pad = 8
        box = QtCore.QRectF(
            x0 - pad, y0 - pad, bar_w + 2 * pad, bar_h + fm.height() + 2 * pad + 2
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(20, 20, 24, 170))
        p.drawRoundedRect(box, 5, 5)

        grad = QtGui.QLinearGradient(x0, 0, x1, 0)
        for pos, (r, g, b) in _VIRIDIS_ANCHORS:
            grad.setColorAt(pos, QtGui.QColor(r, g, b))
        p.setBrush(QtGui.QBrush(grad))
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 200), 1))
        p.drawRect(QtCore.QRectF(x0, y0, bar_w, bar_h))

        p.setPen(QtGui.QColor(255, 255, 255, 230))
        ty = y0 + bar_h + fm.ascent() + 2
        p.drawText(QtCore.QPointF(x0, ty), "0%")
        hi = f"{peak * 100:.1f}%"
        p.drawText(QtCore.QPointF(x1 - fm.horizontalAdvance(hi), ty), hi)
        title = "density"
        p.drawText(
            QtCore.QPointF((x0 + x1 - fm.horizontalAdvance(title)) / 2, ty), title
        )
        p.restore()

    def set_tool(self, tool: Tool) -> None:
        if self.tool == Tool.PATH and tool != Tool.PATH:
            self.cancel_path()
        self.tool = tool
        self._line_anchor = None
        self._update_cursor_shape()
        # take focus back from the panels, or Space-pan and the Path tool's
        # Enter / Backspace / Esc keys would go to whichever table was clicked
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    # ---------------- PATH tool state ----------------

    def cancel_path(self) -> None:
        self._path_pts = []
        self.preview_item.setPath(QtGui.QPainterPath())

    def pop_path_vertex(self) -> None:
        if self._path_pts:
            self._path_pts.pop()
            self._update_path_preview()

    def finish_path(self) -> None:
        """Rasterize the current path (Enter / double-click / ribbon button)."""
        if len(self._path_pts) >= 2:
            pts = np.asarray(self._path_pts, dtype=np.float64)
            self.cancel_path()
            self.strokeFinished.emit(pts, Tool.PATH)
        else:
            self.cancel_path()

    def has_open_path(self) -> bool:
        return bool(self._path_pts)

    def set_brush_radius(self, r: float) -> None:
        self.brush_radius = float(np.clip(r, 0.5, 100.0))
        self.brushRadiusChanged.emit(self.brush_radius)

    # ---------------- view helpers ----------------

    def fit_view(self) -> None:
        if self._image_set:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._update_render_hint()

    def zoom_reset(self) -> None:
        self.setTransform(QtGui.QTransform())
        self._update_render_hint()

    def _zoom(self, factor: float) -> None:
        current = self.transform().m11()
        target = float(np.clip(current * factor, 0.02, 200.0))
        if current > 0:
            self.scale(target / current, target / current)
        self._update_render_hint()

    def _update_render_hint(self) -> None:
        smooth = self.transform().m11() < 1.0
        self.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, smooth)

    def _update_cursor_shape(self) -> None:
        if self.tool == Tool.SELECT:
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            self.cursor_item.setVisible(False)
        else:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            if self.tool == Tool.CROP:
                self.cursor_item.setVisible(False)

    def scene_rc(self, view_pos) -> np.ndarray:
        sp = self.mapToScene(view_pos.toPoint() if hasattr(view_pos, "toPoint") else view_pos)
        # pixel centres sit at (col + 0.5, row + 0.5)
        return np.array([sp.y() - 0.5, sp.x() - 0.5])

    # ---------------- events ----------------

    def wheelEvent(self, ev):
        delta = ev.angleDelta().y()
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.set_brush_radius(self.brush_radius * (1.15 if delta > 0 else 1 / 1.15))
            self._move_cursor_circle(self.mapToScene(ev.position().toPoint() if hasattr(ev, "position") else ev.pos()))
            return
        self._zoom(1.25 if delta > 0 else 0.8)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key.Key_Space and not ev.isAutoRepeat():
            self._space_down = True
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            return
        if ev.key() == Qt.Key.Key_Escape and self._crop_anchor is not None:
            self._cancel_crop_drag()
            return
        if self.tool == Tool.PATH and self._path_pts:
            if ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.finish_path()
                return
            if ev.key() == Qt.Key.Key_Backspace:
                self.pop_path_vertex()
                return
            if ev.key() == Qt.Key.Key_Escape:
                self.cancel_path()
                return
        super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.key() == Qt.Key.Key_Space and not ev.isAutoRepeat():
            self._space_down = False
            self._update_cursor_shape()
            return
        super().keyReleaseEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.MiddleButton or (
            ev.button() == Qt.MouseButton.LeftButton and self._space_down
        ):
            self._panning = True
            self._pan_start = ev.pos()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if ev.button() == Qt.MouseButton.LeftButton and self._image_set:
            rc = self.scene_rc(mouse_pos(ev))
            if self.tool == Tool.SELECT:
                self.selectClicked.emit(rc[0], rc[1], ev.modifiers())
                return
            if self.tool == Tool.CROP:
                sp = self.mapToScene(mouse_pos(ev).toPoint())
                self._crop_anchor = np.array([sp.x(), sp.y()])
                self.crop_rect_item.setRect(sp.x(), sp.y(), 0, 0)
                self.crop_rect_item.setVisible(True)
                return
            if self.tool == Tool.LINE:
                self._line_anchor = rc
                self._update_line_preview(rc)
                return
            if self.tool == Tool.PATH:
                return  # vertex added on release (click, not drag)
            if self.tool == Tool.PAINT and self.snap_fn is not None and self.snap_begin_fn is not None:
                self.snap_begin_fn()
            self._stroke = [rc]
            self._raw_last = rc
            self._update_preview()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        pos = mouse_pos(ev)
        if self._panning:
            d = ev.pos() - self._pan_start
            self._pan_start = ev.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        rc = self.scene_rc(pos)
        self._hover_rc = rc
        self.cursorMoved.emit(rc[0], rc[1])
        self._move_cursor_circle(self.mapToScene(pos.toPoint()))

        if self._line_anchor is not None:
            self._update_line_preview(rc)
            return
        if self.tool == Tool.PATH and self._path_pts:
            self._update_path_preview()
            return

        if self._crop_anchor is not None:
            sp = self.mapToScene(pos.toPoint())
            x0, y0 = self._crop_anchor
            self.crop_rect_item.setRect(
                min(x0, sp.x()), min(y0, sp.y()), abs(sp.x() - x0), abs(sp.y() - y0)
            )
            return

        if self._stroke:
            raw = rc
            if self._raw_last is not None and np.linalg.norm(raw - self._raw_last) < 0.5:
                return
            point = raw
            if self.snap_fn is not None and self.tool == Tool.PAINT and self._raw_last is not None:
                direction = raw - self._raw_last
                point = self.snap_fn(raw, direction)
            self._raw_last = raw
            self._stroke.append(np.asarray(point, dtype=np.float64))
            self._update_preview()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._panning and ev.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton):
            self._panning = False
            self._update_cursor_shape()
            return
        if ev.button() == Qt.MouseButton.LeftButton and self._crop_anchor is not None:
            rect = self.crop_rect_item.rect()
            self._cancel_crop_drag()
            H = int(self._scene.sceneRect().height())
            W = int(self._scene.sceneRect().width())
            r0 = max(int(np.floor(rect.top())), 0)
            r1 = min(int(np.ceil(rect.bottom())), H)
            c0 = max(int(np.floor(rect.left())), 0)
            c1 = min(int(np.ceil(rect.right())), W)
            if r1 - r0 >= 16 and c1 - c0 >= 16:  # ignore accidental tiny drags
                self.cropSelected.emit(r0, r1, c0, c1)
            return
        if ev.button() == Qt.MouseButton.LeftButton and self._line_anchor is not None:
            start = self._line_anchor
            self._line_anchor = None
            end = self.scene_rc(mouse_pos(ev))
            self.preview_item.setPath(QtGui.QPainterPath())
            if np.linalg.norm(end - start) >= 2.0:
                self.strokeFinished.emit(
                    np.asarray([start, end], dtype=np.float64), Tool.LINE
                )
            return
        if ev.button() == Qt.MouseButton.LeftButton and self.tool == Tool.PATH and self._image_set:
            self._path_pts.append(self.scene_rc(mouse_pos(ev)))
            self._update_path_preview()
            return
        if ev.button() == Qt.MouseButton.LeftButton and self._stroke:
            pts = np.asarray(self._stroke, dtype=np.float64)
            self._stroke = []
            self._raw_last = None
            self.preview_item.setPath(QtGui.QPainterPath())
            self.strokeFinished.emit(pts, self.tool)
            return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if self.tool == Tool.PATH and ev.button() == Qt.MouseButton.LeftButton:
            self.finish_path()
            return
        super().mouseDoubleClickEvent(ev)

    def leaveEvent(self, ev):
        self.cursor_item.setVisible(False)
        super().leaveEvent(ev)

    # ---------------- drawing helpers ----------------

    def _cancel_crop_drag(self) -> None:
        self._crop_anchor = None
        self.crop_rect_item.setVisible(False)

    def _move_cursor_circle(self, scene_pos) -> None:
        if self.tool in (Tool.SELECT, Tool.CROP) or not self._image_set:
            self.cursor_item.setVisible(False)
            return
        r = self.brush_radius
        self.cursor_item.setRect(scene_pos.x() - r, scene_pos.y() - r, 2 * r, 2 * r)
        self.cursor_item.setVisible(True)

    def _preview_pen(self) -> QtGui.QPen:
        color = _PREVIEW_COLORS.get(self.tool)
        if color is None:
            if self.pending_color_fn is not None:
                color = self.pending_color_fn()
                color.setAlpha(160)
            else:
                color = QtGui.QColor(255, 255, 255, 140)
        pen = QtGui.QPen(color, 2 * self.brush_radius)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        return pen

    def _update_line_preview(self, end_rc: np.ndarray) -> None:
        if self._line_anchor is None:
            return
        path = QtGui.QPainterPath()
        path.moveTo(self._line_anchor[1] + 0.5, self._line_anchor[0] + 0.5)
        path.lineTo(end_rc[1] + 0.5, end_rc[0] + 0.5)
        self.preview_item.setPen(self._preview_pen())
        self.preview_item.setPath(path)

    def _update_path_preview(self) -> None:
        path = QtGui.QPainterPath()
        if self._path_pts:
            p0 = self._path_pts[0]
            path.moveTo(p0[1] + 0.5, p0[0] + 0.5)
            for p in self._path_pts[1:]:
                path.lineTo(p[1] + 0.5, p[0] + 0.5)
            if self._hover_rc is not None:
                path.lineTo(self._hover_rc[1] + 0.5, self._hover_rc[0] + 0.5)
            if len(self._path_pts) == 1 and self._hover_rc is None:
                path.lineTo(p0[1] + 0.5001, p0[0] + 0.5001)
        self.preview_item.setPen(self._preview_pen())
        self.preview_item.setPath(path)

    def _update_preview(self) -> None:
        if not self._stroke:
            return
        path = QtGui.QPainterPath()
        p0 = self._stroke[0]
        path.moveTo(p0[1] + 0.5, p0[0] + 0.5)
        for p in self._stroke[1:]:
            path.lineTo(p[1] + 0.5, p[0] + 0.5)
        if len(self._stroke) == 1:
            path.lineTo(p0[1] + 0.5001, p0[0] + 0.5001)
        self.preview_item.setPen(self._preview_pen())
        self.preview_item.setPath(path)
