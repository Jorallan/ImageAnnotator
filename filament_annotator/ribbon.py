"""Ribbon-style command bar: tabs of labelled action groups (v2 UI)."""

from __future__ import annotations

from .qt_compat import Qt, QtCore, QtGui, QtWidgets


class RibbonGroup(QtWidgets.QWidget):
    """A cluster of tool buttons with a caption underneath."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 2, 6, 0)
        outer.setSpacing(1)
        self.row = QtWidgets.QHBoxLayout()
        self.row.setSpacing(2)
        outer.addLayout(self.row)
        outer.addStretch(1)
        caption = QtWidgets.QLabel(title)
        caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        caption.setStyleSheet("color: palette(mid); font-size: 10px;")
        outer.addWidget(caption)

    def add_action(self, action) -> QtWidgets.QToolButton:
        btn = QtWidgets.QToolButton()
        btn.setDefaultAction(action)
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        btn.setAutoRaise(True)
        btn.setMinimumHeight(34)
        btn.setStyleSheet("QToolButton { padding: 4px 8px; }")
        self.row.addWidget(btn)
        return btn

    def add_widget(self, w: QtWidgets.QWidget) -> None:
        self.row.addWidget(w)


class RibbonBar(QtWidgets.QTabWidget):
    """Tabbed command bar placed above the canvas (Home / Annotate / ...)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDocumentMode(True)
        self.setMaximumHeight(112)

    def add_ribbon_tab(self, name: str) -> QtWidgets.QHBoxLayout:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(page)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(0)
        self.addTab(page, name)
        page._ribbon_layout = lay
        return lay

    def add_group(self, tab_layout: QtWidgets.QHBoxLayout, title: str, actions) -> RibbonGroup:
        group = RibbonGroup(title)
        for a in actions:
            group.add_action(a)
        tab_layout.addWidget(group)
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.Shape.VLine)
        sep.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
        tab_layout.addWidget(sep)
        return group

    def finish_tab(self, tab_layout: QtWidgets.QHBoxLayout) -> None:
        tab_layout.addStretch(1)
