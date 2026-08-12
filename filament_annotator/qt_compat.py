"""PyQt6 / PyQt5 compatibility shim.

The app prefers PyQt6 but runs unmodified on PyQt5 >= 5.15 (scoped enum
access like Qt.MouseButton.LeftButton works on both). Only the handful of
symbols that moved between the two are re-exported here.
"""

from __future__ import annotations

try:
    from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: F401
    from PyQt6.QtGui import QAction, QShortcut  # noqa: F401

    QT6 = True
except ImportError:  # pragma: no cover - exercised only on PyQt5 installs
    from PyQt5 import QtCore, QtGui, QtWidgets  # noqa: F401
    from PyQt5.QtWidgets import QAction, QShortcut  # noqa: F401

    QT6 = False

Qt = QtCore.Qt


def mouse_pos(event) -> QtCore.QPointF:
    """Float local position of a mouse event on both bindings."""
    if hasattr(event, "position"):
        return event.position()
    return event.localPos()
