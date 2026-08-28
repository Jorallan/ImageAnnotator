"""PyQt6 / PyQt5 compatibility shim and shared style tokens.

The app prefers PyQt6 but runs unmodified on PyQt5 >= 5.15 (scoped enum
access like Qt.MouseButton.LeftButton works on both). Only the handful of
symbols that moved between the two are re-exported here.

The style tokens keep spacing and type consistent across the panels. Font
sizes are relative (em), so the app follows the user's system text scaling
instead of pinning pixel sizes.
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

# --- style tokens -----------------------------------------------------------
PAD = 6  # base spacing unit; widget margins are multiples of it
CAPTION_CSS = "color: palette(mid); font-size: 0.85em;"
HINT_CSS = "color: palette(mid); font-style: italic; font-size: 0.85em;"


def contrasting_text(bg: "QtGui.QColor") -> "QtGui.QColor":
    """Black or white, whichever has more contrast against `bg` (WCAG relative
    luminance). Keeps status colours legible without hand-tuning each pair."""

    def channel(c: float) -> float:
        c /= 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = (
        0.2126 * channel(bg.red())
        + 0.7152 * channel(bg.green())
        + 0.0722 * channel(bg.blue())
    )
    # contrast vs white is 1.05/(L+0.05); vs black is (L+0.05)/0.05
    return QtGui.QColor(0, 0, 0) if (lum + 0.05) / 0.05 > 1.05 / (lum + 0.05) else QtGui.QColor(255, 255, 255)


def mouse_pos(event) -> QtCore.QPointF:
    """Float local position of a mouse event on both bindings."""
    if hasattr(event, "position"):
        return event.position()
    return event.localPos()
