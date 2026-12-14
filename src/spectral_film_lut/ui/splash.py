"""The splash screen shown at boot."""

import ctypes
import logging
import sys
from ctypes import wintypes
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QProgressBar, QVBoxLayout, QWidget

logger = logging.getLogger(__name__)

PROGRESS_BACKGROUND = "#2d2d2d"
PROGRESS_COLOR = "#dddddd"
BACKGROUND_COLOR = "#272727"
TEXT_PRIMARY = "#dddddd"
BUTTON_RADIUS = 6


class SplashScreen(QWidget):
    """Application splash screen with a progress bar."""

    def __init__(self, name, version, total_items=100) -> None:
        """Initialize the splash screen with application and progress labels."""
        super().__init__()
        self.setWindowTitle(f"{name} {version}")
        self.setFixedSize(400, 180)
        self.setWindowFlags(Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.CoverWindow)
        self.setWindowModality(Qt.WindowModality.ApplicationModal)

        # Background color
        self.setStyleSheet(f"background-color: {BACKGROUND_COLOR}; color: {TEXT_PRIMARY};")

        # Layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        # Heading label
        self.heading = QLabel(name)
        self.heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.heading.setStyleSheet("font-weight: bold; font-size: 18px;")

        # Sub-label
        self.label = QLabel("Starting up...")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("font-size: 13px;")

        # Progress bar
        self.total_items = total_items
        self.progress = QProgressBar()
        self.progress.setRange(0, total_items)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)

        self.update_style_sheet(0)

        layout.addWidget(self.heading)
        layout.addWidget(self.label)
        layout.addWidget(self.progress)

        self.show()
        QApplication.processEvents()

    def update_style_sheet(self, progress, colour=None) -> None:
        """Update the progress bar colors for the current loading stage."""
        # Style the progress bar
        if colour is not None and progress:
            progress_color = colour.convert((0.5, 0.08, progress), "Oklch", "Hexadecimal")
        else:
            progress_color = "transparent"
        self.progress.setStyleSheet(f"""
            QProgressBar {{
                border-radius: {BUTTON_RADIUS}px;
                text-align: center;
                background-color: {PROGRESS_BACKGROUND};
                height: 16px;  /* thicker bar */
                color: {TEXT_PRIMARY};
            }}
            QProgressBar::chunk {{
                background-color: {progress_color};
                border-radius: {BUTTON_RADIUS}px;
            }}
        """)

    def set_total_items(self, total_items) -> None:
        """Set the number of items in the loading operation."""
        self.progress.setRange(0, total_items)

    def update(self, *args: Any) -> None:
        """Update progress or request a normal QWidget repaint."""
        if len(args) != 4 or not isinstance(args[2], str):
            super().update(*args)
            return

        current, total, name, colour = args
        self.progress.setValue(current)
        self.update_style_sheet(current / self.total_items, colour=colour)
        self.label.setText(f"Loading {name} ({current}/{total})")
        QApplication.processEvents()


DWMWA_USE_IMMERSIVE_DARK_MODE = 20


def set_dark_title_bar(hwnd) -> None:
    """Activates the dark mode for a window on Windows so that the title bar is dark."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return
    value = ctypes.c_int(1)
    windll.dwmapi.DwmSetWindowAttribute(
        wintypes.HWND(hwnd),
        wintypes.DWORD(DWMWA_USE_IMMERSIVE_DARK_MODE),
        ctypes.byref(value),
        ctypes.sizeof(value),
    )


class DarkApp(QApplication):
    """An application that ensures all windows are rendered in a dark theme on Windows."""

    def notify(self, receiver, event):
        """Apply the dark title-bar setting to newly shown windows."""
        result = super().notify(receiver, event)
        if (
            event.type() == event.Type.Show
            and isinstance(receiver, QWidget)
            and receiver.isWindow()
        ):
            try:
                hwnd = int(receiver.winId())
                set_dark_title_bar(hwnd)
            except Exception:
                logger.debug("Could not apply dark title bar settings.", exc_info=True)
        return result


def launch_splash_screen(name, version):
    """Create the splash screen and start its application."""
    if sys.platform == "win32":
        app = DarkApp(sys.argv)
    else:
        app = QApplication(sys.argv)

    splash_screen = SplashScreen(name, version)

    return app, splash_screen
