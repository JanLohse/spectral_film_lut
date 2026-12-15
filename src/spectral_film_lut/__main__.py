"""Application entry point for Spectral Film LUT."""

import ctypes
import multiprocessing
import sys

from PySide6.QtCore import QSize
from PySide6.QtGui import QIcon

from spectral_film_lut import BASE_DIR, __version__
from spectral_film_lut.logging_config import setup_logging
from spectral_film_lut.ui.splash import launch_splash_screen


def run(exit_immediately: bool = False) -> None:
    """Start the application and load the main window."""
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("jan_lohse.spectral_film_lut")

    app, splash_screen = launch_splash_screen("Spectral Film LUT", __version__)
    app.setApplicationName("Spectral Film LUT")
    app.setOrganizationName("JanLohse")
    setup_logging()

    icon = QIcon()
    for size in [256, 128, 64, 48, 32, 16]:
        path = f"{BASE_DIR}/resources/spectral_film_lut_{size}.png"
        icon.addFile(path, QSize(size, size))

    app.setWindowIcon(icon)

    from spectral_film_lut.data.film_loader import load_ui
    from spectral_film_lut.ui import MainWindow

    load_ui(MainWindow, splash_screen, app, exit_immediately=exit_immediately)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run()
