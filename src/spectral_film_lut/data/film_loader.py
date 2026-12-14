"""A helper function to load film stocks with a dynamic loading bar."""

import sys
from collections.abc import Callable

import colour
from PySide6.QtWidgets import QApplication, QMainWindow

from spectral_film_lut import FILM_STOCKS
from spectral_film_lut.film_spectral import FilmSpectral
from spectral_film_lut.ui.splash import SplashScreen
from spectral_film_lut.ui.theme import THEME


def load_filmstocks(
    progress_callback: Callable[[int, int, str], None],
    gray_value: float | None = None,
) -> dict[str, FilmSpectral]:
    """Load all film stock data and report progress."""
    result = []
    total = len(FILM_STOCKS)
    for i, film_stock in enumerate(FILM_STOCKS, start=1):
        instance = FilmSpectral(film_stock, gray_value=gray_value)
        if result and instance.stage == "print" and instance.density_measure == "status_a":
            instance.set_color_checker(negative=result[0])
        else:
            instance.set_color_checker()
        result.append(instance)
        progress_callback(i, total, film_stock.name)
    return {stock.name: stock for stock in result}


def load_ui(
    main_window: Callable[[dict[str, FilmSpectral]], QMainWindow],
    splash_screen: SplashScreen,
    app: QApplication,
    gray_value: float | None = None,
    exit_immediately: bool = False,
) -> None:
    """Load UI elements for the application."""
    app.setStyleSheet(THEME)

    def update_progress(current: int, total: int, name: str) -> None:
        splash_screen.update(current, total, name, colour)

    splash_screen.set_total_items(len(FILM_STOCKS))

    loaded_filmstocks = load_filmstocks(update_progress, gray_value)

    window = main_window(loaded_filmstocks)

    window.show()
    splash_screen.close()

    if exit_immediately:
        from PySide6.QtCore import QTimer

        QTimer.singleShot(1000, app.quit)

    sys.exit(app.exec())
