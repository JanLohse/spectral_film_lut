"""Regression tests for controls disabled by the active LUT pipeline."""

from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest
from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QCheckBox, QWidget

from spectral_film_lut import KODAK_2302, KODAK_2383, KODAK_5207, KODAK_5222, KODAK_PORTRA_400
from spectral_film_lut.film_spectral import FilmSpectral
from spectral_film_lut.ui.control_state import CONTROL_DISABLE_RULES, ControlContext
from spectral_film_lut.ui.filmstock_selector import FilmStockSelector
from spectral_film_lut.ui.main_window import MainWindow
from spectral_film_lut.ui.theme import BASE_COLOR, THEME
from spectral_film_lut.ui.widgets.controls import (
    BaseSliderWidget,
    CoreGradientSlider,
    HoverLineEdit,
    WideComboBox,
)

pytestmark = pytest.mark.component

PIPELINE_CASES = [
    ("print", KODAK_2383.name, True, KODAK_5207.name),
    ("print", KODAK_2383.name, False, KODAK_5207.name),
    ("grain", KODAK_2383.name, True, KODAK_5207.name),
    ("negative", KODAK_2383.name, False, KODAK_5207.name),
    ("full", KODAK_2383.name, True, KODAK_5207.name),
    ("full", "None", False, KODAK_5207.name),
    ("full", "None", True, KODAK_5207.name),
    ("full", "None", False, KODAK_5222.name),
    ("full", "None", True, KODAK_5222.name),
    ("full", KODAK_2302.name, False, KODAK_5207.name),
]


def _get_application() -> QApplication:
    """Return the existing GUI application or create one for widget tests."""
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


@pytest.fixture(scope="module")
def main_window() -> Iterator[MainWindow]:
    """Create one small, reusable window for LUT and control tests."""
    app = _get_application()
    stocks = [
        FilmSpectral(KODAK_5207),
        FilmSpectral(KODAK_PORTRA_400),
        FilmSpectral(KODAK_5222),
        FilmSpectral(KODAK_2383),
        FilmSpectral(KODAK_2302),
    ]
    for stock in stocks:
        stock.color_checker = np.zeros((4, 6, 3), dtype=np.uint8)

    window = MainWindow({stock.name: stock for stock in stocks})
    window.lut_size.setValue(3)
    yield window
    window.threadpool.waitForDone()
    window.close()
    app.processEvents()


def _select_pipeline(
    window: MainWindow,
    mode: str,
    print_stock: str,
    apd_intermediate: bool,
    negative_stock: str,
) -> None:
    window.mode.setCurrentText(mode)
    window.print_selector.setCurrentText(print_stock)
    window.negative_selector.setCurrentText(negative_stock)
    window.apd_intermediate.setChecked(apd_intermediate)
    window.idealized_curve.setChecked(False)
    window.update_control_states()


def _control_context(window: MainWindow) -> ControlContext:
    negative_film = window.filmstocks[window.negative_selector.currentText()]
    print_name = window.print_selector.currentText()
    print_film = window.filmstocks[print_name]
    output_film = print_film if print_film is not None else negative_film
    return ControlContext(
        mode=window.mode.currentText(),
        has_print_film=print_film is not None,
        inversion="Inversion" in print_name,
        apd_intermediate=window.apd_intermediate.isChecked(),
        idealized_curve=window.idealized_curve.isChecked(),
        negative_density_measure=negative_film.density_measure,
        output_density_measure=output_film.density_measure,
    )


def _generate_lut(window: MainWindow) -> np.ndarray:
    lut = window.generate_lut(cube=False)
    assert isinstance(lut, np.ndarray)
    return lut


@contextmanager
def _changed_control(widget: QWidget) -> Generator[None, None, None]:
    """Temporarily change a control value without triggering other UI callbacks."""
    signal_source: QObject = widget.film_combo if isinstance(widget, FilmStockSelector) else widget
    was_blocked = signal_source.blockSignals(True)
    restore: Callable[[], None] | None = None

    try:
        if isinstance(widget, FilmStockSelector):
            original = widget.currentText()
            combo = widget.film_combo
            restore = partial(widget.setCurrentText, original)
            combo.setCurrentIndex((combo.currentIndex() + 1) % combo.count())
            assert widget.currentText() != original
        elif isinstance(widget, WideComboBox):
            original = widget.currentText()
            restore = partial(widget.setCurrentText, original)
            widget.setCurrentIndex((widget.currentIndex() + 1) % widget.count())
            assert widget.currentText() != original
        elif isinstance(widget, QCheckBox):
            original = widget.checkState()
            restore = partial(widget.setCheckState, original)
            widget.setCheckState(
                Qt.CheckState.Unchecked
                if original == Qt.CheckState.Checked
                else Qt.CheckState.Checked
            )
        elif isinstance(widget, BaseSliderWidget):
            original = widget.getValue()
            restore = partial(widget.setValue, original)
            step = max(abs(original) * 0.1, 1.0)
            for value in (original + step, original - step):
                widget.setValue(value)
                if widget.getValue() != original:
                    break
            assert widget.getValue() != original
        else:
            raise AssertionError(f"Unsupported control: {type(widget).__name__}")

        yield
    finally:
        if restore is not None:
            restore()
        signal_source.blockSignals(was_blocked)


def test_disabled_rules_are_lut_invariant(main_window: MainWindow) -> None:
    """Every disabled control stays disabled and leaves generated LUTs unchanged."""
    for mode, print_stock, apd_intermediate, negative_stock in PIPELINE_CASES:
        _select_pipeline(main_window, mode, print_stock, apd_intermediate, negative_stock)
        context = _control_context(main_window)
        disabled = {name for name, rule in CONTROL_DISABLE_RULES.items() if rule(context)}
        for name in CONTROL_DISABLE_RULES:
            widget = getattr(main_window, name)
            assert widget.isEnabled() is (name not in disabled), name
            label = main_window._control_labels.get(id(widget))
            if label is not None:
                assert label.isEnabled() is (name not in disabled), name

        baseline = _generate_lut(main_window)
        for name in disabled:
            with _changed_control(getattr(main_window, name)):
                changed = _generate_lut(main_window)
            np.testing.assert_allclose(changed, baseline, rtol=0, atol=1e-6, err_msg=name)


@pytest.mark.parametrize(
    ("print_stock", "apd_intermediate", "inversion"),
    [
        ("None", True, False),
        ("Inversion (ACES like)", False, True),
    ],
)
def test_printer_lights_remain_active_when_they_affect_output(
    main_window: MainWindow,
    print_stock: str,
    apd_intermediate: bool,
    inversion: bool,
) -> None:
    """Keep printer lights available in APD output and inversion mode."""
    _select_pipeline(
        main_window,
        "full",
        print_stock,
        apd_intermediate,
        KODAK_5207.name,
    )
    context = _control_context(main_window)
    assert context.inversion is inversion
    assert not CONTROL_DISABLE_RULES["red_light"](context)

    baseline = _generate_lut(main_window)
    with _changed_control(main_window.red_light):
        changed = _generate_lut(main_window)
    assert not np.allclose(changed, baseline, rtol=0, atol=1e-6)


def test_non_apd_grain_characteristic_controls_remain_active(main_window: MainWindow) -> None:
    """Ensure grain-mode dye controls still change non-APD LUT output."""
    _select_pipeline(main_window, "grain", "None", False, KODAK_5207.name)
    baseline = _generate_lut(main_window)
    context = _control_context(main_window)

    for name in ("dye_inhibition", "color_masking"):
        assert not CONTROL_DISABLE_RULES[name](context)
        with _changed_control(getattr(main_window, name)):
            changed = _generate_lut(main_window)
        assert not np.allclose(changed, baseline, rtol=0, atol=1e-6)


@pytest.mark.parametrize("control", ["slider", "combo", "line_edit", "checkbox"])
def test_disabled_controls_are_visibly_muted(control: str) -> None:
    """Render custom and stylesheet-based controls differently when disabled."""
    app = _get_application()
    previous_style = app.styleSheet()
    app.setStyleSheet(THEME)
    if control == "slider":
        widget = CoreGradientSlider()
    elif control == "combo":
        widget = WideComboBox()
        widget.addItems(["Enabled value"])
    elif control == "line_edit":
        widget = HoverLineEdit("Enabled value")
    else:
        widget = QCheckBox("Enabled value")

    try:
        widget.resize(180, 32)
        widget.show()
        app.processEvents()
        enabled_image = widget.grab().toImage()

        widget.setEnabled(False)
        app.processEvents()
        disabled_image = widget.grab().toImage()
    finally:
        widget.close()
        app.setStyleSheet(previous_style)

    assert any(
        enabled_image.pixelColor(x, y) != disabled_image.pixelColor(x, y)
        for x in range(enabled_image.width())
        for y in range(enabled_image.height())
    )
    if isinstance(widget, CoreGradientSlider):
        assert disabled_image.pixelColor(widget.width() // 2 - 5, widget.height() // 2) == QColor(
            BASE_COLOR
        )
