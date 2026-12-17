"""The main GUI implementation."""

import logging
import math
import os
import time
from functools import lru_cache

import imageio.v3 as iio
import numpy as np
from PySide6.QtCore import QSize, Qt, QThreadPool
from PySide6.QtGui import QAction, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from spectral_film_lut import BASE_DIR, __version__
from spectral_film_lut.core.utils import apply_lut_tetrahedral_int, create_lut
from spectral_film_lut.ui.control_state import (
    CONTROL_DISABLE_RULES,
    ControlContext,
    disabled_controls,
)
from spectral_film_lut.ui.filmstock_selector import FilmStockSelector
from spectral_film_lut.ui.grain_generation import ExportGrainDialog
from spectral_film_lut.ui.panels import (
    build_export_panel,
    build_filmstock_panel,
    build_preview_and_source_panel,
)
from spectral_film_lut.ui.state import collect_lut_settings
from spectral_film_lut.ui.theme import BASE_COLOR, BORDER_RADIUS
from spectral_film_lut.ui.widgets.controls import (
    AboutDialog,
    FileSelector,
    ModeSelector,
    Slider,
    SliderLog,
    WideComboBox,
    Worker,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=8)
def _load_image_data(src):
    logger.info("Loading image %s", src)
    image = iio.imread(src)
    if image.dtype == np.uint8:
        image = image.astype(np.uint16) * 255
    return image


class MainWindow(QMainWindow):
    """The main window of Raw2Film."""

    mode: ModeSelector
    input_colorspace_selector: WideComboBox
    negative_selector: FilmStockSelector
    output_gamut: WideComboBox
    output_gamma: WideComboBox
    print_selector: FilmStockSelector
    image_selector: FileSelector
    projector_kelvin: SliderLog
    inversion_gamma: Slider
    exp_comp: Slider
    exp_wb: SliderLog
    tint: Slider
    push_pull: Slider
    dye_inhibition: Slider
    red_light: Slider
    green_light: Slider
    blue_light: Slider
    lut_size: Slider
    shadow_comp: Slider
    color_masking: Slider
    idealized_curve: QCheckBox
    white_clip: QCheckBox
    white_balance: QCheckBox
    link_lights: QCheckBox
    sat_adjust: Slider
    adx_scale: WideComboBox
    apd_intermediate: QCheckBox
    filter_mode: WideComboBox
    spectral_upsampling_method: WideComboBox
    image: QLabel

    def __init__(self, filmstocks) -> None:
        """Initialize the main window and its controls."""
        super().__init__()

        self.setWindowTitle(f"Spectral Film LUT {__version__}")

        icon = QIcon()
        for size in [256, 128, 64, 48, 32, 16]:
            path = f"{BASE_DIR}/resources/spectral_film_lut_{size}.png"
            icon.addFile(path, QSize(size, size))

        self.setWindowIcon(icon)

        self.filmstocks = filmstocks
        self._control_labels: dict[int, QLabel] = {}

        pagelayout = QHBoxLayout()
        left_layout = QVBoxLayout()
        widget = QWidget()
        widget.setSizePolicy(QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed))
        sidelayout = QGridLayout()
        widget.setLayout(sidelayout)
        widget.setObjectName("sidelayout")
        widget.setStyleSheet(
            f"#sidelayout {{background-color: {BASE_COLOR}; border-radius: {BORDER_RADIUS};}}"
        )
        sidelayout.setAlignment(Qt.AlignmentFlag.AlignBottom)

        pagelayout.addLayout(left_layout)
        pagelayout.addWidget(widget, alignment=Qt.AlignmentFlag.AlignBottom)

        self.side_counter = -1

        def add_option(control, name=None, default=None, setter=None, tool_tip=None) -> None:
            self.side_counter += 1
            sidelayout.addWidget(control, self.side_counter, 1)

            label = QLabel(name)
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            sidelayout.addWidget(label, self.side_counter, 0)
            if name is not None:
                self._control_labels[id(control)] = label
            if default is not None and setter is not None:
                label.mouseDoubleClickEvent = lambda *args: setter(default)
                setter(default)
            if tool_tip is not None:
                label.setToolTip(tool_tip)
                control.setToolTip(tool_tip)

        build_preview_and_source_panel(self, left_layout, add_option)
        build_filmstock_panel(self, add_option)
        build_export_panel(self, add_option)
        left_layout.insertWidget(0, self.mode)

        self.input_colorspace_selector.currentTextChanged.connect(self.parameter_changed)
        self.negative_selector.currentTextChanged.connect(self.control_state_changed)
        self.negative_selector.currentTextChanged.connect(self.parameter_changed)
        self.output_gamut.currentTextChanged.connect(self.parameter_changed)
        self.output_gamma.currentTextChanged.connect(self.parameter_changed)
        self.print_selector.currentTextChanged.connect(self.control_state_changed)
        self.print_selector.currentTextChanged.connect(self.parameter_changed)
        self.image_selector.textChanged.connect(self.parameter_changed)
        self.projector_kelvin.valueChanged.connect(self.parameter_changed)
        self.inversion_gamma.valueChanged.connect(self.parameter_changed)
        self.exp_comp.valueChanged.connect(self.parameter_changed)
        self.exp_wb.valueChanged.connect(self.parameter_changed)
        self.tint.valueChanged.connect(self.parameter_changed)
        self.push_pull.valueChanged.connect(self.parameter_changed)
        self.dye_inhibition.valueChanged.connect(self.parameter_changed)
        self.red_light.valueChanged.connect(self.lights_changed)
        self.green_light.valueChanged.connect(self.lights_changed)
        self.blue_light.valueChanged.connect(self.lights_changed)
        self.lut_size.valueChanged.connect(self.parameter_changed)
        self.shadow_comp.valueChanged.connect(self.parameter_changed)
        self.color_masking.valueChanged.connect(self.parameter_changed)
        self.idealized_curve.stateChanged.connect(self.control_state_changed)
        self.idealized_curve.stateChanged.connect(self.parameter_changed)
        self.white_clip.stateChanged.connect(self.parameter_changed)
        self.white_balance.stateChanged.connect(self.parameter_changed)
        self.mode.currentTextChanged.connect(self.control_state_changed)
        self.mode.currentTextChanged.connect(self.parameter_changed)
        self.sat_adjust.valueChanged.connect(self.parameter_changed)
        self.adx_scale.currentTextChanged.connect(self.parameter_changed)
        self.apd_intermediate.stateChanged.connect(self.control_state_changed)
        self.apd_intermediate.stateChanged.connect(self.parameter_changed)
        self.filter_mode.currentTextChanged.connect(self.parameter_changed)
        self.spectral_upsampling_method.currentTextChanged.connect(self.parameter_changed)

        widget = QWidget()
        widget.setLayout(pagelayout)
        self.setCentralWidget(widget)

        self.resize(QSize(1024, 512))

        self.waiting = False
        self.running = False

        self.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)

        about_action = QAction("About This App", self)
        about_action.triggered.connect(self.show_about)
        self.addAction(about_action)

        self.threadpool = QThreadPool()
        self.update_control_states()

    def resizeEvent(self, event) -> None:
        """Refresh the preview after the window is resized."""
        self.update_preview()
        super().resizeEvent(event)

    def generate_lut(self, name="temp", cube=True):
        """Generate a LUT using the current UI settings."""
        settings = collect_lut_settings(self)
        kwargs = settings.create_kwargs(name=name, cube=cube)
        return create_lut(**kwargs)

    def lights_changed(self, value) -> None:
        """Apply a light setting change and refresh the preview."""
        if self.link_lights.isChecked():
            if (
                value
                == self.red_light.getPosition()
                == self.green_light.getPosition()
                == self.blue_light.getPosition()
            ):
                self.parameter_changed()

            else:
                self.red_light.setValue(value)

                self.green_light.setValue(value)

                self.blue_light.setValue(value)

                self.parameter_changed()

        else:
            self.parameter_changed()

    def control_state_changed(self) -> None:
        """Refresh control availability when pipeline settings change."""
        self.update_control_states()

    def update_control_states(self) -> None:
        """Enable only controls used by the current LUT pipeline."""
        negative_film = self.filmstocks[self.negative_selector.currentText()]
        print_name = self.print_selector.currentText()
        print_film = self.filmstocks[print_name]
        has_print_film = print_film is not None
        output_film = print_film if has_print_film else negative_film
        context = ControlContext(
            mode=self.mode.currentText(),
            has_print_film=has_print_film,
            inversion="Inversion" in print_name,
            apd_intermediate=self.apd_intermediate.isChecked(),
            idealized_curve=self.idealized_curve.isChecked(),
            negative_density_measure=negative_film.density_measure,
            output_density_measure=output_film.density_measure,
        )
        disabled = disabled_controls(context)
        for control in CONTROL_DISABLE_RULES:
            widget = getattr(self, control)
            enabled = control not in disabled
            widget.setEnabled(enabled)
            label = self._control_labels.get(id(widget))
            if label is not None:
                label.setEnabled(enabled)

    def print_output(self, s) -> None:
        """Handle print output notifications."""
        return

    def update_finished(self) -> None:
        """Allow preview updates to run after the worker finishes."""
        self.running = False
        if self.waiting:
            self.waiting = False
            self.parameter_changed()

    def progress_fn(self, n) -> None:
        """Handle preview progress updates."""
        return

    def parameter_changed(self) -> None:
        """Queue a preview refresh when a parameter changes."""
        if self.running:
            self.waiting = True
            return
        else:
            self.running = True
        worker = Worker(self.update_preview)
        worker.signals.finished.connect(self.update_finished)
        worker.signals.progress.connect(self.progress_fn)

        self.threadpool.start(worker)

    def load_image_data(self, src):
        """Load and normalize image data from a source path."""
        return _load_image_data(src)

    def update_preview(self, *args, **kwargs) -> None:
        """Apply the current LUT and update the preview image."""
        if self.image_selector.currentText() == "" or not os.path.isfile(
            self.image_selector.currentText()
        ):
            return

        src = self.image_selector.currentText()
        start = None
        if logger.isEnabledFor(logging.DEBUG):
            start = time.perf_counter()
            logger.debug("Updating preview (source=%s)", src)
        lut = self.generate_lut(cube=False)

        image = self.load_image_data(src)
        height, width, _ = image.shape
        image_widget_size = self.image.size() * self.devicePixelRatioF()
        height_target = image_widget_size.height()
        width_target = image_widget_size.width()
        target_ratio = width_target / height_target
        image_ratio = width / height
        if target_ratio > image_ratio:
            scale_factor = min(height_target / height, 1)
        else:
            scale_factor = min(width_target / width, 1)
        scale_factor = math.floor(1 / scale_factor)
        image = image[::scale_factor, ::scale_factor, :]
        height, width, _ = image.shape
        lut = (lut * (2**8 - 1)).astype(np.uint8)
        image = apply_lut_tetrahedral_int(image, lut)

        image = QImage(
            memoryview(image), width, height, 3 * width, QImage.Format.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(image)

        scaled_pixmap = pixmap.scaled(
            image_widget_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        scaled_pixmap.setDevicePixelRatio(self.devicePixelRatioF())

        self.image.setPixmap(scaled_pixmap)
        if start is not None:
            logger.debug("Applied LUT to %s in %.2f seconds", src, time.perf_counter() - start)

    def save_lut(self) -> None:
        """Generate and save a LUT to a user-selected file."""
        mode = self.mode.currentText()
        size = f"{self.lut_size.getValue():.0f}"

        parts = {
            "full": [
                self.negative_selector.currentText(),
                self.print_selector.currentText(),
                self.input_colorspace_selector.currentText(),
                size,
            ],
            "negative": [
                self.negative_selector.currentText(),
                self.input_colorspace_selector.currentText(),
                size,
            ],
            "print": [
                self.print_selector.currentText(),
                "print",
                size,
            ],
            "grain": [
                self.negative_selector.currentText(),
                "grain",
                size,
            ],
        }

        default_name = "_".join(parts[mode]).replace(" ", "-")

        filename, ok = QFileDialog.getSaveFileName(self, "Save LUT", default_name, ".cube")

        if ok:
            self.generate_lut(filename)

    def export_noise(self) -> None:
        """Open the film-grain export dialog."""
        dialog = ExportGrainDialog(self)
        dialog.exec()

    def show_about(self) -> None:
        """Display application links and project information."""
        app_links = {
            "GitHub Page": "https://github.com/JanLohse/spectral_film_lut",
            "PyPI Page": "https://pypi.org/project/spectral_film_lut/",
            "Documentation": "https://janlohse.github.io/spectral_film_lut",
        }

        about_box = AboutDialog(
            parent=self,
            app_name="Spectral Film LUT",
            version=__version__,
            author="Jan Lohse",
            year="2026",
            license_type="MIT License",
            links=app_links,
        )
        about_box.exec()
