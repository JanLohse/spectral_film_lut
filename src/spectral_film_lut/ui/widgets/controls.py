"""Additional GUI objects used by Spectral Film LUT."""

import logging
import math
import traceback
from pathlib import Path

import colour
import numpy as np
from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QObject,
    QPointF,
    QPropertyAnimation,
    QRect,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QWidget,
)

from spectral_film_lut.ui.theme import (
    BACKGROUND_COLOR,
    BASE_COLOR,
    BORDER_RADIUS,
    CHECKED_COLOR,
    HOVER_COLOR,
    HOVER_DURATION,
    LINEEDIT_COLOR,
    OUTLINE_COLOR,
    PRESS_DURATION,
    PRESSED_COLOR,
    TEXT_DISABLED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

logger = logging.getLogger(__name__)


class RoundedScrollArea(QScrollArea):
    """A QScrollArea with rounded corners."""

    def __init__(self, radius=None, *args, **kwargs) -> None:
        """Initialize the rounded scroll area."""
        super().__init__(*args, **kwargs)
        if radius is None:
            radius = BORDER_RADIUS
        self.radius = radius
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)


class WideComboBox(QComboBox):
    """A combo box with animated hover and expanded and styled frame."""

    def __init__(self, parent=None, base_color=None) -> None:
        """Initialize the styled combo box."""
        super().__init__(parent)

        # Colors (tweak these)
        if base_color is None:
            base_color = BASE_COLOR
        self._base_color = QColor(base_color)  # normal
        self._hover_color = QColor(HOVER_COLOR)  # hover
        self._pressed_color = QColor(PRESSED_COLOR)  # pressed

        # Current color property used by animation
        self._base_text_color = QColor(TEXT_PRIMARY)  # Normal text
        self._pressed_text_color = QColor(
            TEXT_SECONDARY
        )  # Pressed text color (slightly lighter or darker if you like)

        # Track current colors
        self._color = QColor(self._base_color)
        self._text_color = QColor(self._base_text_color)

        # Background animation
        self._anim = QPropertyAnimation(self, b"color", self)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self.view().setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        popup = self.view().window()
        popup.setMaximumHeight(400)
        popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        popup.setStyleSheet(f"""
        QFrame {{
            background-color: {BACKGROUND_COLOR};
            border: 1px solid {OUTLINE_COLOR};
            border-radius: {BORDER_RADIUS}px;
        }}
        QAbstractItemView {{
            border: none;
        }}
        """)

        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))

    def showPopup(self) -> None:
        """Resize the popup to fit its items and display it."""
        # Measure the widest item text
        fm = QFontMetrics(self.view().font())
        max_width = max(fm.horizontalAdvance(self.itemText(i)) for i in range(self.count()))
        # Add some padding
        max_width += 30

        # Resize the popup view
        self.view().setMinimumWidth(max(self.width(), max_width))
        super().showPopup()

    def enterEvent(self, event) -> None:
        """Animate the combo box toward its hover color."""
        self._start_color_animation(self._hover_color, HOVER_DURATION // 2)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        """Animate the combo box toward its base color."""
        self._start_color_animation(self._base_color, HOVER_DURATION)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        """Animate the combo box toward its pressed color."""
        # Animate background quickly and change text color instantly
        self._start_color_animation(self._pressed_color, PRESS_DURATION)
        self._set_text_color(self._pressed_text_color)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        """Restore the combo box color after a mouse release."""
        # Restore background and text color depending on mouse position
        target_bg = self._hover_color if self.underMouse() else self._base_color
        self._start_color_animation(target_bg, PRESS_DURATION)
        self._set_text_color(self._base_text_color)
        super().mouseReleaseEvent(event)

    def _start_color_animation(self, target: QColor, duration: int) -> None:
        self._anim.stop()
        self._anim.setDuration(duration)
        self._anim.setStartValue(QColor(self._color))
        self._anim.setEndValue(QColor(target))
        self._anim.start()

    def getColor(self):
        """Return the current combo box color."""
        return self._color

    def setColor(self, color: QColor) -> None:
        """Set the combo box color."""
        self._color = QColor(color)
        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))

    color = Property(QColor, fget=getColor, fset=setColor)

    @staticmethod
    def _build_stylesheet(bg_color: QColor, text_color: QColor) -> str:
        bg = qcolor_to_rgba_string(bg_color)
        fg = qcolor_to_rgba_string(text_color)
        return f"""
        WideComboBox {{
            background-color: {bg};
            color: {fg};
        }}
        WideComboBox:disabled {{
            background-color: transparent;
            color: {TEXT_DISABLED};
        }}
        """

    def _set_text_color(self, color: QColor) -> None:
        """Instantly updates the text color (no animation)."""
        self._text_color = QColor(color)
        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))


class WorkerSignals(QObject):
    """Signals from a running worker thread.

    finished
        No data

    Error:
        tuple (exctype, value, traceback.format_exc())

    result
        object data returned from processing, anything

    progress
        float indicating % progress

    """

    finished = Signal()
    error = Signal(tuple)
    result = Signal(object)
    progress = Signal(float)


class Worker(QRunnable):
    """Worker thread.

    Inherits from QRunnable to handler worker thread setup, signals and wrap-up.

    :param callback: The function callback to run on this worker thread.
                     Supplied args and
                     kwargs will be passed through to the runner.
    :type callback: function
    :param args: Arguments to pass to the callback function
    :param kwargs: Keywords to pass to the callback function
    """

    def __init__(self, fn, *args, **kwargs) -> None:
        """Initialize the worker with a callback and arguments."""
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        # Add the callback to our kwargs
        self.kwargs["progress_callback"] = self.signals.progress

    @Slot()
    def run(self) -> None:
        """Execute the worker callback and emit its signals."""
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as error:
            callback_name = getattr(self.fn, "__qualname__", type(self.fn).__qualname__)
            logger.exception("Background worker callback %s failed", callback_name)
            self.signals.error.emit((type(error), error, traceback.format_exc()))
        else:
            self.signals.result.emit(result)
        finally:
            self.signals.finished.emit()


class FileSelector(QWidget):
    """A widget with a src line edit and a button to open a system file selector."""

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the file selector controls."""
        super().__init__(*args, **kwargs)
        layout = QHBoxLayout()
        self.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)

        file_browse = AnimatedButton("Browse")
        file_browse.setFixedWidth(55)
        file_browse.clicked.connect(self.open_file_dialog)
        self.filename_edit = HoverLineEdit()

        layout.addWidget(self.filename_edit)
        layout.addWidget(file_browse)

        self.textChanged = self.filename_edit.textChanged
        self.filetype = "Images (*.png *.jpg *)"
        self.setText = self.filename_edit.setText

        self.show()

    def open_file_dialog(self) -> None:
        """Open a file dialog and select the chosen path."""
        filename, _ = QFileDialog.getOpenFileName(self, "Select a File", "", self.filetype)
        if filename:
            path = Path(filename)
            self.filename_edit.setText(str(path))

    def currentText(self):
        """Return the currently selected file path."""
        return self.filename_edit.text()


class CoreGradientSlider(QSlider):
    """Handle internal Oklab gradients, hover micro-interactions.

    and dual-mode handle visual smoothing with scalable parameters.
    """

    def __init__(
        self,
        *args,
        reference_value=0,
        modern_design=True,
        continuous=True,
        base_color=BASE_COLOR,
        handle_color=TEXT_PRIMARY,
        **kwargs,
    ) -> None:
        """Initialize the gradient slider and its animations."""
        super().__init__(*args, **kwargs)
        self.gradient = None
        self.modern_design = modern_design
        self.continuous = continuous
        self.reference_value = reference_value

        # Theme Configuration Hooks
        self.base_color = QColor(base_color)
        self.handle_color = QColor(handle_color)

        # Geometry Parameters
        self.groove_thickness = 10 if self.modern_design else 4
        self.handle_width = 14
        self.horizontal_padding = self.handle_width // 2

        # Timing Parameters (in milliseconds)
        self.duration_hover = 150
        self.duration_glide_default = 180
        self.duration_glide_fast = 20
        self.duration_glide_precise = 80

        # Internal Animation States
        self._is_animating = False
        self.setRange(-100, 100)
        self.setValue(0)

        self._visualValue = float(self.value())
        self._lastEmittedValue = self.value()

        # Hover Micro-animation Setup
        self._hover = False
        self._hoverProgress = 0.0
        self.hover_anim = QPropertyAnimation(self, b"hoverProgress", self)
        self.hover_anim.setDuration(self.duration_hover)

        # Handle Glide Animation Setup
        self.scroll_anim = QPropertyAnimation(self, b"visualValue", self)
        self.scroll_anim.setDuration(self.duration_glide_default)
        self.scroll_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self.setMouseTracking(True)
        self.setStyleSheet("QSlider { background: transparent; }")

        # Fallback raw gradient values just in case `colour` isn't accessible right away
        try:
            self.set_color_gradient((0.3, 0.0, 0.0), (0.7, 0.0, 0.0))
        except NameError:
            # Fallback simple gradient if color library is missing during testing
            self.gradient = [(0.0, QColor("#300000")), (1.0, QColor("#700000"))]

    @Property(float)
    def hoverProgress(self):
        """Return the current hover animation progress."""
        return self._hoverProgress

    @hoverProgress.setter
    def hoverProgress(self, value) -> None:
        """Set the hover animation progress."""
        self._hoverProgress = value
        self.update()

    @Property(float)
    def visualValue(self):
        """Return the animated visual value."""
        return self._visualValue

    @Property(float)
    def _visualValue_prop(self):
        return self._visualValue

    @visualValue.setter
    def visualValue(self, value) -> None:
        """Set and synchronize the animated visual value."""
        self._visualValue = value

        if self.continuous:
            current_tick = round(self._visualValue)
            if current_tick != self._lastEmittedValue:
                self._lastEmittedValue = current_tick
                self._is_animating = True
                self.blockSignals(True)
                self.setValue(current_tick)
                self.blockSignals(False)
                self._is_animating = False
                self.valueChanged.emit(current_tick)

        self.update()

    def set_color_gradient(self, start_color, end_color, steps=10, blend_in_lab=True) -> None:
        """Set the slider's gradient between two colors."""
        if blend_in_lab:
            start_color = colour.convert(start_color, "Oklch", "Oklab")
            end_color = colour.convert(end_color, "Oklch", "Oklab")
        source = "Oklab" if blend_in_lab else "Oklch"
        self.gradient = [
            (
                x,
                QColor(
                    colour.convert(
                        start_color * (1 - x) + end_color * x,
                        source,
                        "Hexadecimal",
                    )
                ),
            )
            for x in np.linspace(0, 1, steps)
        ]
        self.update()

    def sliderChange(self, change) -> None:
        """Start glide animation when the slider value changes."""
        super().sliderChange(change)
        if change == QSlider.SliderChange.SliderValueChange:
            if self._is_animating:
                return

            target_value = float(self.value())
            self._kick_glide_animation(target_value)

    def mousePressEvent(self, event) -> None:
        """Handle a slider press and set the nearest value."""
        if event.button() == Qt.MouseButton.LeftButton:
            target_value = self._get_value_from_mouse(event)
            self.setSliderDown(True)

            if not self.continuous:
                self.blockSignals(True)
                self.setValue(target_value)
                self.blockSignals(False)
                self.valueChanged.emit(target_value)

            self._kick_glide_animation(float(target_value))
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        """Update the slider value while dragging."""
        if self.isSliderDown():
            target_value = self._get_value_from_mouse(event)

            if not self.continuous:
                self.blockSignals(True)
                self.setValue(target_value)
                self.blockSignals(False)
                self.valueChanged.emit(target_value)

            distance = abs(target_value - self._visualValue)
            total_range = max(1, self.maximum() - self.minimum())
            pct_distance = distance / total_range

            # Velocity check thresholds scaled linearly
            if pct_distance > 0.05:
                self.scroll_anim.setDuration(self.duration_glide_fast)
            else:
                self.scroll_anim.setDuration(self.duration_glide_precise)

            self._kick_glide_animation(float(target_value))

            if self.continuous:
                current_tick = round(self._visualValue)
                if current_tick != self._lastEmittedValue:
                    self._lastEmittedValue = current_tick
                    self._is_animating = True
                    self.blockSignals(True)
                    self.setValue(current_tick)
                    self.blockSignals(False)
                    self._is_animating = False
                    self.valueChanged.emit(current_tick)

            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        """Finish a slider mouse interaction."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(False)
            self.scroll_anim.setDuration(self.duration_glide_default)
            self.update()
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _kick_glide_animation(self, target_value) -> None:
        if self._visualValue != target_value:
            self.scroll_anim.stop()
            self.scroll_anim.setStartValue(self._visualValue)
            self.scroll_anim.setEndValue(target_value)
            self.scroll_anim.start()

    def _get_value_from_mouse(self, event):
        half_handle = self.handle_width / 2
        available_width = self.width() - self.handle_width
        if available_width <= 0:
            return self.minimum()

        mouse_x = event.position().x() if hasattr(event, "position") else event.x()
        adjusted_x = mouse_x - half_handle
        adjusted_x = max(0.0, min(float(available_width), float(adjusted_x)))

        fraction = adjusted_x / available_width
        range_len = self.maximum() - self.minimum()

        return round(self.minimum() + (fraction * range_len))

    def enterEvent(self, event) -> None:
        """Start the hover animation."""
        self._hover = True
        self.hover_anim.stop()
        self.hover_anim.setStartValue(self._hoverProgress)
        self.hover_anim.setEndValue(1.0)
        self.hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        """End the hover animation."""
        self._hover = False
        self.hover_anim.stop()
        self.hover_anim.setStartValue(self._hoverProgress)
        self.hover_anim.setEndValue(0.0)
        self.hover_anim.start()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        """Paint the slider groove and handle."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        opacity = 0.4 if not self.isEnabled() else 1.0
        painter.setOpacity(opacity)

        horizontal_padding = float(self.horizontal_padding)
        groove_thickness = float(self.get_groove_thickness())

        groove_rect = QRectF(
            horizontal_padding,
            (float(self.height()) - groove_thickness) / 2.0,
            float(self.width()) - (horizontal_padding * 2.0),
            groove_thickness,
        )

        min_val, max_val = self.minimum(), self.maximum()
        total_range = max_val - min_val if max_val > min_val else 1.0

        def value_to_x(val):
            return groove_rect.left() + (val - min_val) / total_range * groove_rect.width()

        # Clamp visual value safely into range before mapping coordinates
        clamped_visual = max(min_val, min(max_val, self._visualValue))
        handle_x = value_to_x(clamped_visual)
        ref_x = value_to_x(max(min_val, min(max_val, self.reference_value)))

        painter.setPen(Qt.PenStyle.NoPen)

        if hasattr(self, "gradient") and self.gradient:
            gradient = QLinearGradient(groove_rect.topLeft(), groove_rect.topRight())
            for pos, color in self.gradient:
                gradient.setColorAt(pos, color)
            painter.setBrush(QBrush(gradient))
        else:
            painter.setBrush(QColor(50, 50, 50))  # Sleek default fallback track color

        painter.drawRoundedRect(groove_rect, 3.0, 3.0)

        # Active tracking line blend accent
        painter.setBrush(QColor(255, 255, 255, 85))
        if handle_x > ref_x:
            active_rect = QRectF(
                ref_x,
                groove_rect.top(),
                handle_x - ref_x,
                groove_rect.height(),
            )
        else:
            active_rect = QRectF(
                handle_x,
                groove_rect.top(),
                ref_x - handle_x,
                groove_rect.height(),
            )

        if self.reference_value in (self.minimum(), self.maximum()):
            painter.drawRoundedRect(active_rect, 3.0, 3.0)
        else:
            painter.drawRect(active_rect)

        # Drawing the handle layouts
        if self.modern_design:
            handle_bg_width = (float(self.handle_width) / 2.0 - 1.0) + self._hoverProgress
            handle_bg_rect = QRectF(
                handle_x - handle_bg_width,
                groove_rect.center().y() - groove_thickness,
                handle_bg_width * 2.0,
                groove_thickness * 2.0,
            )
            painter.setOpacity(1.0)
            painter.setBrush(self.base_color)
            painter.drawRect(handle_bg_rect)

            handle_width = 1.25 + self._hoverProgress

            handle_length = max(4.0, (float(self.height()) / 2.0) - 0.5)

            handle_rect = QRectF(
                handle_x - handle_width,
                groove_rect.center().y() - handle_length,
                handle_width * 2.0,
                handle_length * 2.0,
            )
            painter.setOpacity(opacity)
            painter.setBrush(self.handle_color)
            painter.drawRoundedRect(handle_rect, handle_width, handle_width)
        else:
            handle_center = QPointF(handle_x, groove_rect.center().y())

            hover_radius = max(4.0, (float(self.height()) / 2.0) - 0.5)
            inner_radius = 2.0 + self._hoverProgress * 1.5

            painter.setBrush(self.handle_color)
            painter.drawEllipse(handle_center, hover_radius, hover_radius)
            painter.setOpacity(1.0)
            painter.setBrush(self.base_color)
            painter.drawEllipse(handle_center, inner_radius, inner_radius)

        painter.end()

    def sizeHint(self):
        """Return the preferred slider size."""
        # Keeps the vertical profile tightly locked to a minimal 16 pixels
        return QSize(150, 16)

    def minimumSizeHint(self):
        """Return the minimum slider size."""
        return self.sizeHint()

    def get_groove_thickness(self):
        """Return the groove thickness."""
        return self.groove_thickness

    def set_reference_value(self, value: int) -> None:
        """Set the reference value used for visual alignment."""
        self.reference_value = value
        self.update()

    def setValueSilently(self, raw_step: int) -> None:
        """Set a slider value without emitting change signals."""
        self._visualValue = float(raw_step)
        self._lastEmittedValue = raw_step
        self.scroll_anim.stop()

        self._is_animating = True
        self.blockSignals(True)
        self.setValue(raw_step)
        self.blockSignals(False)
        self._is_animating = False
        self.update()


class BaseSliderWidget(QWidget):
    """Abstract base container to unify scroll, wheel tracking, and styling metrics."""

    valueChanged = Signal(float)

    def __init__(self, continuous=True, *args, **kwargs) -> None:
        """Initialize the shared slider layout and interactions."""
        super().__init__(*args, **kwargs)
        self._last_wheel_time = 0.0

        # Wheel Animation Configurations
        self.wheel_timeout_threshold = 0.08  # Seconds
        self.duration_wheel_fast = 40  # Milliseconds
        self.duration_wheel_default = 180  # Milliseconds

        self._layout = QHBoxLayout()
        self.setLayout(self._layout)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.slider = CoreGradientSlider(continuous=continuous)
        self.slider.setOrientation(Qt.Orientation.Horizontal)

        self.text = HoverLineEdit()
        self.text.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.text.setFixedWidth(40)  # Expanded slightly to protect 3-decimal values
        self.text.editingFinished.connect(self._apply_text_value)

        self._layout.addWidget(self.slider)
        self._layout.addWidget(self.text)

        self.slider.valueChanged.connect(self._handle_value_changed)
        self.slider.wheelEvent = self.customWheelEvent
        self.set_color_gradient = self.slider.set_color_gradient

        self.big_increment = 5
        self.small_increment = 2

    def _handle_value_changed(self) -> None:
        self.update_text_display()
        self.valueChanged.emit(self.getValue())

    def update_text_display(self):
        """Update the text display for this slider."""
        raise NotImplementedError

    def getValue(self):
        """Return the slider's mapped value."""
        raise NotImplementedError

    def setValue(self, value: float) -> None:
        """Set the slider's mapped value."""
        raise NotImplementedError

    def customWheelEvent(self, event: QWheelEvent) -> None:
        """Apply wheel increments using the configured slider mode."""
        import time

        now = time.time()
        time_delta = now - self._last_wheel_time
        self._last_wheel_time = now

        value = self.slider.value()
        steps = event.angleDelta().y() // 120
        modifiers = event.modifiers()

        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            increment = self.big_increment
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            increment = 1
        else:
            increment = self.small_increment

        new_value = value + steps * increment
        new_value = max(self.slider.minimum(), min(self.slider.maximum(), new_value))

        if not self.slider.continuous:
            self.slider.blockSignals(True)
            self.slider.setValue(new_value)
            self.slider.blockSignals(False)
            self.slider.valueChanged.emit(new_value)

        # Dynamic scroll feel adjustments using configuration bounds
        if time_delta < self.wheel_timeout_threshold:
            self.slider.scroll_anim.setDuration(self.duration_wheel_fast)
        else:
            self.slider.scroll_anim.setDuration(self.duration_wheel_default)

        self.slider._kick_glide_animation(float(new_value))
        event.accept()

    def getPosition(self):
        """Return the slider's raw position."""
        return self.slider.value()

    def setPosition(self, position) -> None:
        """Set the slider's raw position."""
        self.slider.setValue(position)

    def increase(self, value=1) -> None:
        """Increase the slider position."""
        self.slider.setValue(self.slider.value() + value)

    def decrease(self, value=1) -> None:
        """Decrease the slider position."""
        self.slider.setValue(self.slider.value() - value)

    def _apply_text_value(self) -> None:
        text = self.text.text().strip()
        if text == "":
            self.update_text_display()
            return

        try:
            value = float(text)
        except ValueError:
            self.update_text_display()
            return

        try:
            self.setValue(value)
        except Exception:
            try:
                minv = getattr(self, "min", None)
                maxv = getattr(self, "max", None)
                if minv is not None and maxv is not None:
                    val = max(minv, min(maxv, value))
                    self.setValue(val)
            except Exception:
                self.update_text_display()
                return

        self.update_text_display()


class Slider(BaseSliderWidget):
    """A slider with float value support using parameterized layouts."""

    def __init__(self, continuous=True, *args, **kwargs) -> None:
        """Initialize the linear value slider."""
        super().__init__(continuous, *args, **kwargs)
        self.setMinMaxTicks(0, 1, 1)

    def setMinMaxTicks(self, min_val, max_val, enumerator=1, denominator=1, default=0) -> None:
        """Configure linear slider bounds and tick spacing."""
        self.min = min_val
        self.enumerator = enumerator
        self.denominator = denominator

        self.slider.setMinimum(0)
        number_of_steps = int(((max_val - min_val) * denominator) / enumerator)
        self.slider.setMaximum(number_of_steps)

        self.big_increment = math.ceil(number_of_steps / 10)
        self.small_increment = math.ceil(number_of_steps / 30)
        self.setValue(default)
        self.slider.set_reference_value(self.getPosition())

    def update_text_display(self) -> None:
        """Update the linear slider text display."""
        val = self.getValue()
        self.text.setText(str(int(val)) if val.is_integer() else f"{val:.2f}")

    def getValue(self):
        """Return the linear slider value."""
        return self.slider.value() * self.enumerator / self.denominator + self.min

    def setValue(self, value, duration=None) -> None:
        """Set the linear slider value."""
        if duration is not None:
            self.slider.scroll_anim.setDuration(duration)
        else:
            self.slider.scroll_anim.setDuration(self.slider.duration_glide_default)

        target_step = round((value - self.min) * self.denominator / self.enumerator)
        clamped_step = max(self.slider.minimum(), min(self.slider.maximum(), target_step))

        self.slider.setValue(clamped_step)


class SliderLog(BaseSliderWidget):
    """A slider with float value support and a logarithmic value distribution."""

    def __init__(self, continuous=True, *args, **kwargs) -> None:
        """Initialize the logarithmic value slider."""
        super().__init__(continuous, *args, **kwargs)
        self.setMinMaxSteps(1, 10, 100, 3)

    def setMinMaxSteps(self, min_val, max_val, steps=100, default=1, precision=None) -> None:
        """Configure logarithmic slider bounds and step count."""
        self.min = min_val
        self.max = max_val
        self.steps = steps
        self.precision = precision

        self.slider.setMinimum(0)
        self.slider.setMaximum(steps)
        self.big_increment = math.ceil(steps / 10)
        self.small_increment = math.ceil(steps / 30)

        self.setValue(default)
        self.slider.set_reference_value(self.getPosition())

    def update_text_display(self) -> None:
        """Update the logarithmic slider text display."""
        val = self.getValue()
        self.text.setText(str(int(val)) if val.is_integer() else f"{val:.3f}")

    def getValue(self):
        """Return the logarithmic slider value."""
        fraction = self.slider.value() / self.steps
        value = self.min * (self.max / self.min) ** fraction
        if self.precision is not None:
            value = round(value, self.precision)
        return value

    def setValue(self, value) -> None:
        """Set the logarithmic slider value."""
        fraction = math.log(value / self.min) / math.log(self.max / self.min)
        self.slider.setValue(round(fraction * self.steps))


class AnimatedButton(QPushButton):
    """A button with animated hover and press."""

    def __init__(self, text=None, base_color=None, *args, **kwargs) -> None:
        """Initialize the animated push button."""
        super().__init__(text, *args, **kwargs)

        # Colors (tweak these)
        if base_color is None:
            base_color = BASE_COLOR
        self._base_color = QColor(base_color)  # normal
        self._hover_color = QColor(HOVER_COLOR)  # hover
        self._pressed_color = QColor(PRESSED_COLOR)  # pressed

        # Current color property used by animation
        self._base_text_color = QColor(TEXT_PRIMARY)  # Normal text
        self._pressed_text_color = QColor(
            TEXT_SECONDARY
        )  # Pressed text color (slightly lighter or darker if you like)

        # Track current colors
        self._color = QColor(self._base_color)
        self._text_color = QColor(self._base_text_color)

        # Background animation
        self._anim = QPropertyAnimation(self, b"color", self)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))

    def enterEvent(self, event) -> None:
        """Animate the button toward its hover color."""
        self._start_color_animation(self._hover_color, HOVER_DURATION // 2)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        """Animate the button toward its base color."""
        self._start_color_animation(self._base_color, HOVER_DURATION)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        """Animate the button toward its pressed color."""
        # Animate background quickly and change text color instantly
        self._start_color_animation(self._pressed_color, PRESS_DURATION)
        self._set_text_color(self._pressed_text_color)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        """Restore the button color after a mouse release."""
        # Restore background and text color depending on mouse position
        target_bg = self._hover_color if self.underMouse() else self._base_color
        self._start_color_animation(target_bg, PRESS_DURATION)
        self._set_text_color(self._base_text_color)
        super().mouseReleaseEvent(event)

    def _start_color_animation(self, target: QColor, duration: int) -> None:
        self._anim.stop()
        self._anim.setDuration(duration)
        self._anim.setStartValue(QColor(self._color))
        self._anim.setEndValue(QColor(target))
        self._anim.start()

    def getColor(self):
        """Return the button's current color."""
        return self._color

    def setColor(self, color: QColor) -> None:
        """Set the button's current color."""
        self._color = QColor(color)
        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))

    color = Property(QColor, fget=getColor, fset=setColor)

    @staticmethod
    def _build_stylesheet(bg_color: QColor, text_color: QColor) -> str:
        bg = qcolor_to_rgba_string(bg_color)
        fg = qcolor_to_rgba_string(text_color)
        # You can change font, radius, padding etc. here.
        return f"""
            AnimatedButton {{
                background-color: {bg};
                color: {fg};
            }}

            AnimatedButton:disabled {{
                background-color: transparent;
                color: {TEXT_DISABLED};
            }}
        """

    def _set_text_color(self, color: QColor) -> None:
        """Instantly updates the text color (no animation)."""
        self._text_color = QColor(color)
        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))


class AnimatedToolButton(QToolButton):
    """A tool button with animated hover and press."""

    def __init__(self, base_color=None, *args, **kwargs) -> None:
        """Initialize the animated tool button."""
        super().__init__(*args, **kwargs)

        if base_color is None:
            base_color = BASE_COLOR

        # Colors
        self._base_color = QColor(base_color)
        self._hover_color = QColor(HOVER_COLOR)
        self._pressed_color = QColor(PRESSED_COLOR)
        self._checked_color = QColor(CHECKED_COLOR)

        # Text colors
        self._base_text_color = QColor(TEXT_PRIMARY)
        self._pressed_text_color = QColor(TEXT_SECONDARY)

        # Current colors
        self._color = QColor(self._base_color)
        self._text_color = QColor(self._base_text_color)

        # Animation
        self._anim = QPropertyAnimation(self, b"color", self)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))

        # For toggled (checkable) buttons
        self.toggled.connect(self._update_state_color)

    def enterEvent(self, event) -> None:
        """Animate the tool button toward its hover color."""
        self._start_color_animation(self._hover_color, HOVER_DURATION // 2)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        """Animate the tool button toward its state color."""
        self._start_color_animation(self._get_base_state_color(), HOVER_DURATION)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        """Animate the tool button toward its pressed color."""
        self._start_color_animation(self._pressed_color, PRESS_DURATION)
        self._set_text_color(self._pressed_text_color)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        """Restore the tool button color after a mouse release."""
        # After releasing, go back depending on hover/toggle state
        target_bg = self._hover_color if self.underMouse() else self._get_base_state_color()
        self._start_color_animation(target_bg, PRESS_DURATION)
        self._set_text_color(self._base_text_color)
        super().mouseReleaseEvent(event)

    def _update_state_color(self, checked: bool) -> None:
        """Immediately updates background when toggled."""
        target = self._checked_color if checked else self._base_color
        self._start_color_animation(target, HOVER_DURATION)

    def _get_base_state_color(self):
        """Return the correct base color depending on state."""
        if self.isCheckable() and self.isChecked():
            return self._checked_color
        return self._base_color

    def _start_color_animation(self, target: QColor, duration: int) -> None:
        self._anim.stop()
        self._anim.setDuration(duration)
        self._anim.setStartValue(QColor(self._color))
        self._anim.setEndValue(QColor(target))
        self._anim.start()

    def getColor(self):
        """Return the tool button's current color."""
        return self._color

    def setColor(self, color: QColor) -> None:
        """Set the tool button's current color."""
        self._color = QColor(color)
        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))

    color = Property(QColor, fget=getColor, fset=setColor)

    @staticmethod
    def _build_stylesheet(bg_color: QColor, text_color: QColor) -> str:
        bg = qcolor_to_rgba_string(bg_color)
        fg = qcolor_to_rgba_string(text_color)
        return f"""
            QToolButton {{
                background-color: {bg};
                color: {fg};
            }}
            QToolButton:disabled {{
                background-color: transparent;
                color: {TEXT_DISABLED};
            }}
        """

    def _set_text_color(self, color: QColor) -> None:
        self._text_color = QColor(color)
        self.setStyleSheet(self._build_stylesheet(self._color, self._text_color))


class HoverLineEdit(QLineEdit):
    """A line edit with animated hover."""

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the hover-animated line edit."""
        super().__init__(*args, **kwargs)

        # Colors
        self._base_color = QColor(LINEEDIT_COLOR)
        self._hover_color = QColor(HOVER_COLOR)
        self._color = QColor(self._base_color)

        # Animation setup
        self._anim = QPropertyAnimation(self, b"color", self)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutQuad)

        # Apply initial style
        self.setStyleSheet(self._build_stylesheet(self._color))

    def enterEvent(self, event) -> None:
        """Animate the line edit toward its hover color."""
        self._start_color_animation(self._hover_color, HOVER_DURATION // 2)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        """Animate the line edit toward its base color."""
        self._start_color_animation(self._base_color, HOVER_DURATION)
        super().leaveEvent(event)

    def _start_color_animation(self, target: QColor, duration: int) -> None:
        self._anim.stop()
        self._anim.setDuration(duration)
        self._anim.setStartValue(QColor(self._color))
        self._anim.setEndValue(QColor(target))
        self._anim.start()

    def getColor(self):
        """Return the line edit's current color."""
        return self._color

    def setColor(self, color: QColor) -> None:
        """Set the line edit's current color."""
        self._color = QColor(color)
        self.setStyleSheet(self._build_stylesheet(self._color))

    color = Property(QColor, fget=getColor, fset=setColor)

    def _build_stylesheet(self, color: QColor) -> str:
        bg = qcolor_to_rgba_string(color)
        return f"""
            QLineEdit {{
                background-color: {bg};
            }}
            QLineEdit:disabled {{
                background-color: {BASE_COLOR};
                color: {TEXT_DISABLED};
            }}
        """


class StyledContainer(QWidget):
    """Render a colored, optionally rounded container."""

    def __init__(self, parent=None, bg_color=BASE_COLOR, radius=16.0) -> None:
        """Initialize the container appearance."""
        super().__init__(parent)
        self.bg_color = QColor(bg_color)
        self.radius = radius

    def paintEvent(self, event) -> None:
        """Paint the rounded container background."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(self.rect().toRectF(), self.radius, self.radius)
        painter.fillPath(path, self.bg_color)


class StyledPill(QWidget):
    """Render a rounded pill with hover expansion."""

    def __init__(self, parent=None, color=TEXT_PRIMARY, pad_x=2.0, pad_y=5.0) -> None:
        """Initialize the pill appearance and geometry."""
        super().__init__(parent)
        self.color = QColor(color)
        self._hover_progress = 0.0

        # Internal sizing baselines
        self.baseline_pad_x = pad_x
        self.baseline_pad_y = pad_y

    @Property(float)
    def hoverProgress(self):
        """Return the pill's hover animation progress."""
        return self._hover_progress

    @hoverProgress.setter
    def hoverProgress(self, val) -> None:
        """Set the pill's hover animation progress."""
        self._hover_progress = val
        self.update()

    def paintEvent(self, event) -> None:
        """Paint the expanded pill."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        base_rect = self.rect().toRectF()

        # Scaling margins based on exposed config settings
        current_pad_x = self.baseline_pad_x * (1.0 - self._hover_progress)
        current_pad_y = self.baseline_pad_y * (1.0 - self._hover_progress)

        pill_rect = QRectF(
            base_rect.x() + current_pad_x,
            base_rect.y() + current_pad_y,
            base_rect.width() - (current_pad_x * 2.0),
            base_rect.height() - (current_pad_y * 2.0),
        )

        path = QPainterPath()
        radius = pill_rect.height() / 2.0
        path.addRoundedRect(pill_rect, radius, radius)

        painter.fillPath(path, self.color)


class ModeSelector(QWidget):
    """Provide an animated, exclusive text-based mode selector."""

    currentTextChanged = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        items=None,
        pill_thickness_pad: float = 2.0,
        pill_inset_pad_x: float = 2.0,
        hover_expand_duration: int = 150,
        slide_duration=150,
        bg_radius: float = 14.0,
        bg_padding: int = 2,
    ) -> None:
        """Initialize the animated mode selector."""
        super().__init__(parent)
        self._items = list(items or [])
        self._buttons = []
        self._current = ""

        self._start_rect = QRect()
        self._target_rect = QRect()
        self._anim_progress = 0.0

        # Save custom properties
        self.pill_thickness_pad = pill_thickness_pad
        self.pill_inset_pad_x = pill_inset_pad_x
        self.slide_duration = slide_duration

        self.setMouseTracking(True)

        outer_layout = QHBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        outer_layout.addStretch()

        # Build Background Container using passed geometry params
        self._container = StyledContainer(self, bg_color=BASE_COLOR, radius=bg_radius)
        self._container.setMouseTracking(True)

        self._layout = QHBoxLayout(self._container)
        self._layout.setContentsMargins(bg_padding, bg_padding, bg_padding - 2, bg_padding)
        self._layout.setSpacing(2)

        outer_layout.addWidget(self._container)
        outer_layout.addStretch()

        # Build Pill using passed sizing parameters
        self._pill = StyledPill(
            self._container,
            color=TEXT_PRIMARY,
            pad_x=self.pill_inset_pad_x,
            pad_y=self.pill_thickness_pad,
        )
        self._pill.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._pill.lower()

        # Configured Hover Animation
        self._hover_anim = QPropertyAnimation(self._pill, b"hoverProgress")
        self._hover_anim.setDuration(hover_expand_duration)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutQuad)

        # Configured Slide Animation
        self._anim = QPropertyAnimation(self, b"animProgress")
        self._anim.setDuration(self.slide_duration)
        self._anim.setEasingCurve(QEasingCurve.Type.Linear)
        offset = 3.0
        acceleration = 3.0
        anchor = 0.2
        x_1 = anchor ** (1 + offset)
        x_2 = (1 - anchor) ** (1 + offset)
        y_1 = anchor**acceleration
        y_2 = 1 - y_1
        self._leader_curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
        self._leader_curve.addCubicBezierSegment(
            QPointF(x_1, y_1),
            QPointF(x_2, y_2),
            QPointF(1.0, 1.0),
        )
        self._follower_curve = QEasingCurve(QEasingCurve.Type.BezierSpline)
        self._follower_curve.addCubicBezierSegment(
            QPointF(1 - x_2, y_1),
            QPointF(1 - x_1, y_2),
            QPointF(1.0, 1.0),
        )

        if self._items:
            self.addItems(self._items)
            if self._current == "" and self._buttons:
                self._buttons[0].setChecked(True)
                self._current = self._buttons[0].text()

    @Property(float)
    def animProgress(self):
        """Return the selector's slide animation progress."""
        return self._anim_progress

    @animProgress.setter
    def animProgress(self, val) -> None:
        """Set the selector's slide animation progress."""
        self._anim_progress = val
        if self._start_rect.isNull() or self._target_rect.isNull():
            return

        is_moving_right = self._target_rect.x() > self._start_rect.x()

        # Utilize configured curves to handle dynamic lag stretch
        curve_fast = QEasingCurve(self._leader_curve)
        curve_slow = QEasingCurve(self._follower_curve)

        if is_moving_right:
            p_right = curve_fast.valueForProgress(val)
            p_left = curve_slow.valueForProgress(val)
        else:
            p_left = curve_fast.valueForProgress(val)
            p_right = curve_slow.valueForProgress(val)

        left = int(
            self._start_rect.left() + (self._target_rect.left() - self._start_rect.left()) * p_left
        )
        right = int(
            self._start_rect.right()
            + (self._target_rect.right() - self._start_rect.right()) * p_right
        )

        new_geometry = QRect(
            left,
            self._target_rect.y(),
            max(1, right - left),
            self._target_rect.height(),
        )
        self._pill.setGeometry(new_geometry)

        self._handle_color_swap(val)

    def _handle_color_swap(self, progress) -> None:
        target_text = self._current
        if progress >= 0.5:
            for btn in self._buttons:
                if btn.text() == target_text:
                    if not btn.isChecked():
                        btn.setChecked(True)
                elif btn.isChecked():
                    btn.setChecked(False)
        else:
            old_text = getattr(self, "_old_text", "")
            if old_text:
                for btn in self._buttons:
                    if btn.text() == old_text:
                        if not btn.isChecked():
                            btn.setChecked(True)
                    elif btn.isChecked():
                        btn.setChecked(False)

    def enterEvent(self, event) -> None:
        """Expand the selected mode pill on hover."""
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._pill.hoverProgress)
        self._hover_anim.setEndValue(1.0)
        self._hover_anim.start()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        """Restore the selected mode pill after hover."""
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._pill.hoverProgress)
        self._hover_anim.setEndValue(0.0)
        self._hover_anim.start()
        super().leaveEvent(event)

    def addItems(self, items) -> None:
        """Add selectable mode items."""
        for text in items:
            btn = QPushButton(text, self._container)
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setFlat(True)
            btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            btn.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

            checked_color = "rgba(20, 20, 20, 255)"
            btn.setStyleSheet(
                f"QPushButton {{ background: transparent; border: none; "
                f"color: {TEXT_SECONDARY}; padding: 4px 12px; margin: 0; }} "
                f"QPushButton:checked {{ color: {checked_color}; }}"
            )
            self._layout.addWidget(btn)
            self._buttons.append(btn)

        self._container.updateGeometry()
        QTimer.singleShot(50, self._position_pill_on_current)

    def setCurrentText(self, text) -> None:
        """Select a mode by text."""
        if self._current == text:
            return

        self._old_text = self._current
        self._current = text

        for btn in self._buttons:
            if btn.text() == text:
                self._animate_pill_to(btn)
                self.currentTextChanged.emit(text)
                return

    def currentText(self):
        """Return the selected mode text."""
        return self._current

    def _select_button_at_pos(self, pos) -> None:
        container_pos = self._container.mapFrom(self, pos)
        for btn in self._buttons:
            if btn.geometry().contains(container_pos):
                self.setCurrentText(btn.text())
                break

    def mousePressEvent(self, event) -> None:
        """Select a mode under the mouse press."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._select_button_at_pos(event.position().toPoint())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        """Select a mode while dragging."""
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._select_button_at_pos(event.position().toPoint())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def wheelEvent(self, event) -> None:
        """Cycle through modes with the mouse wheel."""
        if not self._buttons:
            event.ignore()
            return

        current_idx = -1
        for i, btn in enumerate(self._buttons):
            if btn.text() == self._current:
                current_idx = i
                break

        if current_idx == -1:
            current_idx = 0

        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta < 0:
            next_idx = max(0, current_idx - 1)
        elif delta > 0:
            next_idx = min(len(self._buttons) - 1, current_idx + 1)
        else:
            next_idx = current_idx

        if next_idx != current_idx:
            self.setCurrentText(self._buttons[next_idx].text())
            event.accept()
        else:
            super().wheelEvent(event)

    def _get_target_rect(self, btn: QPushButton) -> QRect:
        target = btn.geometry()
        fm = QFontMetrics(btn.font())
        text_width = fm.horizontalAdvance(btn.text())
        horiz_pad = 12 * 2
        pill_w = text_width + horiz_pad
        x = target.x() + max(0, (target.width() - pill_w) // 2)

        return QRect(
            max(0, x),
            max(0, target.y()),
            max(1, pill_w),
            max(1, target.height()),
        )

    def _animate_pill_to(self, btn: QPushButton) -> None:
        if btn is None:
            return
        target_rect = self._get_target_rect(btn)

        if not self._pill.geometry().isValid() or self._pill.geometry().isEmpty():
            self._pill.setGeometry(target_rect)
            self._pill.lower()
            return

        self._anim.stop()

        self._start_rect = self._pill.geometry()
        self._target_rect = target_rect

        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()
        self._pill.lower()

    def _position_pill_on_current(self) -> None:
        cur = self._current
        if not cur and self._buttons:
            cur = self._buttons[0].text()
            self._current = cur

        for btn in self._buttons:
            if btn.text() == cur:
                btn.setChecked(True)
                target_rect = self._get_target_rect(btn)
                self._pill.setGeometry(target_rect)
                self._pill.lower()
                break

    def resizeEvent(self, event) -> None:
        """Reposition the selector pill after resizing."""
        super().resizeEvent(event)
        QTimer.singleShot(0, self._position_pill_on_current)


def qcolor_to_rgba_string(c: QColor) -> str:
    """Return a CSS rgba(...) string where alpha is 0..1 (Qt accepts that)."""
    r = c.red()
    g = c.green()
    b = c.blue()
    a = c.alpha() / 255.0
    return f"rgba({r}, {g}, {b}, {a:.3f})"


class AboutDialog(QMessageBox):
    """Display styled application information."""

    def __init__(
        self,
        parent=None,
        app_name="Application",
        version="1.0.0",
        author="Author",
        year="2026",
        license_type="MIT License",
        links=None,
    ) -> None:
        """Initialize a customizable, styled about dialog.

        :param links: Dict of {'Link Text': 'URL'}
        """
        super().__init__(parent)
        self.setWindowTitle(f"About {app_name}")
        self.setIcon(QMessageBox.Icon.Information)

        # Default to an empty dict if no links are provided
        if links is None:
            links = {}

        # Build the HTML strings for links dynamically
        links_html = ""
        for label, url in links.items():
            links_html += f"• <a href='{url}'>{label}</a><br>\n"

        # Complete HTML with built-in styling
        about_text = f"""
        <style>
            div {{
                font-family: sans-serif;
            }}
            .title {{
                font-size: 16px;
                font-weight: bold;
                margin-bottom: 8px;
            }}
            .meta {{
                font-size: 12px;
                margin-bottom: 12px;
                line-height: 1.4;
            }}
            .links a {{
                text-decoration: none;
            }}
            .links a:hover {{
                text-decoration: underline;
            }}
        </style>

        <div style="padding-right: 35px; padding-bottom: 5px;">
            <div class="title">{app_name} {version}</div>

            <div class="meta">
                Created by {author}<br>
                © {year} {author} | {license_type}
            </div>

            <div class="links">
                {links_html}
            </div>
        </div>
        """

        self.setText(about_text)
        self.setTextInteractionFlags(self.textInteractionFlags().LinksAccessibleByMouse)
