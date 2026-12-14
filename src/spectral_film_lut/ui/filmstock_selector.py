"""Widget to select film stocks."""

from typing import Any

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from spectral_film_lut import BASE_DIR
from spectral_film_lut.ui.theme import BACKGROUND_COLOR, PRESSED_COLOR
from spectral_film_lut.ui.widgets.controls import (
    AnimatedButton,
    AnimatedToolButton,
    HoverLineEdit,
    RoundedScrollArea,
    WideComboBox,
)

ICON_PATH = f"{BASE_DIR}/resources/search.svg"


class FilmStockSelector(QWidget):
    """A combobox for selecting camera and print film stocks."""

    def __init__(
        self,
        film_stocks: dict[str, dict[str, Any]],
        main_parent: QWidget,
        parent: QWidget | None,
        **kwargs: Any,
    ) -> None:
        """Provide a combo box for selecting and inspecting film stocks.

        It can open a
        pop-up window for more detailed information on the various film stocks.

        Args:
            film_stocks: List of film stocks to choose from.
            main_parent: The main window.
            parent: The parent object.
            **kwargs: Arguments passed to FilmStockSelectorWindow.

        """
        super().__init__(parent)
        self.film_stocks = film_stocks
        self.kwargs = kwargs

        self.film_combo = WideComboBox(parent)
        self.film_combo.addItems(list(self.film_stocks))
        self.select_button = AnimatedButton()
        self.select_button.setIcon(QIcon(ICON_PATH))
        self.select_button.setFixedWidth(25)
        layout = QHBoxLayout()
        self.setLayout(layout)
        layout.addWidget(self.film_combo)
        layout.addWidget(self.select_button)
        layout.setContentsMargins(0, 0, 0, 0)
        self.select_button.clicked.connect(self.open_selector)

        self.setCurrentText = self.film_combo.setCurrentText
        self.currentTextChanged = self.film_combo.currentTextChanged
        self.currentText = self.film_combo.currentText

        self.main_parent = main_parent

    def open_selector(self) -> None:
        """Open the film stock selector window."""
        current_stock = self.film_combo.currentText()
        dialog = FilmStockSelectorWindow(
            self.main_parent,
            self.film_stocks,
            highlighted_stock=current_stock,
            **self.kwargs,
        )
        if dialog.exec():
            selected_stock = dialog.get_selected_film_stock()
            self.film_combo.setCurrentText(selected_stock)
        self.kwargs["default_sort"] = dialog.get_sort_key()
        self.kwargs["default_group"] = dialog.get_group_key()
        self.kwargs["default_filter"] = dialog.get_filter_key()
        self.kwargs["view_state"] = dialog.view_toggle.isChecked()

    def setEnabled(self, a0: bool) -> None:
        """Enable or disable the selector controls.

        Args:
            a0: Whether the controls are enabled.

        """
        self.film_combo.setEnabled(a0)
        self.select_button.setEnabled(a0)
        super().setEnabled(a0)


class FilmStockSelectorWindow(QDialog):
    """A pop-up window for selecting camera and print film stocks."""

    UNKNOWN_LABEL = "Unknown"

    def __init__(
        self,
        parent: QWidget | None = None,
        film_stocks: dict[str, dict[str, Any]] | None = None,
        sort_keys: list[str] | None = None,
        group_keys: list[str] | None = None,
        list_keys: list[str] | None = None,
        sidebar_keys: list[str] | None = None,
        default_sort: str | None = None,
        default_group: str | None = None,
        default_filter: str | None = None,
        highlighted_stock: str | None = None,
        image_key: str | None = None,
        view_state: bool | None = None,
    ) -> None:
        """Choose a film stock and show detailed information.

        The popup provides
        Has a tabular view with some details and a grid view with thumbnail color
        checkers. Lets you sort and group by keys and has a search field.
        Shows detailed info of the currently selected film stock on the sidebar.

        Args:
            parent: Parent widget.
            film_stocks: List of film stocks to choose from.
            sort_keys: Keys by which the film stocks can be sorted by.
            group_keys: Keys by which the film stocks can be grouped by.
            list_keys: Keys for attributes that show up in the list view.
            sidebar_keys: Keys for attributes that show up in the sidebar view.
            default_sort: Default sort key.
            default_group: Default group key.
            default_filter: Default filter key.
            highlighted_stock: Currently highlighted stock.
            image_key: Key of the image used in the grid and sidebar view.
            view_state: Initial grid or table view state.

        """
        super().__init__(parent)
        self.setWindowTitle("Select Film Stock")
        self.resize(800, 500)

        self.selected_film: str | None = None
        self.highlighted_stock: str | None = None

        self.film_stocks = film_stocks or {}
        self.film_tags = {
            x: x.lower() + " " + " ".join(str(z).lower() for z in y.values()) + " " + x
            for x, y in self.film_stocks.items()
        }

        if type(film_stocks) is dict:
            all_keys = list({key for d in self.film_stocks.values() for key in d})
        else:
            all_keys = []
        self.sort_keys = sort_keys or ["Name", *all_keys]
        self.group_keys = group_keys or all_keys
        self.list_keys = list_keys or all_keys
        self.sidebar_keys = sidebar_keys or all_keys
        self.image_key = image_key

        self.grid_widgets: dict[str, QWidget] = {}
        self.list_widgets: dict[str, QWidget] = {}

        self.current_max_cols: int | None = None

        self.sort_combo = WideComboBox(base_color=BACKGROUND_COLOR)
        self.group_combo = WideComboBox(base_color=BACKGROUND_COLOR)
        self.sort_combo.addItems(self.sort_keys)
        self.group_combo.addItems(["none", *self.group_keys])
        if default_group is not None and default_group in self.group_keys:
            self.group_combo.setCurrentText(default_group)
        if default_sort is not None and default_sort in self.sort_keys:
            self.sort_combo.setCurrentText(default_sort)
        self.search_bar = HoverLineEdit()
        self.search_bar.setClearButtonEnabled(True)
        if default_filter is not None:
            self.search_bar.setText(default_filter)

        self.sort_combo.currentTextChanged.connect(self.update_views)
        self.group_combo.currentTextChanged.connect(self.update_views)
        self.search_bar.textChanged.connect(self.update_views)

        self.view_toggle = AnimatedToolButton(base_color=BACKGROUND_COLOR)
        self.view_toggle.setText("Toggle View")
        self.view_toggle.setCheckable(True)
        if view_state is not None:
            self.view_toggle.setChecked(view_state)
        self.view_toggle.toggled.connect(self.toggle_view)

        self.ok_button = AnimatedButton("OK", BACKGROUND_COLOR)
        self.ok_button.clicked.connect(self.confirm_selection)

        self.stacked_view = QStackedWidget()

        self.list_scroll = RoundedScrollArea()
        self.list_scroll.setObjectName("scroll")
        self.list_container = QWidget()
        self.list_layout = QVBoxLayout()
        self.list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.list_container.setLayout(self.list_layout)
        self.list_scroll.setWidget(self.list_container)
        self.list_scroll.setWidgetResizable(True)

        self.grid_scroll = RoundedScrollArea()
        self.grid_scroll.setObjectName("scroll")
        self.grid_container = QWidget()
        self.grid_layout = QGridLayout()
        self.grid_layout.setSpacing(0)
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_container.setLayout(self.grid_layout)
        self.grid_scroll.setWidget(self.grid_container)
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.viewport().installEventFilter(self)

        self.populate_list_view()
        self.populate_grid_view()

        self.stacked_view.addWidget(self.list_scroll)
        self.stacked_view.addWidget(self.grid_scroll)
        self.stacked_view.setCurrentIndex(1 if self.view_toggle.isChecked() else 0)

        control_layout = QHBoxLayout()
        control_layout.addWidget(QLabel("Sort:"))
        control_layout.addWidget(self.sort_combo)
        control_layout.addSpacing(20)
        control_layout.addWidget(QLabel("Group:"))
        control_layout.addWidget(self.group_combo)
        control_layout.addSpacing(20)
        control_layout.addWidget(QLabel("Filter:"))
        control_layout.addWidget(self.search_bar)
        control_layout.addSpacing(20)
        control_layout.addWidget(self.view_toggle)

        self.detail_image = QLabel("[Image]")
        self.detail_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_image.setFixedSize(QSize(150, 100))
        self.detail_name = QLabel()
        self.detail_name.setWordWrap(True)
        self.detail_name.setStyleSheet("font-weight: bold; font-size: 16px;")
        self.detail_area = QVBoxLayout()
        self.detail_area.addWidget(self.detail_image)
        self.detail_area.addWidget(self.detail_name)
        self.detail_label = QLabel()
        self.detail_area.addWidget(self.detail_label)

        self.detail_area.addStretch()
        self.detail_area.addWidget(self.ok_button)

        self.detail_widget = QWidget()
        self.detail_widget.setLayout(self.detail_area)
        self.detail_label.setWordWrap(True)

        main_split = QSplitter()
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.stacked_view)
        left_widget.setLayout(left_layout)

        main_split.addWidget(left_widget)
        main_split.addWidget(self.detail_widget)
        main_split.setStretchFactor(0, 3)
        main_split.setStretchFactor(1, 1)

        layout = QVBoxLayout()
        layout.addLayout(control_layout)
        layout.addWidget(main_split)
        self.setLayout(layout)

        if highlighted_stock is not None:
            self.highlight_widget(highlighted_stock)
            self.ensure_highlighted_visible()

    def eventFilter(self, obj, event):
        """Handle grid-view resize events."""
        if obj is self.grid_scroll.viewport() and event.type() == QEvent.Type.Resize:
            col_width = 150
            view_width = self.grid_scroll.viewport().width()
            new_max_cols = max(1, view_width // col_width)
            if new_max_cols != self.current_max_cols:
                self.current_max_cols = new_max_cols
                QTimer.singleShot(0, self.populate_grid_view)
        return super().eventFilter(obj, event)

    def sort_and_group_stocks(self) -> list[tuple[str | None, list[str]]]:
        """Sort, filter, and group the available film stocks.

        Returns:
            Sorted, filtered, and grouped film stocks.

        """
        sort_key = self.sort_combo.currentText()
        group_key = self.group_combo.currentText()
        filter_key = self.search_bar.text().lower()

        def safe_key(stock: dict[str, Any], key: str) -> tuple[bool, Any]:
            val = stock.get(key)
            if isinstance(val, str):
                return (val is not None, val.lower())
            return (val is not None, val)

        def filter_search(tags: str, filter_key: str) -> bool:
            return all(x in tags for x in filter_key.split(" "))

        filtered_stocks = {
            x: y
            for x, y in self.film_stocks.items()
            if filter_search(self.film_tags[x], filter_key)
        }

        if sort_key.lower() in ["", "name", "id", "none"] or sort_key is None:
            sorted_stocks = sorted(filtered_stocks)
        else:
            sorted_stocks = sorted(
                filtered_stocks, key=lambda x: safe_key(filtered_stocks[x], sort_key)
            )

        if group_key == "none" or group_key is None:
            return [(None, sorted_stocks)]

        groups: dict[str, list[str]] = {}
        for stock in sorted_stocks:
            key = self.film_stocks[stock].get(group_key)
            display_key = str(key) if key is not None else self.UNKNOWN_LABEL
            groups.setdefault(display_key, []).append(stock)

        return sorted(groups.items(), key=lambda x: (x[0] != self.UNKNOWN_LABEL, x[0]))

    def update_sidebar(self, stock) -> None:
        """Update the sidebar details for a film stock."""
        if self.image_key is not None and self.image_key in self.film_stocks[stock]:
            original_pixmap = QPixmap.fromImage(self.film_stocks[stock][self.image_key])
            scaled_pixmap = original_pixmap.scaled(
                self.detail_image.size(),  # Target size
            )
            self.detail_image.setPixmap(scaled_pixmap)
        else:
            self.detail_image.setText("[Image]")
        self.detail_name.setText(stock)
        detail_text = ""
        for key in self.sidebar_keys:
            if self.film_stocks[stock].get(key) is not None:
                detail_text += f"{key}: {self.film_stocks[stock].get(key, '')}\n"
        self.detail_label.setText(detail_text)

    def highlight_widget(self, stock=None) -> None:
        """Highlight the list and grid entry for a stock."""
        if stock is not None:
            if stock in self.grid_widgets and stock in self.list_widgets:
                grid_widget = self.grid_widgets[stock]
                list_widget = self.list_widgets[stock]
            else:
                return
            if self.highlighted_stock is not None:
                if self.highlighted_stock in self.grid_widgets:
                    self.grid_widgets[self.highlighted_stock].setStyleSheet(
                        "background-color: transparent;"
                    )
                if self.highlighted_stock in self.list_widgets:
                    self.list_widgets[self.highlighted_stock].setStyleSheet(
                        "background-color: transparent;"
                    )
            self.highlighted_stock = stock
        elif (
            self.highlighted_stock is not None
            and self.highlighted_stock in self.grid_widgets
            and self.highlighted_stock in self.list_widgets
        ):
            grid_widget = self.grid_widgets[self.highlighted_stock]
            list_widget = self.list_widgets[self.highlighted_stock]
        else:
            return
        grid_widget.setStyleSheet(f"background-color: {PRESSED_COLOR};")
        list_widget.setStyleSheet(f"background-color: {PRESSED_COLOR};")
        if stock is not None:
            self.update_sidebar(stock)

    def confirm_selection(self) -> None:
        """Accept the currently highlighted film stock."""
        if self.highlighted_stock:
            self.selected_film = self.highlighted_stock
            self.accept()

    def populate_list_view(self) -> None:
        """Populate the grouped list view."""
        self.list_widgets = {}

        for i in reversed(range(self.list_layout.count())):
            item = self.list_layout.itemAt(i)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.setParent(None)

        for group_key, group in self.sort_and_group_stocks():
            if group_key is not None:
                group_label = QLabel(str(group_key))
                group_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
                self.list_layout.addWidget(group_label)

            for stock in group:
                item_widget = QLabel()
                item_layout = QHBoxLayout()
                item_layout.setContentsMargins(5, 5, 5, 5)

                name_label = QLabel(stock)
                name_label.setStyleSheet("font-weight: bold;")
                name_label.setMinimumWidth(150)
                item_layout.addWidget(name_label)

                for key in self.list_keys:
                    val = self.film_stocks[stock].get(key)
                    val_str = str(val) if val is not None else ""
                    attr_label = QLabel(val_str)
                    attr_label.setMinimumWidth(2)
                    attr_label.setMaximumWidth(70)
                    attr_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                    attr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    item_layout.addWidget(attr_label)

                item_widget.setLayout(item_layout)
                item_widget.setFrameStyle(QLabel.Shape.Box)
                item_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                item_widget.setMinimumHeight(40)
                item_widget.mousePressEvent = lambda e, s=stock: self.highlight_widget(s)
                item_widget.mouseDoubleClickEvent = lambda e, s=stock: self.confirm_selection()

                self.list_layout.addWidget(item_widget)

                self.list_widgets[stock] = item_widget

    def populate_grid_view(self) -> None:
        """Populate the grouped grid view."""
        self.grid_widgets = {}

        while self.grid_layout.count():
            child = self.grid_layout.takeAt(0)
            widget = child.widget() if child is not None else None
            if widget is not None:
                widget.deleteLater()

        col_width = 150
        col_height = 100
        view_width = self.grid_scroll.viewport().width()
        max_cols = max(1, view_width // col_width)
        self.current_max_cols = max_cols

        row = 0

        for group_key, group in self.sort_and_group_stocks():
            if group_key is not None:
                title = QLabel(str(group_key))
                title.setStyleSheet("font-weight: bold; margin: 5px 0;")
                title.setAlignment(Qt.AlignmentFlag.AlignLeft)
                self.grid_layout.addWidget(title, row, 0, 1, max_cols)
                row += 1

            col = 0
            for stock in group:
                container = QFrame()
                container.setFrameShape(QFrame.Shape.Box)
                container.setLineWidth(1)

                layout = QVBoxLayout(container)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.setSpacing(2)

                if self.image_key and self.image_key in self.film_stocks[stock]:
                    image_label = QLabel()
                    image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    image_label.setFixedHeight(70)
                    original_image = self.film_stocks[stock][self.image_key]
                    pixmap = QPixmap.fromImage(original_image)
                    scaled_pixmap = pixmap.scaled(col_width, 70, Qt.AspectRatioMode.KeepAspectRatio)
                    image_label.setPixmap(scaled_pixmap)
                    layout.addWidget(image_label)

                text_label = QLabel(stock)
                text_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                layout.addWidget(text_label)

                container.setFixedSize(QSize(col_width, col_height))
                container.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

                # Mouse events
                container.mousePressEvent = lambda e, s=stock: self.highlight_widget(s)
                container.mouseDoubleClickEvent = lambda e, s=stock: self.confirm_selection()

                self.grid_layout.addWidget(container, row, col)
                self.grid_widgets[stock] = container

                col += 1
                if col >= max_cols:
                    col = 0
                    row += 1

            if col != 0:
                row += 1

        self.grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.grid_container.adjustSize()

        self.highlight_widget()
        self.ensure_highlighted_visible()

    def update_views(self) -> None:
        """Refresh both film-stock views after a filter or sort change."""
        self.populate_list_view()
        self.populate_grid_view()

    def toggle_view(self, checked) -> None:
        """Switch between list and grid views."""
        self.stacked_view.setCurrentIndex(1 if checked else 0)
        self.ensure_highlighted_visible()

    def get_selected_film_stock(self):
        """Return the selected film-stock name, or `None`."""
        return self.selected_film

    def get_sort_key(self):
        """Return the active sort key."""
        return self.sort_combo.currentText()

    def get_group_key(self):
        """Return the active grouping key."""
        return self.group_combo.currentText()

    def get_filter_key(self):
        """Return the active search filter."""
        return self.search_bar.text()

    def ensure_highlighted_visible(self) -> None:
        """Scroll the active view so the highlighted stock is visible."""
        if self.highlighted_stock is None:
            return

        if self.stacked_view.currentIndex() == 0:
            scroll_area = self.list_scroll
            widgets = self.list_widgets
        else:
            scroll_area = self.grid_scroll
            widgets = self.grid_widgets

        if self.highlighted_stock in widgets:
            widget = widgets[self.highlighted_stock]
        else:
            return

        QTimer.singleShot(0, lambda: scroll_area.ensureWidgetVisible(widget))
