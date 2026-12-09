"""Shared widgets and label formatting for the GUI."""

from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QFrame, QLabel, QTableView, QVBoxLayout, QWidget

from . import theme

_NAMES = {"gripper": "Gripper", "power_supply": "Power supply", "controller": "Controller",
          "front_camera": "Front camera", "wrist_camera": "Wrist camera", "camera": "Camera"}


def pretty_component(name: str, short: bool = False) -> str:
    """joint_2 -> 'Joint 2' (or 'J2'); power_supply -> 'Power supply'."""

    text = str(name)
    if text.startswith("joint_"):
        index = text.split("_", 1)[1]
        return f"J{index}" if short else f"Joint {index}"
    return _NAMES.get(text, text.replace("_", " ").capitalize())


def pretty_unit(unit: str) -> str:
    return str(unit).replace("_", " ")


def sci(value: float, digits: int = 2) -> str:
    """3.89e-07 -> '3.89 × 10⁻⁷' for labels."""

    if value == 0 or not pd.notna(value):
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    sup = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa} × 10{sup}"


class DataFrameModel(QAbstractTableModel):
    """Small sortable adapter for analysis result tables."""

    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        super().__init__()
        self.frame = (frame if frame is not None else pd.DataFrame()).copy()

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.frame)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.frame.columns)

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        value = self.frame.iat[index.row(), index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            if pd.isna(value):
                return ""
            if isinstance(value, float):
                return f"{value:.6g}" if value == 0.0 or abs(value) >= 1e-3 else f"{value:.4e}"
            return str(value)
        if role == Qt.ItemDataRole.TextAlignmentRole and isinstance(value, (int, float)):
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        return None

    def headerData(self, section: int, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return str(self.frame.columns[section]).replace("_", " ").capitalize()
        return str(section + 1)

    def sort(self, column: int, order=Qt.SortOrder.AscendingOrder) -> None:
        if self.frame.empty:
            return
        self.layoutAboutToBeChanged.emit()
        self.frame = self.frame.sort_values(
            self.frame.columns[column],
            ascending=order == Qt.SortOrder.AscendingOrder,
            kind="stable",
        ).reset_index(drop=True)
        self.layoutChanged.emit()


class DataTable(QTableView):
    def __init__(self) -> None:
        super().__init__()
        self.setAlternatingRowColors(True)
        self.setSortingEnabled(True)
        self.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setStretchLastSection(True)

    def set_frame(self, frame: pd.DataFrame) -> None:
        self.setModel(DataFrameModel(frame))
        self.resizeColumnsToContents()


class PlotPanel(QWidget):
    """One embedded Matplotlib figure, optionally with navigation and save controls."""

    def __init__(self, toolbar: bool = True, figsize=(5.0, 3.6)) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        self.figure = Figure(figsize=figsize, dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self) if toolbar else None
        if self.toolbar is not None:
            self.toolbar.setIconSize(self.toolbar.iconSize() * 0.8)
            layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self.message("Run an analysis to generate this plot.")

    def restyle(self) -> None:
        t = theme.current()
        self.figure.set_facecolor(t.surface)

    def axes(self, *, projection=None):
        self.restyle()
        self.figure.clear()
        t = theme.current()
        axes = self.figure.add_subplot(111, projection=projection)
        axes.set_facecolor(t.surface)
        if projection != "polar":
            axes.grid(axis="y", color=t.grid, linewidth=0.8)
        axes.set_axisbelow(True)
        return axes

    def message(self, text: str) -> None:
        axes = self.axes()
        axes.text(0.5, 0.5, text, ha="center", va="center", transform=axes.transAxes,
                  color=theme.current().muted)
        axes.set_axis_off()
        self.canvas.draw_idle()


class KpiCard(QFrame):
    """A large number with a caption."""

    def __init__(self, caption: str) -> None:
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(2)
        self.value = QLabel("–")
        self.value.setObjectName("kpiValue")
        self.caption = QLabel(caption)
        self.caption.setObjectName("kpiLabel")
        self.detail = QLabel("")
        self.detail.setObjectName("kpiLabel")
        layout.addWidget(self.caption)
        layout.addWidget(self.value)
        layout.addWidget(self.detail)

    def set(self, value: str, detail: str = "") -> None:
        self.value.setText(value)
        self.detail.setText(detail)
