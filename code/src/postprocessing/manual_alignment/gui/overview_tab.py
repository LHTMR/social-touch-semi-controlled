"""Overview tab: a neuron x block grid of review states (Qt)."""

from __future__ import annotations

from typing import Callable

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..overview import (
    STATE_APPROVED_SHIFT,
    STATE_APPROVED_ZERO,
    STATE_MISSING_BLOCK,
    STATE_NOT_REVIEWED,
    STATE_PENDING,
    OverviewData,
)

STATE_COLORS = {
    STATE_APPROVED_ZERO: "#7fc97f",     # green
    STATE_APPROVED_SHIFT: "#e6b800",    # gold
    STATE_PENDING: "#dddddd",           # pale grey
    STATE_NOT_REVIEWED: "#ffffff",
    STATE_MISSING_BLOCK: "#555555",     # dark grey
}
LEGEND = (
    (STATE_APPROVED_ZERO, "approved, shift 0"),
    (STATE_APPROVED_SHIFT, "approved, shift (ms)"),
    (STATE_PENDING, "draft"),
    (STATE_NOT_REVIEWED, "not reviewed"),
    (STATE_MISSING_BLOCK, "no such block"),
)
HATCH = Qt.BDiagPattern     # cells that cannot be opened: session not loaded in this window, or data not updated yet


class OverviewTab(QWidget):
    def __init__(self, scan: Callable[[], OverviewData], navigable: Callable[[int], bool],
                 on_jump: Callable[[int, int], None]) -> None:
        super().__init__()
        self._scan, self._navigable, self._on_jump = scan, navigable, on_jump
        self._data: OverviewData | None = None
        layout = QVBoxLayout(self)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.table.cellClicked.connect(self._on_double_click)      # a single click opens the block too
        layout.addWidget(self.table, stretch=1)
        legend = QHBoxLayout()
        for state, text in LEGEND:
            swatch = QLabel(f"  {text}  ")
            swatch.setStyleSheet(f"background: {STATE_COLORS[state]}; border: 1px solid #888888; "
                                 f"color: {'white' if state == STATE_MISSING_BLOCK else 'black'};")
            legend.addWidget(swatch)
        hatched = QLabel("  hatched: not loaded here or data not updated  ")
        hatched.setStyleSheet("border: 1px solid #888888;")
        legend.addWidget(hatched)
        legend.addStretch(1)
        layout.addLayout(legend)

    @property
    def data(self) -> OverviewData:
        return self._data

    def refresh(self) -> None:
        self.apply(self._scan())

    def apply(self, data: OverviewData) -> None:
        """Show scanned data (the scan itself may have run in a worker thread)."""
        self._data = data
        table = self.table
        table.clear()
        table.setRowCount(len(data.rows))
        table.setColumnCount(len(data.block_numbers))
        table.setHorizontalHeaderLabels([str(n) for n in data.block_numbers])
        table.setVerticalHeaderLabels([f"{r.neuron}  {r.label}  {r.neuron_type}" for r in data.rows])
        for i, row in enumerate(data.rows):
            for j, number in enumerate(data.block_numbers):
                self._set_item(i, j, row, number)
        table.resizeColumnsToContents()

    def _set_item(self, i: int, j: int, row, number: int) -> None:
        data = self._data
        can_open = self._navigable(row.neuron)
        if not data.found[row.neuron]:
            why = "session folder not found"
        elif not data.ready[row.neuron]:
            why = "data not updated yet"
        else:
            why = "session not loaded in this window"
        cell = data.cells.get((row.neuron, number))
        state = cell.state if cell else STATE_MISSING_BLOCK
        text = {STATE_APPROVED_ZERO: "0", STATE_APPROVED_SHIFT: f"{cell.shift_ms:+d}".replace("-", "\u2212")
                if cell else "", STATE_PENDING: "draft"}.get(state, "")
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignCenter)
        item.setToolTip(f"{row.label} block {number}\n" + (cell.tooltip if cell else "No such block")
                        + ("" if can_open or not cell else f"\n({why}: cannot be opened)"))
        color = QColor(STATE_COLORS[state])
        if state == STATE_MISSING_BLOCK:
            item.setForeground(QBrush(QColor("white")))
        if cell and not can_open:
            item.setBackground(QBrush(color.darker(115), HATCH))
        else:
            item.setBackground(QBrush(color))
        self.table.setItem(i, j, item)

    def update_cell(self, neuron: int, number: int, cell) -> bool:
        """Replace one cell (after a save) without scanning anything; False if the grid has no such cell."""
        data = self._data
        if data is None or number not in data.block_numbers:
            return False
        i = next((k for k, r in enumerate(data.rows) if r.neuron == neuron), None)
        if i is None:
            return False
        data.cells[(neuron, number)] = cell
        self._set_item(i, data.block_numbers.index(number), data.rows[i], number)
        return True

    def _on_double_click(self, row: int, column: int) -> None:
        data = self._data
        neuron = data.rows[row].neuron
        number = data.block_numbers[column]
        if (neuron, number) in data.cells and self._navigable(neuron):
            self._on_jump(neuron, number)
