"""Desktop review window: one constant camera-vs-nerve shift per neuron x block.

Stacked lanes share the nerve-time axis. The nerve signals (TTL band, spikes,
firing rate) are fixed; every camera lane (LED state and edge markers, contact
depth, contact area, hand speed) moves with the shift. The window writes the
decision sidecar directly: ``pending_review`` when leaving an edited block,
``review_completed`` on Save / approve.
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QKeyEvent, QKeySequence, QPainter
from PyQt5.QtWidgets import (
    QComboBox,
    QStyle,
    QTabWidget,
    QCheckBox,
    QAbstractSpinBox,
    QApplication,
    QShortcut,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..alignment_decision import (
    STATUS_PENDING_REVIEW,
    STATUS_REVIEW_COMPLETED,
    AlignmentDecision,
    AlignmentDecisionError,
    AlignmentLimits,
    decision_path,
    load_or_default,
    now_timestamp,
    read_auto_placement,
    write_decision,
)
from ..overview import (OverviewData, STATE_APPROVED_SHIFT, STATE_APPROVED_ZERO, block_number_of,
                        cell_for_entry)
from ..slider_scale import SymLogScale
from ..review_blocks import BlockEntry
from .background import BackgroundRunner
from .overview_tab import OverviewTab
from ..block_cache import BlockCache
from ..review_data import BlockSignals, gesture_label, load_block_signals, touch_bands
from ..touch_delay import DelayParams, DelayStats, delays_ms, suggest_shift, summarize_delays

logger = logging.getLogger(__name__)

NERVE_COLOR = "#555555"
CAMERA_COLOR = "#0072B2"      # Okabe-Ito blue
SPIKE_COLOR = "#D55E00"       # Okabe-Ito vermillion
LED_EDGE_COLOR = "#E69F00"    # Okabe-Ito orange
EDGE_DEPTH_COLOR = "#009E73"  # Okabe-Ito bluish green: edge-projected depth rows
RATE_COLOR = "#000000"
ZERO_LINE_COLOR = "#cccccc"
TTL_BAND_COLOR = "#999999"
MS_PER_S = 1000.0
VIEW_GRID = "grid6"
BAND_SINGLE_TOUCH = "single_touch"
BAND_CONTACT = "contact_detected"
BAND_MODES = (BAND_SINGLE_TOUCH, BAND_CONTACT)
VIEW_SINGLE = "single"
DEFAULT_VIEWS = (VIEW_GRID, VIEW_SINGLE)


@dataclass(frozen=True)
class ViewOptions:
    initial_view_span_s: float
    touch_view_halfwidth_s: float
    depth_headroom_fraction: float     # free space above the highest visible depth
    depth_default_max_mm: float        # depth axis maximum when no depth is visible
    show_contact_area_panel: bool      # initial state of the "Contact area" checkbox
    show_hand_speed_panel: bool        # initial state of the "Hand speed" checkbox
    show_led_ttl_panel: bool           # initial state of the "LED/TTL" checkbox
    grid_rows: int                     # touch grid of the "6 touches" view
    grid_columns: int
    default_view: str                  # "grid6" or "single"
    advance_after_approve: bool = False  # after a successful Save / approve, open the next unreviewed block
    show_single_touch_bands: bool = True      # alternating red / green background band per approved single touch
    band_colors: tuple = ("#44ff44", "#ff4444")   # even-indexed touches, odd-indexed touches (single-touch review GUI)
    band_alpha: float = 0.12
    band_tail_ms: float = 33.0                # a band extends this far past the touch's last frame
    band_mode: str = "single_touch"           # "single_touch" (alternating bands) | "contact_detected" (one colour)
    contact_band_color: str = "#b39ddb"       # shading of contact_detected == 1 in the contact_detected mode
    contact_band_alpha: float = 0.25

    def __post_init__(self) -> None:
        if self.band_mode not in BAND_MODES:
            raise ValueError(f"band_mode must be one of {BAND_MODES}, got {self.band_mode!r}")
        if self.default_view not in DEFAULT_VIEWS:
            raise ValueError(f"default_view must be one of {DEFAULT_VIEWS}, got {self.default_view!r}")


def _format_stats(stats: DelayStats) -> str:
    if stats.n == 0:
        return "no usable touch"
    return f"{100 * stats.negative_share:.0f} % neg, med {stats.median_ms:+.0f} ms (n={stats.n})"


def _help(text: str) -> QLabel:
    """A small [?] whose hover tooltip holds the explanation kept out of the layout."""
    label = QLabel("[?]")
    label.setToolTip(text)
    label.setStyleSheet("color: #666666;")
    return label


@contextmanager
def _timed(step: str):
    """Log how long a GUI-thread step took (INFO), so a stall shows up in the window's log."""
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("step %-22s %.3f s", step, time.perf_counter() - start)


class SliderTicks(QWidget):
    """Tick labels under a slider, placed with the slider's own value-to-position mapping."""

    def __init__(self, slider: QSlider, labels_ms, scale_getter) -> None:
        super().__init__()
        self._slider, self._labels, self._scale = slider, tuple(labels_ms), scale_getter
        self.setFixedHeight(16)

    def paintEvent(self, _event) -> None:
        scale = self._scale()
        painter = QPainter(self)
        painter.setPen(Qt.darkGray)
        handle = self._slider.style().pixelMetric(QStyle.PM_SliderLength, None, self._slider)
        span = max(self.width() - handle, 1)
        for ms in self._labels:
            if abs(ms) > scale.range_ms:
                continue
            pos = scale.position_of(ms)
            x = handle / 2 + (pos + scale.positions) / (2 * scale.positions) * span
            text = str(ms)
            half = painter.fontMetrics().horizontalAdvance(text) / 2
            painter.drawLine(int(x), 0, int(x), 3)
            painter.drawText(int(x - half), 4, int(2 * half) + 2, 12, Qt.AlignLeft, text)


class AlignmentReviewWindow(QMainWindow):
    SPIN_LIMIT_MS = 1_000_000      # numeric field range when the shift is unbounded (Qt needs a finite one)

    def __init__(self, blocks: Sequence[BlockEntry], limits: AlignmentLimits, delay_params: DelayParams,
                 view: ViewOptions, reviewer: str, *, start_index: int = 0,
                 overview_scan: Optional[Callable[[], OverviewData]] = None,
                 loader: Callable[[Path, DelayParams], BlockSignals] = load_block_signals,
                 background: bool = False, neuron_of: Optional[dict] = None) -> None:
        super().__init__()
        if not blocks:
            raise ValueError("no block to review")
        self._blocks, self._limits, self._params = list(blocks), limits, delay_params
        self._view, self._reviewer, self._loader = view, reviewer, loader
        self._index = -1
        self._busy = False
        self._signals: Optional[BlockSignals] = None
        self._decision: Optional[AlignmentDecision] = None
        self._dirty = False
        self._camera_lines: list = []     # (Line2D, base x array in seconds)
        self._camera_artists: list = []   # (touch band / label, x at shift 0 in seconds)
        self._touch_cursor = -1
        self._grid_mode = view.default_view == VIEW_GRID
        self._band_mode = view.band_mode           # kept when the touch, block or session changes
        self._grid_first = 0              # first touch (rank) of the grid page
        self._grid_pairs: list = []       # (touch rank, IFF axes, depth axes) of the grid page
        self._pairs: list = []            # (IFF axes, depth axes) the depth autoscale applies to
        self._order = np.zeros(0, int)    # touch ranks -> index into the onsets
        self.setWindowTitle("Manual alignment review")
        self._overview_scan = overview_scan
        self._neuron_of = dict(neuron_of or {})
        self._sessions: list = []                    # session ids in block order
        self._session_indices: dict = {}             # session id -> global block indices
        for i, e in enumerate(self._blocks):
            self._session_indices.setdefault(self._session_of(e.label), []).append(i)
        self._sessions = list(self._session_indices)
        self._reviewed: dict = {}                    # block label -> review_completed (filled by the scan / lazily)
        self._cache = BlockCache(neighbours=1)       # the shown block and its two neighbours
        self._loading_index: Optional[int] = None    # block being fetched for display
        self._in_flight: set = set()                 # blocks being fetched (shown or prefetched)
        self._background = background
        self._runner = BackgroundRunner(synchronous=not background)
        self._runner.done.connect(self._on_block_fetched)
        self._scan_running = False
        self._scan_runner = BackgroundRunner(synchronous=True, max_workers=1) if not background else BackgroundRunner(max_workers=1)
        self._scan_runner.done.connect(self._on_scan_done)
        self._build_ui()
        self.load_block(start_index)
        self._refresh_overview()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self._tabs = QTabWidget()
        self.setCentralWidget(self._tabs)
        central = QWidget()
        self._tabs.addTab(central, "Review")
        layout = QVBoxLayout(central)
        self._session_combo = QComboBox()
        self._session_combo.setToolTip("Neuron / session under review; switching opens its first unreviewed block")
        self._session_combo.addItems([self._session_item_text(sid) for sid in self._sessions])
        self._session_combo.currentIndexChanged.connect(self._on_session_chosen)
        selector = QHBoxLayout()
        selector.addWidget(QLabel("Neuron:"))
        selector.addWidget(self._session_combo)
        selector.addStretch(1)
        layout.addLayout(selector)
        self._overview = None
        if self._overview_scan is not None:
            self._overview = OverviewTab(self._overview_scan, self._session_is_open, self.jump_to_block)
            self._tabs.addTab(self._overview, "Overview")
            self._tabs.currentChanged.connect(
                lambda i: self._refresh_overview() if self._tabs.widget(i) is self._overview else None)

        self._figure = Figure(figsize=(12, 8))
        self._canvas = FigureCanvasQTAgg(self._figure)
        layout.addWidget(NavigationToolbar2QT(self._canvas, self))   # zoom and pan
        layout.addWidget(self._canvas, stretch=1)

        head = QHBoxLayout()
        self._title = QLabel()
        self._status = QLabel()
        self._decision_help = _help("")
        self._feedback = QLabel()                 # result of the last save / load: green when fine, red when refused
        self._feedback.setTextFormat(Qt.RichText)
        for widget in (self._title, self._status, self._decision_help):
            head.addWidget(widget)
        head.addStretch(1)
        head.addWidget(self._feedback)
        layout.addLayout(head)

        shift_row = QHBoxLayout()
        shift_row.addWidget(QLabel("Shift (ms)"))
        shift_row.addWidget(_help(
            "<b>Camera shift</b>, whole ms within the configured bound (one camera frame).<br>"
            "+ moves every camera-derived signal (LED, contact, depth, area, hand motion, frame index) "
            "later against the nerve signals; - earlier. The nerve signals (TTL, spikes, IFF) never move.<br>"
            "Firing before contact (negative delays) needs a negative shift.<br>"
            "After a shift the LED no longer matches the TTL: that gap is the record of the decision."))
        bound = self._limits.max_abs_shift_ms
        lim = int(bound) if bound is not None else self.SPIN_LIMIT_MS     # the field takes any value when unbounded
        self._scale = SymLogScale(float(self._limits.slider_range_ms if bound is None
                                        else min(bound, self._limits.slider_range_ms)),
                                  self._limits.slider_log_linear_ms, self._limits.slider_positions)
        step = max(1, int(round(self._limits.step_ms)))
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setRange(-self._scale.positions, self._scale.positions)   # symmetric-log positions
        self._slider.setSingleStep(1)
        self._slider.setPageStep(10)
        self._spin = QSpinBox()
        self._spin.setRange(-lim, lim)
        self._spin.setSingleStep(step)
        self._spin.setSuffix(" ms")
        self._slider.valueChanged.connect(self._on_slider)
        self._spin.valueChanged.connect(self.set_shift)
        slider_column = QVBoxLayout()
        slider_column.setSpacing(0)
        slider_column.addWidget(self._slider)
        slider_column.addWidget(SliderTicks(self._slider, self._limits.slider_tick_labels_ms, lambda: self._scale))
        shift_row.addLayout(slider_column, stretch=1)
        shift_row.addWidget(self._spin)
        layout.addLayout(shift_row)

        reason_row = QHBoxLayout()
        reason_row.addWidget(QLabel("Reason"))
        reason_row.addWidget(_help("Free text, required to approve a shift other than 0."))
        self._reason = QLineEdit()
        self._reason.textEdited.connect(self._mark_dirty)
        reason_row.addWidget(self._reason, stretch=1)
        layout.addLayout(reason_row)

        numbers = QHBoxLayout()
        self._summary = QLabel()
        self._summary.setTextFormat(Qt.RichText)
        self._suggestion = QLabel()
        self._summary_help = _help("")
        numbers.addWidget(self._summary)
        numbers.addWidget(self._summary_help)
        numbers.addStretch(1)
        numbers.addWidget(self._suggestion)
        layout.addLayout(numbers)

        panels = QHBoxLayout()
        panels.addWidget(QLabel("Panels:"))
        self._show_led = QCheckBox("LED/TTL")
        self._show_area = QCheckBox("Contact area")
        self._show_speed = QCheckBox("Hand speed")
        for box, initial in ((self._show_led, self._view.show_led_ttl_panel),
                             (self._show_area, self._view.show_contact_area_panel),
                             (self._show_speed, self._view.show_hand_speed_panel)):
            box.setChecked(initial)
            box.toggled.connect(self._rebuild_panels)
            panels.addWidget(box)
        self._grid_button = QPushButton(f"{self._view.grid_rows * self._view.grid_columns} touches")
        self._grid_button.setCheckable(True)
        self._grid_button.setToolTip("Grid of single touches (arrows page through the touches; the LED/TTL, "
                                     "area and speed panels are hidden in this view)")
        self._grid_button.setChecked(self._grid_mode)         # set before the signal is connected
        self._grid_button.toggled.connect(self.set_grid_mode)
        panels.addWidget(self._grid_button)
        self._band_button = QPushButton()
        self._band_button.setCheckable(True)
        self._band_button.setToolTip("Background shading: alternating green / red single touches (labelled with their id), "
                                     "or one colour where contact is detected")
        self._band_button.setChecked(self._band_mode == BAND_CONTACT)
        self._band_button.toggled.connect(lambda on: self.set_band_mode(BAND_CONTACT if on else BAND_SINGLE_TOUCH))
        panels.addWidget(self._band_button)
        self._update_band_button()
        panels.addStretch(1)
        layout.addLayout(panels)

        nav = QHBoxLayout()
        self._touch_position = QLabel()
        self._block_position = QLabel()
        for label in (self._touch_position, self._block_position):
            label.setStyleSheet("font-weight: bold;")
        nav.addWidget(self._touch_position)
        nav.addStretch(1)
        nav.addWidget(self._block_position)
        layout.addLayout(nav)

        buttons = QHBoxLayout()
        tips = {"< Previous touch": "Previous touch or page (Left arrow)",
                "Next touch >": "Next touch or page (Right arrow)"}
        for text, slot in (("< Previous touch", lambda: self.goto_touch(-1)),
                           ("Next touch >", lambda: self.goto_touch(+1)),
                           ("<< Previous block", lambda: self.goto_block(-1)),
                           ("Next block >>", lambda: self.goto_block(+1)),
                           ("Reset to 0", self.reset_shift),
                           ("Save / approve", self.approve)):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, f=slot: f())
            if text in tips:
                button.setToolTip(tips[text])
                setattr(self, "_prev_touch_button" if text.startswith("<") else "_next_touch_button", button)
            buttons.addWidget(button)
            if text.startswith("Save"):
                self._approve_button = button
        layout.addLayout(buttons)
        self._prev_block_button, self._next_block_button = (
            buttons.itemAt(2).widget(), buttons.itemAt(3).widget())
        self._reset_button = buttons.itemAt(4).widget()
        self._busy_widgets = [self._band_button, self._slider, self._spin, self._reason, self._prev_touch_button,
                              self._next_touch_button, self._reset_button, self._approve_button,
                              self._grid_button, self._show_led, self._show_area, self._show_speed]

        # Left / Right = previous / next touch, whatever has focus (the slider included);
        # the shift field and the reason box keep the arrows for text editing.
        for key, step in ((Qt.Key_Left, -1), (Qt.Key_Right, +1)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ApplicationShortcut)
            shortcut.activated.connect(lambda step=step, key=key: self._on_arrow(key, step))
            setattr(self, f"_shortcut_{'left' if step < 0 else 'right'}", shortcut)

    # ------------------------------------------------------------ overview
    @staticmethod
    def _session_of(label: str) -> str:
        return label.rsplit("_semicontrolled_", 1)[0]

    def _is_reviewed(self, index: int, *, read: bool) -> Optional[bool]:
        """Whether block ``index`` is review_completed: known from the scan or a save; read from disk only if allowed."""
        entry = self._blocks[index]
        if entry.label not in self._reviewed and read:
            self._reviewed[entry.label] = cell_for_entry(entry, self._limits).state in (
                STATE_APPROVED_ZERO, STATE_APPROVED_SHIFT)
        return self._reviewed.get(entry.label)

    def _session_item_text(self, session: str) -> str:
        indices = self._session_indices[session]
        known = [self._is_reviewed(i, read=not self._background) for i in indices]
        done = "?" if any(k is None for k in known) else str(sum(known))
        neuron = self._neuron_of.get(session)
        name = f"neuron {neuron} \u2014 {session}" if neuron is not None else session
        return f"{name} (reviewed {done}/{len(indices)})"

    def _refresh_session_items(self) -> None:
        for k, session in enumerate(self._sessions):
            self._session_combo.setItemText(k, self._session_item_text(session))

    def _sync_session_combo(self) -> None:
        k = self._sessions.index(self._session_of(self._blocks[self._index].label))
        if self._session_combo.currentIndex() != k:
            self._session_combo.blockSignals(True)
            self._session_combo.setCurrentIndex(k)
            self._session_combo.blockSignals(False)

    def _first_unreviewed_of(self, session: str) -> int:
        """First block of the session without a completed decision (its first block when all are done)."""
        indices = self._session_indices[session]
        return next((i for i in indices if not self._is_reviewed(i, read=True)), indices[0])

    def _on_session_chosen(self, k: int) -> None:
        """Switch session from the selector: an unsaved edit is kept as a draft (status line says so)."""
        if not 0 <= k < len(self._sessions):
            return
        self._save_draft_if_dirty()
        self.load_block(self._first_unreviewed_of(self._sessions[k]))

    def _next_unreviewed(self, after: int) -> Optional[int]:
        """Next block after ``after`` (wrapping, across sessions) not review_completed."""
        n = len(self._blocks)
        return next((j for j in ((after + step) % n for step in range(1, n))
                     if not self._is_reviewed(j, read=True)), None)

    def _loaded_sessions(self) -> set:
        return {e.label.rsplit("_semicontrolled_", 1)[0] for e in self._blocks}

    def _session_is_open(self, neuron: int) -> bool:
        """Cells of a neuron open only if its session is loaded here and its data are updated."""
        data = self._overview.data
        row = next(r for r in data.rows if r.neuron == neuron)
        return row.session_id in self._loaded_sessions() and data.ready.get(neuron, False)

    def _refresh_overview(self) -> None:
        """Rescan the decisions; in background mode the scan (disk reads) runs in a worker, not on the GUI thread."""
        if self._overview is None:
            return
        if not self._background:
            self._overview.refresh()
            self._refresh_session_items()
        elif not self._scan_running:
            self._scan_running = True
            self._scan_runner.submit("overview", self._timed_scan)

    def _timed_scan(self):
        start = time.perf_counter()
        data = self._overview_scan()
        statuses = {e.label: cell_for_entry(e, self._limits).state in (STATE_APPROVED_ZERO, STATE_APPROVED_SHIFT)
                    for e in self._blocks}
        logger.info("worker overview scan: %.3f s", time.perf_counter() - start)
        return data, statuses

    def _on_scan_done(self, _key, data, error) -> None:
        self._scan_running = False
        if error is not None:
            self._set_feedback(f"Overview scan failed: {error}", ok=False)
            logger.error("overview scan failed: %s", error)
            return
        data, statuses = data
        self._reviewed.update(statuses)
        self._refresh_session_items()
        with _timed("overview apply"):
            self._overview.apply(data)
            if self._index >= 0:
                self._update_overview_cell()      # a save made while the scan ran must not be lost

    def jump_to_block(self, neuron: int, block_number: int) -> None:
        """Open a block of the Overview in the review tab (saving a pending edit as a draft first)."""
        row = next(r for r in self._overview.data.rows if r.neuron == neuron)
        for i, entry in enumerate(self._blocks):
            if entry.label.startswith(row.session_id + "_") and block_number_of(entry.label) == block_number:
                self._save_draft_if_dirty()
                self.load_block(i)
                self._tabs.setCurrentIndex(0)
                return

    def _on_arrow(self, key: int, step: int) -> None:
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QAbstractSpinBox)):
            # being edited: hand the key to the widget as a normal key press
            QApplication.sendEvent(focus, QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))
            QApplication.sendEvent(focus, QKeyEvent(QEvent.KeyRelease, key, Qt.NoModifier))
            return
        self.goto_touch(step)

    # ------------------------------------------------------------ drawing
    def _ttl_band(self, ax, rows: slice) -> None:
        s = self._signals
        ax.fill_between(s.time_s[rows], 0, 1, where=np.nan_to_num(s.ttl[rows], nan=0.0) > 0, step="post",
                        transform=ax.get_xaxis_transform(), color=TTL_BAND_COLOR, alpha=0.18, linewidth=0)

    def _draw_touch_bands(self, ax, t: np.ndarray) -> None:
        """Alternating translucent red / green band per approved single touch (camera data: they follow the shift).

        Only the bands overlapping the plotted rows are drawn; frames outside any touch get none.
        """
        if not self._view.show_single_touch_bands or self._signals is None or not len(t):
            return
        s = self._signals
        if self._band_mode == BAND_CONTACT:
            for start, end in s.contact_spans:
                if end < t[0] or start > t[-1]:
                    continue
                span = ax.axvspan(start, end, color=self._view.contact_band_color,
                                  alpha=self._view.contact_band_alpha, zorder=0, lw=0)
                self._camera_artists.append((span, float(start)))
            return
        bands = touch_bands(s.frame_time_s, s.frame_touch_id, self._view.band_tail_ms / MS_PER_S)
        for index, (start, end, touch_id) in enumerate(bands):
            if end < t[0] or start > t[-1]:
                continue
            color = self._view.band_colors[index % 2]
            span = ax.axvspan(start, end, color=color, alpha=self._view.band_alpha, zorder=0, lw=0)
            label = ax.text(start, 0.99, f"{touch_id:g}", transform=ax.get_xaxis_transform(), fontsize=6,
                            va="top", ha="left", color="0.25", clip_on=True)
            self._camera_artists.append((span, float(start)))
            self._camera_artists.append((label, float(start)))

    def _draw_onset_markers(self, ax, t: np.ndarray) -> None:
        """Vertical onset marks: solid dark = detected contact onset, dotted magenta = single-touch segment start."""
        if self._signals is None or not len(t):
            return
        o = self._signals.onsets
        visible = (o.first_frame_s >= t[0]) & (o.first_frame_s <= t[-1])
        for segment, style in ((False, dict(color="0.2", lw=0.8, ls="-")), (True, dict(color="#cc79a7", lw=1.4, ls=":"))):
            x = o.first_frame_s[visible & (o.from_segment == segment)]
            if not len(x):
                continue
            xs = np.repeat(x, 3)
            ys = np.tile([0.0, 1.0, np.nan], len(x))
            xs[2::3] = np.nan
            line, = ax.plot(xs, ys, transform=ax.get_xaxis_transform(), zorder=1, **style)
            self._cam(line, xs)

    def _draw_pair(self, ax_spk, rows: slice, *, legend: bool, left_label: bool, right_label: bool):
        """IFF (left) with spike ticks and contact depth (right, twin) on ``ax_spk``; return the twin."""
        s = self._signals
        t = s.time_s[rows]
        self._ttl_band(ax_spk, rows)
        ax_spk.plot(t, s.rate[rows], color=RATE_COLOR, lw=0.9, label="IFF (nerve)")
        spikes = s.spikes_s[(s.spikes_s >= t[0]) & (s.spikes_s <= t[-1])] if len(t) else s.spikes_s[:0]
        ax_spk.vlines(spikes, 0, 0.06, transform=ax_spk.get_xaxis_transform(),
                      colors=SPIKE_COLOR, linewidths=0.6, label="spikes")
        ax_spk.tick_params(axis="y", colors=RATE_COLOR)
        ax_depth = ax_spk.twinx()
        in_view = (s.frame_time_s >= t[0]) & (s.frame_time_s <= t[-1]) if len(t) else s.frame_time_s < 0
        self._cam(ax_depth.plot(s.frame_time_s[in_view], s.frame_depth[in_view], ".", color=CAMERA_COLOR, ms=4,
                                label="depth, camera frames")[0], s.frame_time_s[in_view])
        self._cam(ax_depth.plot(t, s.depth_1khz[rows], color=CAMERA_COLOR, lw=1.1, alpha=0.8,
                                label="depth, 1 kHz")[0], t)
        edge_depth = np.where(s.edge_flag[rows], s.depth_1khz[rows], np.nan)
        self._cam(ax_depth.plot(t, edge_depth, color=EDGE_DEPTH_COLOR, lw=2.2, ls="--",
                                label="depth, edge-projected rows")[0], t)
        ax_depth.axhline(0.0, color=ZERO_LINE_COLOR, lw=0.6, zorder=0)    # depth 0, behind the data
        self._draw_touch_bands(ax_spk, t)
        self._draw_onset_markers(ax_spk, t)
        ax_depth.tick_params(axis="y", colors=CAMERA_COLOR)
        if left_label:
            ax_spk.set_ylabel("IFF (Hz)", color=RATE_COLOR)
        if right_label:
            ax_depth.set_ylabel("contact depth (mm)", color=CAMERA_COLOR)
        if legend:
            handles = ax_spk.get_legend_handles_labels()[0] + ax_depth.get_legend_handles_labels()[0]
            labels = ax_spk.get_legend_handles_labels()[1] + ax_depth.get_legend_handles_labels()[1]
            ax_depth.legend(handles, labels, loc="upper right", fontsize=7, ncol=2)
        self._pairs.append((ax_spk, ax_depth))
        ax_spk.callbacks.connect("xlim_changed", lambda _ax, pair=(ax_spk, ax_depth): self._rescale_pair(*pair))
        return ax_depth

    def _build_axes(self) -> None:
        self._figure.clear()
        self._camera_lines, self._pairs, self._grid_pairs = [], [], []
        self._camera_artists = []        # (band or label, its x at shift 0 in seconds)
        self._ax_led = self._ax_spk = self._ax_area = self._ax_speed = None
        if self._grid_mode:
            self._build_grid()
        else:
            self._build_single()
        self._rescale_depth()
        if not self._grid_mode:
            self._figure.tight_layout(rect=(0, 0, 1, 0.97))
        self._figure.text(0.005, 0.995, self.gesture_text(), ha="left", va="top", fontsize=10, fontweight="bold")

    def _build_single(self) -> None:
        s = self._signals
        # Hidden panels are left out of the layout, so the others expand into the freed height.
        show_led, show_area, show_speed = (self._show_led.isChecked(), self._show_area.isChecked(),
                                           self._show_speed.isChecked())
        ratios = ([1.1] if show_led else []) + [2.6] + ([1.0] if show_area else []) + ([1.0] if show_speed else [])
        axes = list(self._figure.subplots(len(ratios), 1, sharex=True, squeeze=False,
                                          gridspec_kw={"height_ratios": ratios})[:, 0])
        it = iter(axes)
        self._ax_led = next(it) if show_led else None
        self._ax_spk = next(it)
        self._ax_area = next(it) if show_area else None
        self._ax_speed = next(it) if show_speed else None
        t = s.time_s
        everything = slice(None)
        for ax in (self._ax_led, self._ax_area, self._ax_speed):
            if ax is not None:
                self._ttl_band(ax, everything)
        if self._ax_led is not None:
            self._cam(self._ax_led.plot(t, s.led_on, drawstyle="steps-post",
                                        color=CAMERA_COLOR, lw=1.0, label="LED state (camera)")[0], t)
            edges = s.led_edge_s
            self._cam(self._ax_led.plot(edges, np.full(len(edges), 0.5), linestyle="none", marker="v",
                                        color=LED_EDGE_COLOR, ms=5, label="LED edges")[0], edges)
            self._ax_led.set_ylabel("LED / TTL band")
            self._ax_led.legend(loc="upper right", fontsize=7, ncol=2)
        self._ax_depth = self._draw_pair(self._ax_spk, everything, legend=True, left_label=True, right_label=True)
        if self._ax_area is not None:
            self._cam(self._ax_area.plot(s.frame_time_s, s.frame_area, ".-", color=CAMERA_COLOR, ms=3,
                                         lw=0.6)[0], s.frame_time_s)
            self._ax_area.set_ylabel("contact area")
        if self._ax_speed is not None:
            self._cam(self._ax_speed.plot(s.frame_time_s, s.frame_speed, ".-", color=CAMERA_COLOR, ms=3,
                                          lw=0.6)[0], s.frame_time_s)
            self._ax_speed.set_ylabel("hand speed (mm/s)")
        axes[-1].set_xlabel("nerve time (s)")

    @property
    def grid_size(self) -> int:
        return self._view.grid_rows * self._view.grid_columns

    def _build_grid(self) -> None:
        """One IFF+depth plot per touch of the page; plots with no touch left are not created."""
        s = self._signals
        rows, cols = self._view.grid_rows, self._view.grid_columns
        half = self._view.touch_view_halfwidth_s
        # rows kept beyond the touch window so the shifted camera lines stay inside the data
        self._grid_margin_ms = max(self._limits.slider_range_ms, abs(self.shift_ms))
        margin = self._grid_margin_ms / MS_PER_S
        first = self._grid_first
        for slot in range(self.grid_size):
            rank = first + slot
            if rank >= len(self._order):
                break
            ax = self._figure.add_subplot(rows, cols, slot + 1)
            centre = float(s.onsets.first_frame_s[self._order[rank]])
            lo = int(np.searchsorted(s.time_s, centre - half - margin))
            hi = int(np.searchsorted(s.time_s, centre + half + margin, side="right"))
            ax_depth = self._draw_pair(ax, slice(lo, max(hi, lo + 1)), legend=slot == 0,
                                       left_label=slot % cols == 0, right_label=slot % cols == cols - 1)
            ax.set_xlim(centre - half, centre + half)
            # fixed label positions and margins: matplotlib's automatic ones measure every tick label of the
            # twin axes on each draw, the dominant cost of a redraw (see the plan, responsiveness)
            ax.yaxis.set_label_coords(-0.14, 0.5)
            ax_depth.yaxis.set_label_coords(1.14, 0.5)
            self._grid_pairs.append((rank, ax, ax_depth))
        self._figure.subplots_adjust(left=0.07, right=0.93, top=0.92, bottom=0.07, wspace=0.42, hspace=0.32)
        self._update_grid_titles()

    def _update_grid_titles(self) -> None:
        s = self._signals
        default, _ext, _first = delays_ms(s.onsets, s.spikes_s, float(self.shift_ms), self._params)

        def fmt(v):
            return "n/a" if not np.isfinite(v) else f"{v:+.0f}"
        for rank, ax, _depth in self._grid_pairs:
            i = self._order[rank]
            touch_id = self._signals.onsets.touch_id[i]
            if self._signals.onsets.from_segment[i]:
                ax.set_title(f"touch {touch_id:g} (#{rank + 1}) \u00b7 seg onset: {fmt(default[i])} ms", fontsize=8)
            else:
                ax.set_title(f"touch {touch_id:g} (#{rank + 1}): {fmt(default[i])} ms", fontsize=8)

    def set_grid_mode(self, enabled: bool) -> None:
        """Switch between the single-touch view and the touch grid, keeping the current touch."""
        enabled = bool(enabled)
        if self._grid_button.isChecked() != enabled:
            self._grid_button.blockSignals(True)
            self._grid_button.setChecked(enabled)
            self._grid_button.blockSignals(False)
        if enabled == self._grid_mode or self._signals is None:
            self._grid_mode = enabled
            return
        if enabled:
            self._grid_first = max(self._touch_cursor, 0) // self.grid_size * self.grid_size     # start of its page
            self._grid_mode = True
        else:
            self._touch_cursor = self._grid_first if len(self._order) else -1
            self._grid_mode = False
        self._build_axes()
        self._apply_shift()
        if not enabled:
            self._center_on_touch()
        self._refresh_labels()
        self._canvas.draw_idle()

    def _update_band_button(self) -> None:
        self._band_button.setText("Shading: contact detected" if self._band_mode == BAND_CONTACT
                                  else "Shading: single touches")

    def set_band_mode(self, mode: str) -> None:
        """Switch the background shading between single-touch bands and the contact-detected spans."""
        if mode not in BAND_MODES:
            raise ValueError(f"band mode must be one of {BAND_MODES}, got {mode!r}")
        self._band_mode = mode
        want = mode == BAND_CONTACT
        if self._band_button.isChecked() != want:
            self._band_button.blockSignals(True)
            self._band_button.setChecked(want)
            self._band_button.blockSignals(False)
        self._update_band_button()
        if self._signals is None:
            return
        xlim = None if self._grid_mode else self._ax_spk.get_xlim()
        self._build_axes()
        self._apply_shift()
        if xlim is not None:
            self._ax_spk.set_xlim(*xlim)
        self._canvas.draw_idle()

    def _rebuild_panels(self, _checked: bool = False) -> None:
        """Show or hide the LED, area and speed panels, keeping the x range and the live shift."""
        if self._signals is None or self._grid_mode:
            return          # the grid hides them whatever the boxes say; the boxes keep their state
        xlim = self._ax_spk.get_xlim()
        self._build_axes()
        self._apply_shift()
        self._ax_spk.set_xlim(*xlim)
        self._canvas.draw_idle()

    def _rescale_pair(self, ax_spk, ax_depth) -> None:
        """Depth axis: 0 (just below, so the zero line shows) to the highest visible depth plus headroom."""
        x0, x1 = sorted(ax_spk.get_xlim())
        peak = -np.inf
        for line, _base in self._camera_lines:
            if line.axes is not ax_depth:
                continue
            x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
            visible = y[(x >= x0) & (x <= x1) & np.isfinite(y)]
            if len(visible):
                peak = max(peak, float(visible.max()))
        top = self._view.depth_default_max_mm if not np.isfinite(peak) or peak <= 0 else peak
        top *= 1.0 + self._view.depth_headroom_fraction
        ax_depth.set_ylim(-0.04 * top, top)

    def _rescale_depth(self) -> None:
        for ax_spk, ax_depth in self._pairs:
            self._rescale_pair(ax_spk, ax_depth)

    def _cam(self, line, base_x: np.ndarray) -> None:
        self._camera_lines.append((line, np.asarray(base_x, float)))

    # ------------------------------------------------------------ block I/O
    @property
    def shift_ms(self) -> int:
        return int(self._spin.value())

    @property
    def decision(self) -> AlignmentDecision:
        return self._decision

    def _fetch(self, index: int):
        """Worker-thread part of a block load: the slow reads only (no Qt, no widget access)."""
        entry = self._blocks[index]
        start = time.perf_counter()
        result = self._loader(entry.csv_path, self._params), read_auto_placement(entry.frame_placement_csv)
        logger.info("worker load %s: %.3f s", entry.label, time.perf_counter() - start)
        return result

    def load_block(self, index: int) -> None:
        """Show a block: from the cache at once, otherwise fetched off the GUI thread with a Loading state."""
        index = int(np.clip(index, 0, len(self._blocks) - 1))
        cached = self._cache.get(index)
        if cached is not None:
            self._loading_index = None
            with _timed("show block (cached)"):
                self._show_block(index, *cached)
            return
        self._loading_index = index
        self._set_busy(True)
        self._title.setText(f"<b>Loading {self._blocks[index].label} ...</b>")
        if index not in self._in_flight:
            self._in_flight.add(index)
            self._runner.submit(index, self._fetch, index)

    def _on_block_fetched(self, index, result, error) -> None:
        self._in_flight.discard(index)
        if error is None:
            self._cache.put(index, result)
            self._cache.trim(self._loading_index if self._loading_index is not None else self._index)
        if index != self._loading_index:
            return                                  # a prefetch, or a block the reviewer already moved past
        self._loading_index = None
        if error is not None:
            self._set_busy(False)
            self._notify(f"Could not load {self._blocks[index].label}: {error}")
            return
        with _timed("show block (fetched)"):
            self._show_block(index, *result)

    def _prefetch_neighbours(self) -> None:
        if not self._background:
            return
        for index in (self._index + 1, self._index - 1):
            if 0 <= index < len(self._blocks) and self._cache.get(index) is None and index not in self._in_flight:
                self._in_flight.add(index)
                self._runner.submit(index, self._fetch, index)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for widget in self._busy_widgets:
            widget.setEnabled(not busy)
        if not busy:
            self._update_nav()

    def _show_block(self, index: int, signals: BlockSignals, auto) -> None:
        entry = self._blocks[index]
        self._index = index
        self._sync_session_combo()
        self._signals = signals
        self._cache.trim(index)
        self._decision = load_or_default(entry.decisions_dir, entry.label, self._limits, auto)
        self._decision.auto = auto
        self._dirty = False
        self._suggest()
        self._order = np.argsort(self._signals.onsets.first_frame_s, kind="stable")
        self._grid_first = 0
        self._build_axes()
        self._scale = self._scale.widened_to(int(self._decision.shift_ms))      # a stored shift beyond the range
        self._set_widgets(int(self._decision.shift_ms))
        self._reason.setText(self._decision.reason)
        self._touch_cursor = -1
        self._apply_shift()
        self._refresh_labels()
        if not self._grid_mode:
            t0 = float(self._signals.time_s[0])
            self._ax_spk.set_xlim(t0, t0 + self._view.initial_view_span_s)
        with _timed("canvas draw"):
            self._canvas.draw()
        self._set_busy(False)
        self._prefetch_neighbours()

    def _write(self, status: str) -> AlignmentDecision:
        d = replace(self._decision, shift_ms=self.shift_ms, reason=self._reason.text().strip(),
                    status=status, reviewer=self._reviewer, timestamp=now_timestamp())
        with _timed("write decision"):
            write_decision(decision_path(self._blocks[self._index].decisions_dir, d.block), d, self._limits)
        self._decision, self._dirty = d, False
        self._reviewed[d.block] = status == STATUS_REVIEW_COMPLETED
        self._session_combo.setItemText(self._sessions.index(self._session_of(d.block)),
                                        self._session_item_text(self._session_of(d.block)))
        with _timed("overview cell"):
            self._update_overview_cell()
        return d

    def _update_overview_cell(self) -> None:
        """After a save only the changed cell is re-read (its decision file); no block file is touched."""
        if self._overview is None or self._overview.data is None:
            return
        entry = self._blocks[self._index]
        row = next((r for r in self._overview.data.rows if entry.label.startswith(r.session_id + "_")), None)
        if row is not None:
            self._overview.update_cell(row.neuron, block_number_of(entry.label), cell_for_entry(entry, self._limits))

    def _save_draft_if_dirty(self) -> None:
        if self._dirty:
            label = self._blocks[self._index].label
            self._write(STATUS_PENDING_REVIEW)
            self._set_feedback(f"Unsaved edit of {label.split('_semicontrolled_')[0]} block "
                               f"{block_number_of(label):02d} kept as a draft (pending_review)", ok=True)

    def goto_block(self, step: int) -> None:
        target = (self._loading_index if self._loading_index is not None else self._index) + step
        indices = self._session_indices[self._session_of(self._blocks[self._index].label)]
        if target not in indices:
            return                      # block buttons stay within the session; the selector changes session
        self._save_draft_if_dirty()
        self.load_block(target)

    def approve(self) -> bool:
        """Write ``review_completed``; return False (with a message) if the rules refuse it."""
        with _timed("save/approve total"):
            try:
                saved = self._write(STATUS_REVIEW_COMPLETED)
            except AlignmentDecisionError as exc:
                self._notify(str(exc))
                return False
            except OSError as exc:                    # e.g. the synced folder is locked: never fail silently
                logger.exception("saving the decision failed")
                self._notify(f"The decision could not be written: {exc}")
                return False
            self._refresh_labels()
            message = f"Saved ✓ {block_number_of(saved.block):02d}: {saved.shift_ms:+d} ms"
            if self._view.advance_after_approve:
                nxt = self._next_unreviewed(self._index)
                if nxt is None:
                    self._advance_to_next_unreviewed()           # shows the "All loaded blocks reviewed" status
                    message += " - All loaded blocks reviewed"
                else:
                    message += f" - opening {self._blocks[nxt].label.split('_semicontrolled_')[0]} block {block_number_of(self._blocks[nxt].label):02d}"
                    self._advance_to_next_unreviewed()
            self._set_feedback(message, ok=True)
        return True

    def _advance_to_next_unreviewed(self) -> None:
        """Open the next block (in order, wrapping round, across the loaded sessions) not yet review_completed."""
        target = self._next_unreviewed(self._index)
        if target is None:
            self._status.setText("Status: <b>All loaded blocks reviewed</b>")
            return
        self.load_block(target)       # from the prefetch cache when it is the next block: instant

    def _set_feedback(self, text: str, *, ok: bool) -> None:
        color = "#1a7f37" if ok else "#c62828"
        self._feedback.setText(f"<b style='color:{color}'>{text}</b>")
        logger.info("feedback (%s): %s", "ok" if ok else "ERROR", text)

    def _notify(self, message: str) -> None:
        self._set_feedback(f"NOT saved: {message}", ok=False)         # red status line, then the message box
        QMessageBox.warning(self, "Cannot save", message)

    def reset_shift(self) -> None:
        self._reason.setText("")
        self.set_shift(0)

    # ---------------------------------------------------------------- shift
    def _set_widgets(self, shift_ms: int, *, move_slider: bool = True) -> None:
        """The numeric field holds the exact value; the slider shows its position on the log scale."""
        for widget, value in ((self._spin, shift_ms),
                              (self._slider, self._scale.position_of(shift_ms))):
            if widget is self._slider and not move_slider:
                continue
            widget.blockSignals(True)
            widget.setValue(value)            # the slider pins at its end; the field keeps the value
            widget.blockSignals(False)

    def _on_slider(self, position: int) -> None:
        self.set_shift(self._scale.shift_at(position), from_slider=True)

    def set_shift(self, value: int, *, from_slider: bool = False) -> None:
        bound = self._limits.max_abs_shift_ms
        value = int(round(value)) if bound is None else int(np.clip(round(value), -bound, bound))
        self._set_widgets(value, move_slider=not from_slider)
        self._dirty = True
        self._apply_shift()
        self._rescale_depth()
        self._refresh_labels()
        self._canvas.draw_idle()

    def _apply_shift(self) -> None:
        if self._grid_mode and abs(self.shift_ms) > self._grid_margin_ms:
            self._build_axes()                                 # a shift beyond the plotted rows: re-slice
        shift_s = self.shift_ms / MS_PER_S
        for line, base in self._camera_lines:
            line.set_xdata(base + shift_s)
        for artist, base in self._camera_artists:
            artist.set_x(base + shift_s)
        if self._grid_mode:
            self._update_grid_titles()
        s = self._signals
        summary = summarize_delays(s.onsets, s.spikes_s, float(self.shift_ms), self._params)
        fb = f" [{summary.projected.n_fallback} extrap.]" if summary.projected.n_fallback else ""
        self._summary.setText(
            f"<b>Projected:</b> {_format_stats(summary.projected)}{fb} &nbsp;|&nbsp; "
            f"Extrap.: {_format_stats(summary.extrapolated)} &nbsp;|&nbsp; "
            f"First frame: {_format_stats(summary.first_frame)}")
        self._summary_help.setToolTip(
            f"<b>Contact-to-first-spike delay</b> of the block's {summary.n_touches} single touches at the "
            f"current shift ({self.shift_ms:+d} ms); neg = share of negative delays, med = median.<br>"
            "<b>Projected</b> (default): contact start from the edge-projected rows, the pipeline's own estimate; "
            "a touch without a projected run uses the extrapolated onset (count shown as [k extrap.]).<br>"
            "<b>Extrap.</b>: first contact frame minus depth / depth slope of the first two contact frames, "
            "at most one frame earlier.<br>"
            "<b>First frame</b>: time of the first contact frame, an upper bound that lags the contact by up to "
            "one frame (reads too negative).<br>"
            "Touches count only with no spike in -300 to -100 ms; first spike within -100 to +200 ms.<br>"
            "<b>Segmentation onset</b> (dotted magenta mark, title 'seg onset'): a touch whose contact onset could not "
            "be detected (no no-contact frame before its first contact frame, e.g. the hand stays on the skin) starts at its "
            "single-touch segment; all three readings then equal the delay from that start, with no extrapolation.")

    def _suggest(self) -> None:
        s = self._signals
        sug = suggest_shift(s.onsets, s.spikes_s, self._params, self._limits.max_abs_shift_ms)
        if sug.shift_ms is None:
            text = "Suggested: n/a"
            tip = f"Not available: {sug.n_trials} usable trial(s)."
        else:
            text = f"Suggested: {sug.shift_ms:+d} ms" + (" (over bound)" if sug.exceeds_bound else "")
            tip = (f"Suggested minimal shift (a suggestion only, never applied): the shift making "
                   f"{int(100 * (1 - self._params.suggestion_trial_quantile))} % of the {sug.n_trials} trial means "
                   "of the projected-start delay non-negative."
                   + (f" It exceeds the +/-{self._limits.max_abs_shift_ms:g} ms bound." if sug.exceeds_bound else ""))
        self._suggestion.setText(text)
        self._suggestion.setToolTip(tip)

    def touch_position_text(self) -> str:
        n = len(self._order)
        if n == 0:
            if self._signals.n_approved_touches == 0:
                return "No approved single touch in this block"
            return (f"{self._signals.n_approved_touches} approved touches, none with a detected onset "
                    "(set review.onset_fallback: single_touch_segment to use the segment start)")
        if self._grid_mode:
            size = self.grid_size
            first, last = self._grid_first + 1, min(self._grid_first + size, n)
            return (f"Page {self._grid_first // size + 1} / {math.ceil(n / size)} \u00b7 "
                    f"touches {first}\u2013{last} of {n}")
        return f"Touch {self._touch_cursor + 1 if self._touch_cursor >= 0 else '-'} / {n}"

    def block_position_text(self) -> str:
        indices = self._session_indices[self._session_of(self._blocks[self._index].label)]
        text = f"Block {indices.index(self._index) + 1} / {len(indices)}"
        return text + (f" · {self.gesture_text()}" if self._signals is not None else "")

    def gesture_text(self) -> str:
        return gesture_label(self._signals.gesture_counts)

    def _update_nav(self) -> None:
        """Texts of the position indicators; previous / next greyed out at the first / last page, touch or block."""
        if self._signals is None:
            return
        n = len(self._order)
        self._touch_position.setText(self.touch_position_text())
        self._block_position.setText(self.block_position_text())
        if self._grid_mode:
            prev_ok, next_ok = self._grid_first > 0, self._grid_first + self.grid_size < n
        else:
            prev_ok, next_ok = self._touch_cursor > 0, self._touch_cursor < n - 1
        free = not self._busy
        self._prev_touch_button.setEnabled(free and prev_ok)
        self._next_touch_button.setEnabled(free and next_ok)
        indices = self._session_indices[self._session_of(self._blocks[self._index].label)]
        self._prev_block_button.setEnabled(self._index > indices[0])
        self._next_block_button.setEnabled(self._index < indices[-1])

    def _mark_dirty(self, *_args) -> None:
        self._dirty = True

    def _refresh_labels(self) -> None:
        d, entry = self._decision, self._blocks[self._index]
        page = ""
        if self._grid_mode and len(self._order):
            last = min(self._grid_first + self.grid_size, len(self._order))
            page = f"; touches {self._grid_first + 1}-{last} of {len(self._order)}"
        self._title.setText(f"<b>{entry.label}</b>  (block {self._index + 1} of {len(self._blocks)}{page})")
        a = d.auto

        def fmt(v, unit=""):
            return "n/a" if v is None else f"{v:.2f}{unit}"
        self._status.setText(f"Status: <b>{d.status}</b>" + (" (unsaved edits)" if self._dirty else ""))
        self._decision_help.setToolTip(
            f"Automatic placement: a = {fmt(a.a_ms, ' ms')}, P = {fmt(a.period_ms, ' ms')}, "
            f"status {a.status or 'n/a'}, residual SD {fmt(a.residual_sd_ms, ' ms')}<br>"
            f"Reviewer {d.reviewer or '-'}, saved {d.timestamp or '-'}")
        self.setWindowTitle(f"Manual alignment review - {entry.label}")
        self._update_nav()

    # ----------------------------------------------------------- navigation
    def _center_on_touch(self) -> None:
        if not len(self._order):
            return
        rank = int(np.clip(self._touch_cursor, 0, len(self._order) - 1))
        centre = float(self._signals.onsets.first_frame_s[self._order[rank]]) + self.shift_ms / MS_PER_S
        half = self._view.touch_view_halfwidth_s
        self._ax_spk.set_xlim(centre - half, centre + half)

    def goto_touch(self, step: int) -> None:
        """One touch in the single view; one page (``grid_size`` touches) in the grid view."""
        n = len(self._order)
        if n == 0:
            return
        if self._grid_mode:
            target = self._grid_first + step * self.grid_size
            if target < 0:
                target = 0
            if target >= n or target == self._grid_first:    # no page beyond the first or the last
                return
            self._grid_first = target
            self._build_axes()
            self._apply_shift()
            self._refresh_labels()
            self._canvas.draw_idle()
            return
        self._touch_cursor = int(np.clip(self._touch_cursor + step, 0, n - 1))
        self._center_on_touch()
        self._update_nav()
        self._canvas.draw_idle()
