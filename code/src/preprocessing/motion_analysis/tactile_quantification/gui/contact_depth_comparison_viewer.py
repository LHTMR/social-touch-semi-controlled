"""The window of the old-versus-new depth viewer: selection, playback, readout, trace.

Same layout rule as ``contact_depth_field_viewer``: the ``QtInteractor`` is the sole
central widget and every control lives in a bottom dock, because VTK's OpenGL surface takes
the mouse at OS level.  The first render waits for ``showEvent``, when the window has
pixels.  The scene draws; this module only routes user actions to it.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import List, Optional, Sequence

os.environ.setdefault("QT_API", "pyqt5")

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import QElapsedTimer, Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QShortcut,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from ..io.contact_depth_comparison_source import block_files, list_blocks, load_block
from ..model.contact_depth_comparison import (
    ComparisonBlock,
    first_contact_frame,
    frame_readout_lines,
)
from .contact_depth_comparison_scene import (
    DEFAULT_DEPTH_MAX_MM,
    DEFAULT_HAND_OPACITY,
    DEFAULT_MAX_LINES,
    DEFAULT_SCAN_OPACITY,
    ContactDepthComparisonScene,
)

__all__ = ["ContactDepthComparisonViewer", "DepthTracePanel", "install_fail_fast_excepthook"]

_KINECT_FPS = 30.0
_SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
_DEFAULT_SPEED = 1.0
_PLAY_TICK_MS = 33
_DRAG_DEBOUNCE_MS = 80
_OLD_COLOR = "#d55e00"
_NEW_COLOR = "#0072b2"
_FLAG_COLOR = "#cc0066"


def install_fail_fast_excepthook() -> None:
    """Make an exception in a Qt slot end the program, saying why.

    PyQt5 would otherwise abort with the message only on a console the user may not have.
    """

    def hook(kind, value, trace) -> None:
        text = "".join(traceback.format_exception(kind, value, trace))
        print(text, file=sys.stderr, flush=True)
        app = QApplication.instance()
        if app is not None and app.platformName() != "offscreen":
            QMessageBox.critical(None, "Contact depth comparison stopped", f"{value}\n\n{text}")
        os._exit(1)

    sys.excepthook = hook


class DepthTracePanel(QWidget):
    """Old and new depth against frame, with a cursor; clicking jumps to a frame.

    Args:
        on_frame_clicked: Called with the clicked frame.
    """

    def __init__(self, on_frame_clicked, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._on_frame_clicked = on_frame_clicked
        self._frame_count = 0
        self._background = None
        self._figure = Figure(figsize=(8, 2.0), dpi=100, layout="constrained")
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._axes = self._figure.add_subplot(111)
        self._cursor = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._canvas)
        self._canvas.mpl_connect("button_press_event", self._on_click)
        self._canvas.mpl_connect("draw_event", self._on_draw)

    def set_block(self, block: ComparisonBlock) -> None:
        """Draw a block's stored depths and flagged frames."""
        frames = np.arange(len(block))
        self._frame_count = len(block)
        axes = self._axes
        axes.clear()
        axes.plot(frames, block.old_trace_mm, color=_OLD_COLOR, linewidth=1.0, label="old: contact_depth")
        axes.plot(frames, block.new_trace_mm, color=_NEW_COLOR, linewidth=1.0, label="new: along normal")
        flagged = block.flagged_frames
        if len(flagged):
            axes.plot(
                flagged,
                np.full(len(flagged), 1.0),
                linestyle="none",
                marker="|",
                markersize=5,
                color=_FLAG_COLOR,
                transform=axes.get_xaxis_transform(),
                label="flagged",
            )
        axes.set_xlim(0, max(len(block) - 1, 1))
        axes.set_ylim(bottom=0.0)
        axes.set_xlabel("frame")
        axes.set_ylabel("depth (mm)")
        axes.spines["top"].set_visible(False)
        axes.spines["right"].set_visible(False)
        axes.legend(loc="upper right", fontsize=8, frameon=False, ncol=3)
        self._cursor = axes.axvline(0, color="#222222", linewidth=1.2, animated=True)
        self._background = None
        self._canvas.draw()

    def set_frame(self, frame_index: int) -> None:
        """Move the cursor, redrawing only the cursor."""
        if self._cursor is None:
            raise RuntimeError("set_block must run before set_frame.")
        self._cursor.set_xdata([frame_index, frame_index])
        self._blit()

    def _on_draw(self, _event) -> None:
        if self._cursor is not None:
            self._background = self._canvas.copy_from_bbox(self._figure.bbox)
            self._axes.draw_artist(self._cursor)

    def _blit(self) -> None:
        if self._background is None:
            self._canvas.draw()
            return
        self._canvas.restore_region(self._background)
        self._axes.draw_artist(self._cursor)
        self._canvas.blit(self._figure.bbox)

    def _on_click(self, event) -> None:
        if event.inaxes is not self._axes or event.xdata is None or self._frame_count == 0:
            return
        self._on_frame_clicked(int(np.clip(round(event.xdata), 0, self._frame_count - 1)))


class ContactDepthComparisonViewer(QMainWindow):
    """Old and new depth side by side, two views on one camera.

    Args:
        sessions: Session folders offered.
        session_dir: Session opened first.
        block: Block opened first.
        frame: Frame opened first; ``None`` for the block's first contact frame.
        depth_max_mm: Top of the colour scale.
        max_lines: Most thin lines drawn per side.
    """

    def __init__(
        self,
        *,
        sessions: Sequence[Path],
        session_dir: Path,
        block: int,
        frame: Optional[int] = None,
        depth_max_mm: float = DEFAULT_DEPTH_MAX_MM,
        max_lines: int = DEFAULT_MAX_LINES,
    ) -> None:
        super().__init__()
        self._sessions: List[Path] = list(sessions)
        if session_dir not in self._sessions:
            raise ValueError(f"{session_dir} is not among the sessions offered.")
        self._session_dir = session_dir
        self._block_number = block
        self._initial_frame = frame
        self._block: Optional[ComparisonBlock] = None
        self.current_frame = 0
        self._initial_render_done = False
        self._restoring_selection = False

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(_PLAY_TICK_MS)
        self._play_timer.timeout.connect(self._play_tick)
        self._play_clock = QElapsedTimer()
        self._play_position = 0.0

        self._drag_timer = QTimer(self)
        self._drag_timer.setInterval(_DRAG_DEBOUNCE_MS)
        self._drag_timer.timeout.connect(self._on_drag_timer)
        self._slider_dragging = False
        self._pending_drag_frame: Optional[int] = None

        self.setWindowTitle("Contact depth: old and new")
        self.resize(1700, 1020)

        host = QWidget()
        host_layout = QVBoxLayout(host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(host, shape=(1, 2), border=False)
        host_layout.addWidget(self.plotter.interactor)
        self.setCentralWidget(host)

        self.scene = ContactDepthComparisonScene(self.plotter, depth_max_mm=depth_max_mm)
        self.scene.set_max_lines(max_lines)

        dock = QDockWidget("Controls", self)
        dock.setObjectName("controls_dock")
        dock.setAllowedAreas(Qt.BottomDockWidgetArea)
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setWidget(self._build_controls(depth_max_mm, max_lines))
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)

        for key, step in ((Qt.Key_Left, -1), (Qt.Key_Right, 1)):
            shortcut = QShortcut(key, self)
            shortcut.setContext(Qt.ApplicationShortcut)
            shortcut.activated.connect(lambda s=step: self._step(s))

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def _build_controls(self, depth_max_mm: float, max_lines: int) -> QWidget:
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(6, 2, 6, 2)

        row = QHBoxLayout()
        row.addWidget(QLabel("Session:"))
        self.session_box = QComboBox()
        self.session_box.addItems([p.name for p in self._sessions])
        self.session_box.setCurrentIndex(self._sessions.index(self._session_dir))
        self.session_box.currentIndexChanged.connect(self._on_session_changed)
        row.addWidget(self.session_box)

        row.addWidget(QLabel("Block:"))
        self.block_box = QComboBox()
        self.block_box.setMinimumWidth(70)
        self.block_box.currentIndexChanged.connect(self._on_block_changed)
        row.addWidget(self.block_box)

        row.addWidget(QLabel("Frame:"))
        self.frame_spin = QSpinBox()
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.valueChanged.connect(self.go_to_frame)
        row.addWidget(self.frame_spin)

        back = QPushButton("< Step")
        back.clicked.connect(lambda: self._step(-1))
        row.addWidget(back)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_play)
        row.addWidget(self.play_button)
        forward = QPushButton("Step >")
        forward.clicked.connect(lambda: self._step(1))
        row.addWidget(forward)

        row.addWidget(QLabel("Speed:"))
        self.speed_box = QComboBox()
        self.speed_box.addItems([f"{s:g}x" for s in _SPEEDS])
        self.speed_box.setCurrentIndex(_SPEEDS.index(_DEFAULT_SPEED))
        self.speed_box.currentIndexChanged.connect(self._restart_play_clock)
        row.addWidget(self.speed_box)

        row.addSpacing(16)
        arm = QPushButton("View along arm")
        arm.clicked.connect(self.scene_view_along_arm)
        row.addWidget(arm)
        normal = QPushButton("View down normal")
        normal.clicked.connect(self.scene_view_from_normal)
        row.addWidget(normal)
        row.addStretch(1)
        outer.addLayout(row)

        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)
        self.frame_slider.sliderPressed.connect(self._on_slider_pressed)
        self.frame_slider.sliderReleased.connect(self._on_slider_released)
        outer.addWidget(self.frame_slider)

        row = QHBoxLayout()
        self.lines_box = QCheckBox("Lines")
        self.lines_box.setChecked(True)
        self.lines_box.toggled.connect(self.scene.set_lines_visible)
        row.addWidget(self.lines_box)
        row.addWidget(QLabel("most drawn:"))
        self.max_lines_spin = QSpinBox()
        self.max_lines_spin.setRange(1, 100000)
        self.max_lines_spin.setSingleStep(100)
        self.max_lines_spin.setValue(max_lines)
        self.max_lines_spin.setKeyboardTracking(False)
        self.max_lines_spin.valueChanged.connect(self.scene.set_max_lines)
        row.addWidget(self.max_lines_spin)

        row.addSpacing(16)
        row.addWidget(QLabel("Colour scale top (mm):"))
        self.depth_max_spin = QDoubleSpinBox()
        self.depth_max_spin.setRange(1.0, 200.0)
        self.depth_max_spin.setSingleStep(5.0)
        self.depth_max_spin.setDecimals(0)
        self.depth_max_spin.setValue(depth_max_mm)
        self.depth_max_spin.setKeyboardTracking(False)
        self.depth_max_spin.valueChanged.connect(self.scene.set_depth_max)
        row.addWidget(self.depth_max_spin)

        row.addSpacing(16)
        for text, setter, start in (
            ("Hand opacity:", self.scene.set_hand_opacity, DEFAULT_HAND_OPACITY),
            ("Scan opacity:", self.scene.set_scan_opacity, DEFAULT_SCAN_OPACITY),
        ):
            row.addWidget(QLabel(text))
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(round(start * 100))
            slider.setFixedWidth(130)
            slider.valueChanged.connect(lambda value, s=setter: s(value / 100.0))
            row.addWidget(slider)
        row.addStretch(1)
        outer.addLayout(row)

        row = QHBoxLayout()
        self.readout = QLabel("")
        self.readout.setTextFormat(Qt.PlainText)
        self.readout.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.readout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.readout.setMinimumWidth(560)
        self.readout.setWordWrap(True)
        row.addWidget(self.readout)
        self.trace = DepthTracePanel(self.go_to_frame)
        self.trace.setFixedHeight(190)
        row.addWidget(self.trace, stretch=1)
        outer.addLayout(row)
        return panel

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def open_block(self, session_dir: Path, block: int, frame: Optional[int]) -> None:
        """Load a block, check it against its stored columns, and draw a frame."""
        self.stop_play()
        self.setCursor(Qt.WaitCursor)
        try:
            loaded = load_block(block_files(session_dir, block))
        finally:
            self.unsetCursor()
        self._session_dir, self._block_number, self._block = session_dir, block, loaded

        self._restoring_selection = True
        self.block_box.clear()
        numbers = list_blocks(session_dir)
        self.block_box.addItems([str(n) for n in numbers])
        self.block_box.setCurrentIndex(numbers.index(block))
        self.frame_slider.setRange(0, len(loaded) - 1)
        self.frame_spin.setRange(0, len(loaded) - 1)
        self._restoring_selection = False

        self.scene.set_block(loaded)
        self.trace.set_block(loaded)
        start = first_contact_frame(loaded) if frame is None else frame
        self._show_frame(start)
        self.scene.view_along_arm()

    def _on_session_changed(self, index: int) -> None:
        if self._restoring_selection or index < 0:
            return
        session = self._sessions[index]
        self.open_block(session, list_blocks(session)[0], None)

    def _on_block_changed(self, index: int) -> None:
        if self._restoring_selection or index < 0:
            return
        self.open_block(self._session_dir, int(self.block_box.itemText(index)), None)

    # ------------------------------------------------------------------
    # Frames
    # ------------------------------------------------------------------

    def _show_frame(self, frame_index: int) -> None:
        """The one path that draws a frame.  The camera is left alone."""
        frame = self._block.frame(frame_index)
        self.current_frame = frame_index
        self.scene.update(frame)
        self.readout.setText("\n".join(frame_readout_lines(frame)))
        self.trace.set_frame(frame_index)
        for widget in (self.frame_slider, self.frame_spin):
            blocked = widget.blockSignals(True)
            widget.setValue(frame_index)
            widget.blockSignals(blocked)

    def go_to_frame(self, frame_index: int) -> None:
        """Show a frame, from any control."""
        if self._restoring_selection or self._block is None:
            return
        self._show_frame(int(frame_index))
        if self._play_timer.isActive():
            self._restart_play_clock()  # Playback carries on from where the user went.

    def _step(self, step: int) -> None:
        self.stop_play()
        self.go_to_frame(int(np.clip(self.current_frame + step, 0, len(self._block) - 1)))

    def _on_slider_pressed(self) -> None:
        self._slider_dragging = True
        self._pending_drag_frame = None
        self._drag_timer.start()

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        self._drag_timer.stop()
        self._pending_drag_frame = None
        self.go_to_frame(self.frame_slider.value())

    def _on_slider_changed(self, value: int) -> None:
        if self._slider_dragging:
            self._pending_drag_frame = value
        else:
            self.go_to_frame(value)

    def _on_drag_timer(self) -> None:
        if self._pending_drag_frame is not None:
            frame, self._pending_drag_frame = self._pending_drag_frame, None
            self.go_to_frame(frame)

    def scene_view_along_arm(self) -> None:
        """Frame the current frame, looking along the arm."""
        self.scene.view_along_arm()

    def scene_view_from_normal(self) -> None:
        """Frame the current frame, looking down the mean normal."""
        self.scene.view_from_normal()

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------

    def toggle_play(self) -> None:
        """Start or stop playback."""
        if self._play_timer.isActive():
            self.stop_play()
        else:
            self._restart_play_clock()
            self._play_timer.start()
            self.play_button.setText("Pause")

    def stop_play(self) -> None:
        """Stop playback."""
        self._play_timer.stop()
        self.play_button.setText("Play")

    def _restart_play_clock(self, *_args) -> None:
        self._play_clock.start()
        self._play_position = float(self.current_frame)

    def _play_tick(self) -> None:
        """Follow the clock, not the tick count: slow frames are skipped, the speed stays true."""
        speed = _SPEEDS[self.speed_box.currentIndex()]
        position = self._play_position + self._play_clock.elapsed() / 1000.0 * _KINECT_FPS * speed
        target = int(position) % len(self._block)
        if target != self.current_frame:
            self._show_frame(target)

    # ------------------------------------------------------------------
    # Lifetime
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Open the first block.  Runs after the window has pixels."""
        self.open_block(self._session_dir, self._block_number, self._initial_frame)

    def _deferred_start(self) -> None:
        self.plotter.interactor.Initialize()
        size = self.plotter.interactor.size()
        if size.width() > 0 and size.height() > 0:
            self.plotter.render_window.SetSize(size.width(), size.height())
        self.start()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming.
        """Open the first block once the window has real pixel dimensions."""
        super().showEvent(event)
        if self._initial_render_done:
            return
        self._initial_render_done = True
        QTimer.singleShot(0, self._deferred_start)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming.
        """Stop the timers and release the VTK render window."""
        self._play_timer.stop()
        self._drag_timer.stop()
        self.plotter.close()
        super().closeEvent(event)
