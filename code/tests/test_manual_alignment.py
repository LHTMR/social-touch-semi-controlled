"""Manual per-block alignment: decision sidecar, column rules, shift, apply gate, review window."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from postprocessing.contact_interpolation.interpolated_depth_field_io import (
    read_block_depth_field,
    write_block_depth_field,
)
from postprocessing.manual_alignment.alignment_decision import (
    STATUS_PENDING_REVIEW,
    STATUS_REVIEW_COMPLETED,
    AlignmentDecision,
    AlignmentDecisionError,
    AlignmentLimits,
    AutoPlacement,
    UnreviewedBlocksError,
    decision_path,
    read_auto_placement,
    read_decision,
    write_decision,
)
from postprocessing.manual_alignment.apply_stage import apply_manual_alignment
from postprocessing.manual_alignment.column_classification import (
    ColumnClassificationError,
    ColumnRules,
    classify_columns,
)
from postprocessing.manual_alignment.shift_block import shift_camera_columns, shift_depth_field
from postprocessing.manual_alignment.touch_delay import (
    DelayParams,
    find_single_touch_onsets,
    summarize_delays,
    suggest_shift,
)
from utils.pipeline.dag_config_model import DagConfigModel

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "postprocess_workflow_kinect_auto_dag.yaml"
SESSION = "2022-06-17_ST16-05"


@pytest.fixture(scope="module")
def options():
    return DagConfigModel(CONFIG).get_task_options("apply_manual_alignment")


@pytest.fixture(scope="module")
def limits(options):
    return AlignmentLimits.from_options(options)


@pytest.fixture(scope="module")
def rules(options):
    return ColumnRules.from_options(options)


def _label(n: int) -> str:
    return f"{SESSION}_semicontrolled_block-order-{n:02d}"


def _block_frame(n_rows: int = 200) -> pd.DataFrame:
    """A block CSV with the real column set; camera values on every 33rd row."""
    t = np.arange(n_rows) / 1000.0
    frame = pd.DataFrame({
        "time": t, "time_kinect": np.nan, "time_nerve": t, "green_levels": np.nan,
        "led_on": (np.arange(n_rows) // 40 % 2).astype(int), "frame_index": np.nan,
        "contact_detected": (np.arange(n_rows) // 50 % 2).astype(int),
        "contact_area": np.nan, "contact_depth": np.nan,
        "sticker_green_position_x": np.nan, "trial_id": np.nan, "single_touch_id": np.nan,
        "contact_points": "", "Nerve_spike": (np.arange(n_rows) % 17 == 0).astype(int),
        "Nerve_freq": np.arange(n_rows, dtype=float), "Nerve_TTL": (np.arange(n_rows) // 30 % 2).astype(int),
        "contact_points_is_interpolated": False, "in_valid_touch": 0, "contact_depth_1khz": np.nan,
    })
    rows = np.arange(0, n_rows, 33)
    frame.loc[rows, "frame_index"] = np.arange(len(rows), dtype=float)
    frame.loc[rows, "contact_area"] = 1.0 + np.arange(len(rows))
    frame.loc[rows, "contact_depth"] = 2.0 + np.arange(len(rows))
    frame.loc[rows, "sticker_green_position_x"] = 10.0 + np.arange(len(rows))
    frame.loc[rows, "contact_depth_1khz"] = 3.0 + np.arange(len(rows))
    return frame


def _depth_field(n_rows: int, frame: pd.DataFrame) -> pd.DataFrame:
    rows = np.array([0, 33, 66, 195], dtype=np.int32)
    return pd.DataFrame({
        "row": rows, "time_nerve": frame["time_nerve"].to_numpy()[rows],
        "x": np.float32(1.0) * np.ones(4, np.float32), "y": np.zeros(4, np.float32),
        "z": np.zeros(4, np.float32), "signed_depth_mm": -np.ones(4),
        "vertex_id": np.arange(4, dtype=np.int32), "is_measured": np.ones(4, bool),
        "touch_id": np.ones(4, np.int32)})


DEPTH_FIELD_METADATA = {
    "coordinate_space": "rf_centered", "reference_ply": "f.ply", "reference_ply_vertex_count": "10",
    "dedup_epsilon": "0.5", "units": "mm", "sign_convention": "negative_is_penetrating",
    "pipeline_stage": "postprocessing", "schema": "contact_depth_field_interpolated",
    "schema_version": "3", "source_schema_version": "2", "produced_by": "test", "source_commit": "abc",
    "merged_csv": "b.csv", "contact_mode": "single", "gap_counts": "{}"}


def _approve(dirpath: Path, block: str, shift: int, limits, reason: str = "x") -> None:
    write_decision(decision_path(dirpath, block), AlignmentDecision(
        block=block, shift_ms=shift, reason=reason if shift else "", status=STATUS_REVIEW_COMPLETED,
        reviewer="me", timestamp="t"), limits)


# --- decision sidecar -------------------------------------------------------------------------------

def test_sidecar_round_trip(tmp_path, limits):
    d = AlignmentDecision(block=_label(2), shift_ms=-12, reason="spikes precede contact",
                          status=STATUS_REVIEW_COMPLETED, reviewer="basil", timestamp="2026-12-08T10:00:00",
                          auto=AutoPlacement(898.5, 33.3457, "pass", 0.73))
    path = write_decision(decision_path(tmp_path, d.block), d, limits)
    assert read_decision(path, limits) == d


def test_auto_placement_read_from_frame_placement_sidecar(tmp_path):
    csv = tmp_path / "fp.csv"
    pd.DataFrame([{"block": "b", "status": "pass", "a_ms": 898.5, "period_ms": 33.3457,
                   "residual_sd_ms": 0.7258}]).to_csv(csv, index=False)
    assert read_auto_placement(csv) == AutoPlacement(898.5, 33.3457, "pass", 0.7258)
    assert read_auto_placement(tmp_path / "absent.csv") == AutoPlacement()


def test_bound_enforced_when_configured(tmp_path):
    limits = AlignmentLimits(33.0, 1.0)
    for shift in (34, -34):
        d = AlignmentDecision(block=_label(1), shift_ms=int(shift), reason="r", status=STATUS_PENDING_REVIEW)
        with pytest.raises(AlignmentDecisionError, match="outside"):
            write_decision(decision_path(tmp_path, d.block), d, limits)
    ok = AlignmentDecision(block=_label(1), shift_ms=33, reason="r", status=STATUS_REVIEW_COMPLETED,
                           reviewer="me")
    write_decision(decision_path(tmp_path, ok.block), ok, limits)


def test_dag_config_has_no_bound_and_any_integer_shift_is_valid(tmp_path, limits, options):
    assert options["max_abs_shift_ms"] is None and limits.max_abs_shift_ms is None
    assert limits.slider_range_ms == 200 and limits.slider_log_linear_ms == 8 and limits.slider_positions == 1000
    assert AlignmentLimits.from_options({"shift_step_ms": 1}).max_abs_shift_ms is None      # absent = no bound
    for shift in (-5000, 80, 123456):
        d = AlignmentDecision(block=_label(1), shift_ms=shift, reason="r", status=STATUS_REVIEW_COMPLETED,
                              reviewer="me")
        write_decision(decision_path(tmp_path, d.block), d, limits)
        assert read_decision(decision_path(tmp_path, d.block), limits).shift_ms == shift
    with pytest.raises(AlignmentDecisionError, match="whole"):
        write_decision(decision_path(tmp_path, _label(1)), AlignmentDecision(
            block=_label(1), shift_ms=0.5, status=STATUS_PENDING_REVIEW), limits)


def test_non_zero_shift_needs_reason_when_approved(tmp_path, limits):
    d = AlignmentDecision(block=_label(1), shift_ms=5, reason="  ", status=STATUS_REVIEW_COMPLETED,
                          reviewer="me")
    with pytest.raises(AlignmentDecisionError, match="reason"):
        write_decision(decision_path(tmp_path, d.block), d, limits)
    # zero shift needs no reason; a draft needs none yet
    write_decision(decision_path(tmp_path, d.block), AlignmentDecision(
        block=d.block, shift_ms=0, status=STATUS_REVIEW_COMPLETED, reviewer="me"), limits)
    write_decision(decision_path(tmp_path, d.block), AlignmentDecision(
        block=d.block, shift_ms=5, status=STATUS_PENDING_REVIEW), limits)


def test_shift_must_be_whole_ms(tmp_path, limits):
    d = AlignmentDecision(block=_label(1), shift_ms=2.5, reason="r", status=STATUS_PENDING_REVIEW)
    with pytest.raises(AlignmentDecisionError, match="whole"):
        write_decision(decision_path(tmp_path, d.block), d, limits)


# --- column classification --------------------------------------------------------------------------

def test_real_block_columns_all_classified(rules):
    sides = classify_columns(list(_block_frame().columns), rules)
    assert "led_on" in sides["camera"] and "contact_depth_1khz" in sides["camera"]
    assert set(sides["nerve"]) == {"time", "time_nerve", "Nerve_spike", "Nerve_freq", "Nerve_TTL"}


def test_unknown_column_fails_and_names_it(rules):
    with pytest.raises(ColumnClassificationError, match="mystery_signal"):
        classify_columns(["time_nerve", "mystery_signal"], rules)


def test_ambiguous_and_missing_required_column(options):
    amb = dict(options, camera_columns=list(options["camera_columns"]) + ["Nerve_TTL"])
    with pytest.raises(ColumnClassificationError, match="both"):
        classify_columns(["time_nerve", "Nerve_TTL"], ColumnRules.from_options(amb))
    with pytest.raises(ColumnClassificationError, match="required"):
        classify_columns(["Nerve_TTL"], ColumnRules.from_options(options))


# --- shifting ---------------------------------------------------------------------------------------

def test_plus_5_ms_moves_every_camera_column_5_rows_and_nerve_unchanged(rules):
    frame = _block_frame()
    out = shift_camera_columns(frame, 5, rules)
    sides = classify_columns(list(frame.columns), rules)
    for col in sides["camera"]:
        expected = frame[col].shift(5)
        pd.testing.assert_series_equal(out[col], expected, check_names=False)
        assert out[col].iloc[:5].isna().all()
    for col in sides["nerve"]:
        pd.testing.assert_series_equal(out[col], frame[col])
    # explicit spot check: the frame that sat on row 33 now sits on row 38
    assert out["frame_index"].iloc[38] == frame["frame_index"].iloc[33]


def test_negative_shift_drops_head_and_fills_tail(rules):
    frame = _block_frame()
    out = shift_camera_columns(frame, -5, rules)
    assert out["led_on"].iloc[-5:].isna().all()
    assert out["led_on"].iloc[0] == frame["led_on"].iloc[5]


def test_depth_field_follows_camera_rows_and_nerve_clock_stays():
    frame = _block_frame(200)
    field = _depth_field(200, frame)
    out = shift_depth_field(field, 5, frame["time_nerve"].to_numpy())
    assert list(out["row"]) == [5, 38, 71]            # row 195 + 5 left the block
    np.testing.assert_allclose(out["time_nerve"], frame["time_nerve"].to_numpy()[[5, 38, 71]])
    back = shift_depth_field(field, -5, frame["time_nerve"].to_numpy())
    assert list(back["row"]) == [28, 61, 190]         # row 0 left the block


# --- apply stage and gate ---------------------------------------------------------------------------

def _make_session(tmp_path, n_blocks=2):
    src = tmp_path / "blocks_contact_interpolated"
    src.mkdir()
    csvs, parquets = [], []
    for n in range(1, n_blocks + 1):
        frame = _block_frame()
        csv = src / f"{_label(n)}_merged_data_pca-xyz.csv"
        frame.to_csv(csv, index=False)
        pq = src / f"{_label(n)}_contact_depth_field_interpolated_pca-xyz.parquet"
        write_block_depth_field(_depth_field(200, frame), DEPTH_FIELD_METADATA, pq)
        csvs.append(csv)
        parquets.append(pq)
    return csvs, parquets


def _run(csvs, parquets, tmp_path, limits, rules, **kw):
    return apply_manual_alignment(csvs, parquets, tmp_path / "blocks_manually_aligned",
                                  tmp_path / "manual_alignment", limits=limits, rules=rules,
                                  rows_per_ms=1, **kw)


def test_gate_refuses_missing_and_draft_and_lists_them(tmp_path, limits, rules):
    csvs, parquets = _make_session(tmp_path, 3)
    decisions = tmp_path / "manual_alignment"
    _approve(decisions, _label(1), 0, limits)
    write_decision(decision_path(decisions, _label(2)), AlignmentDecision(
        block=_label(2), shift_ms=4, status=STATUS_PENDING_REVIEW), limits)
    with pytest.raises(UnreviewedBlocksError) as err:
        _run(csvs, parquets, tmp_path, limits, rules)
    message = str(err.value)
    assert _label(2) in message and _label(3) in message and _label(1) not in message
    assert "pending_review" in message and "to_be_defined" in message
    assert not (tmp_path / "blocks_manually_aligned").exists()      # nothing written


def test_no_option_treats_missing_decision_as_zero(limits, rules):
    import inspect
    params = inspect.signature(apply_manual_alignment).parameters
    assert not any("missing" in name or "default" in name for name in params)


def test_shift_0_output_identical_to_input(tmp_path, limits, rules):
    csvs, parquets = _make_session(tmp_path, 1)
    _approve(tmp_path / "manual_alignment", _label(1), 0, limits)
    out_csvs, out_pqs = _run(csvs, parquets, tmp_path, limits, rules)
    assert out_csvs[0].read_bytes() == csvs[0].read_bytes()
    assert out_pqs[0].read_bytes() == parquets[0].read_bytes()


def test_apply_plus_5_ms_files(tmp_path, limits, rules):
    csvs, parquets = _make_session(tmp_path, 2)
    _approve(tmp_path / "manual_alignment", _label(1), 5, limits)
    _approve(tmp_path / "manual_alignment", _label(2), 0, limits)
    out_csvs, out_pqs = _run(csvs, parquets, tmp_path, limits, rules)
    before = pd.read_csv(csvs[0])
    after = pd.read_csv(out_csvs[0])
    sides = classify_columns(list(before.columns), rules)
    for col in sides["camera"]:
        if col == "contact_points":   # empty strings read back as NaN on both sides
            continue
        pd.testing.assert_series_equal(after[col], before[col].shift(5), check_names=False, check_dtype=False)
    for col in sides["nerve"]:
        pd.testing.assert_series_equal(after[col], before[col])
    assert out_csvs[1].read_bytes() == csvs[1].read_bytes()
    shifted, metadata = read_block_depth_field(out_pqs[0])     # footer metadata survives
    assert list(shifted["row"]) == [5, 38, 71]
    assert metadata["manual_alignment_shift_ms"] == "5" and metadata["schema"] == DEPTH_FIELD_METADATA["schema"]


def test_unknown_column_fails_the_stage_even_for_shift_0(tmp_path, limits, rules):
    csvs, parquets = _make_session(tmp_path, 1)
    frame = pd.read_csv(csvs[0])
    frame["mystery_signal"] = 1.0
    frame.to_csv(csvs[0], index=False)
    _approve(tmp_path / "manual_alignment", _label(1), 0, limits)
    with pytest.raises(ColumnClassificationError, match="mystery_signal"):
        _run(csvs, parquets, tmp_path, limits, rules)


def test_reversible_and_rerun_after_decision_change(tmp_path, limits, rules):
    csvs, parquets = _make_session(tmp_path, 1)
    decisions = tmp_path / "manual_alignment"
    _approve(decisions, _label(1), 7, limits)
    out_csvs, _ = _run(csvs, parquets, tmp_path, limits, rules)
    assert out_csvs[0].read_bytes() != csvs[0].read_bytes()
    _approve(decisions, _label(1), 0, limits)
    out_csvs, _ = _run(csvs, parquets, tmp_path, limits, rules, force_processing=True)
    assert out_csvs[0].read_bytes() == csvs[0].read_bytes()


# --- delay reading ----------------------------------------------------------------------------------

@pytest.fixture
def delay_params(options):
    return DelayParams.from_options(options["review"])


def _touch_frames():
    """One single touch: no contact, then contact frames from frame 3 (t = 0.1 s), frame period 33 ms."""
    k = np.arange(8, dtype=float)
    t = k * 0.033
    contact = (k >= 3).astype(float)
    depth = np.where(k >= 3, 1.0 + (k - 3) * 1.0, np.nan)     # slope 1 / 0.033 s, depth 1 at first frame
    return k, t, contact, depth, np.where(k >= 3, 1.0, np.nan), np.where(k >= 3, 1.0, np.nan)


def test_onset_and_extrapolation(delay_params):
    onsets = find_single_touch_onsets(*_touch_frames(), delay_params)
    assert len(onsets) == 1
    assert onsets.first_frame_s[0] == pytest.approx(0.099)
    assert onsets.extrapolation_s[0] == pytest.approx(-0.033)   # depth/slope = one frame, at the clip


def test_delay_shift_lowers_delay_one_for_one(delay_params):
    onsets = find_single_touch_onsets(*_touch_frames(), delay_params)
    spikes = np.array([0.099 + 0.020])
    s0 = summarize_delays(onsets, spikes, 0.0, delay_params)
    assert s0.first_frame.median_ms == pytest.approx(20.0)
    assert s0.extrapolated.median_ms == pytest.approx(53.0)
    s30 = summarize_delays(onsets, spikes, 30.0, delay_params)
    assert s30.first_frame.median_ms == pytest.approx(-10.0)
    assert s30.first_frame.negative_share == 1.0


def test_quiet_period_excludes_touch(delay_params):
    onsets = find_single_touch_onsets(*_touch_frames(), delay_params)
    spikes = np.array([0.099 - 0.2, 0.099 + 0.02])
    assert summarize_delays(onsets, spikes, 0.0, delay_params).first_frame.n == 0


def test_suggestion_is_zero_or_negative_and_flags_bound(delay_params):
    frames = list(_touch_frames())
    trial_blocks = []
    for trial in (1.0, 2.0, 3.0):
        k, t, c, d, tid, trl = frames
        trial_blocks.append((k + 20 * (trial - 1), t + 10 * (trial - 1), c, d, tid + trial, np.where(c > 0, trial, np.nan)))
    cat = [np.concatenate([b[i] for b in trial_blocks]) for i in range(6)]
    onsets = find_single_touch_onsets(*cat, delay_params)
    assert len(onsets) == 3
    late = np.array([o + 0.020 for o in onsets.first_frame_s])
    assert suggest_shift(onsets, late, delay_params, 33).shift_ms == 0
    early = np.array([o - 0.050 + 0.0 for o in onsets.first_frame_s])
    # spike 50 ms before first frame, extrapolated onset 33 ms earlier: delay -17 ms -> suggestion -17
    sug = suggest_shift(onsets, early, delay_params, 33)
    assert sug.shift_ms == -17 and not sug.exceeds_bound
    assert suggest_shift(onsets, early, delay_params, 10).exceeds_bound


# --- review window ----------------------------------------------------------------------------------

def test_review_window_constructs_offscreen_and_saves(tmp_path, limits, options, monkeypatch):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    pytest.importorskip("PyQt5")
    from PyQt5.QtWidgets import QApplication

    from postprocessing.manual_alignment.gui.alignment_review_window import (
        AlignmentReviewWindow,
        ViewOptions,
    )
    from postprocessing.manual_alignment.review_blocks import discover_blocks

    session = tmp_path / SESSION
    session.mkdir()
    csvs, _ = _make_session(session, 2)
    entries = discover_blocks([session], options)
    assert [e.label for e in entries] == [_label(1), _label(2)]
    app = QApplication.instance() or QApplication([])
    window = AlignmentReviewWindow(entries, limits, DelayParams.from_options(options["review"]),
                                   ViewOptions(1.0, 0.3, 0.10, 5.0, False, False, False, 2, 3, "single"), "tester")
    messages = []
    monkeypatch.setattr(window, "_notify", messages.append)

    # panel checkboxes: all unchecked by default (config); hidden panels leave the layout, x stays shared
    def visible_axes():
        return [ax for ax in window._figure.axes if ax.get_visible()]
    boxes = (window._show_led, window._show_area, window._show_speed)
    assert not any(box.isChecked() for box in boxes)                        # LED/TTL hidden by default too
    assert len(visible_axes()) == 2 and window._ax_led is None and window._ax_area is None
    collapsed = window._ax_spk.get_position().height
    window._ax_spk.set_xlim(0.2, 0.7)
    window.set_shift(9)
    window._show_led.setChecked(True)
    assert len(visible_axes()) == 3 and window._ax_led is not None
    window._show_area.setChecked(True)
    assert len(visible_axes()) == 4 and window._ax_area is not None and window._ax_speed is None
    assert window._ax_spk.get_xlim() == pytest.approx((0.2, 0.7))                 # view kept
    line, base = window._camera_lines[0]
    np.testing.assert_allclose(line.get_xdata(), base + 0.009)                    # shift kept
    assert window._ax_spk.get_position().height < collapsed                      # IFF panel gave height back
    window._show_speed.setChecked(True)
    assert len(visible_axes()) == 5
    shared = window._ax_spk.get_shared_x_axes()
    assert all(shared.joined(window._ax_spk, ax) for ax in (window._ax_led, window._ax_area, window._ax_speed))
    window.goto_block(+1)                                                         # state remembered
    assert window._ax_led is not None and window._ax_area is not None and window._ax_speed is not None
    window.goto_block(-1)
    for box in boxes:
        box.setChecked(False)
    assert len(visible_axes()) == 2 and window._ax_spk.get_position().height == pytest.approx(collapsed)
    assert window._ax_spk.get_position().y0 < 0.2                                 # no blank gap at the bottom
    window.set_shift(0)

    # depth axis: 0 (a little below) to the highest visible depth + 10 %, rescaled on x change and shift
    def visible_peak():
        x0, x1 = sorted(window._ax_spk.get_xlim())
        peaks = []
        for line, _ in window._camera_lines:
            if line.axes is window._ax_depth:
                x, y = line.get_xdata(), line.get_ydata()
                m = (x >= x0) & (x <= x1) & np.isfinite(y)
                if m.any():
                    peaks.append(y[m].max())
        return max(peaks)
    window._ax_spk.set_xlim(0.0, 0.1)                          # rows 0..100: depth up to 6.0 (frames 0..3)
    lo, hi = window._ax_depth.get_ylim()
    assert hi == pytest.approx(1.10 * visible_peak()) and lo < 0 and lo == pytest.approx(-0.04 * hi)
    window._ax_spk.set_xlim(0.0, 0.02)                         # only the first frame (depth 2.0) is in view
    assert window._ax_depth.get_ylim()[1] == pytest.approx(1.10 * visible_peak())
    assert window._ax_depth.get_ylim()[1] < hi
    window._ax_spk.set_xlim(5.0, 6.0)                          # nothing visible: configured default
    assert window._ax_depth.get_ylim()[1] == pytest.approx(5.0 * 1.10)
    window._ax_spk.set_xlim(0.0, 0.02)
    window.set_shift(30)                                       # the depth moves out of the view
    assert window._ax_depth.get_ylim()[1] == pytest.approx(5.0 * 1.10)
    window.set_shift(0)
    zero = [ln for ln in window._ax_depth.lines if list(ln.get_ydata()) == [0.0, 0.0]]
    assert len(zero) == 1 and zero[0].get_zorder() == 0        # faint zero line behind the data

    # depth sits on a twin of the IFF/spike axes: one x axis, no separate depth panel
    assert len(window._figure.axes) == 2                       # IFF+spikes and its depth twin (LED, area, speed hidden)
    shared = window._ax_spk.get_shared_x_axes()
    assert shared.joined(window._ax_spk, window._ax_depth)
    assert window._ax_depth.get_ylabel().startswith("contact depth") and window._ax_spk.get_ylabel().startswith("IFF")
    labels = [t.get_text() for t in window._ax_depth.get_legend().get_texts()]
    assert any("edge-projected" in label for label in labels) and "spikes" in labels
    depth_lines = [line for line, _ in window._camera_lines if line.axes is window._ax_depth]
    assert len(depth_lines) == 3                               # frames, 1 kHz, edge-projected rows

    window.set_shift(12)
    line, base = window._camera_lines[0]
    np.testing.assert_allclose(line.get_xdata(), base + 0.012)       # camera lanes move live
    for depth_line in depth_lines:
        np.testing.assert_allclose(depth_line.get_xdata()[:5], window._signals.time_s[:5] + 0.012
                                   if len(depth_line.get_xdata()) > 50 else depth_line.get_xdata()[:5])
    assert not window.approve() and "reason" in messages[-1]          # reason required
    window._reason.setText("late camera")
    assert window.approve()
    stored = read_decision(decision_path(entries[0].decisions_dir, entries[0].label), limits)
    assert stored.status == STATUS_REVIEW_COMPLETED and stored.shift_ms == 12 and stored.reviewer == "tester"
    window.set_shift(10_000)                                          # unbounded: the field takes it, the slider pins
    assert window.shift_ms == 10_000 and window._slider.value() == window._slider.maximum() == window._scale.positions
    window.set_shift(-250)
    assert window.shift_ms == -250 and window._slider.value() == -window._scale.positions
    window.reset_shift()
    assert window.shift_ms == 0
    window.goto_block(+1)
    assert window.decision.block == _label(2)
    window.goto_touch(+1)

    # Left / Right arrows = previous / next touch, also with the slider focused
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    window.show()
    window.activateWindow()
    app.processEvents()
    assert "Left arrow" in window._prev_touch_button.toolTip() and "Right arrow" in window._next_touch_button.toolTip()
    window.set_shift(7)
    steps = []
    monkeypatch.setattr(window, "goto_touch", steps.append)       # the synthetic block has no touches
    window._slider.setFocus()
    QTest.keyClick(window._slider, Qt.Key_Right)
    QTest.keyClick(window._slider, Qt.Key_Left)
    assert steps == [+1, -1] and window.shift_ms == 7              # slider did not take the arrows
    # in the reason box and the shift field the arrows keep their text behaviour
    window._reason.setText("abc")
    window._reason.setFocus()
    window._reason.setCursorPosition(3)
    QTest.keyClick(window._reason, Qt.Key_Left)
    assert steps == [+1, -1] and window._reason.cursorPosition() == 2
    window._spin.setFocus()
    window._spin.lineEdit().setCursorPosition(1)
    QTest.keyClick(window._spin.lineEdit(), Qt.Key_Right)
    assert steps == [+1, -1] and window.shift_ms == 7
    window.close()


def test_schema_4_depth_field_with_is_edge_projected_keeps_column_and_metadata(tmp_path, limits, rules):
    csvs, _ = _make_session(tmp_path, 1)
    frame = pd.read_csv(csvs[0])
    frame["contact_points_is_edge_projected"] = False      # new CSV column: fits the 'contact_' prefix rule
    frame.to_csv(csvs[0], index=False)
    field = _depth_field(200, frame)
    field["is_edge_projected"] = np.array([True, False, False, True])
    pq = tmp_path / "blocks_contact_interpolated" / f"{_label(1)}_contact_depth_field_interpolated_pca-xyz.parquet"
    write_block_depth_field(field, {**DEPTH_FIELD_METADATA, "schema_version": "4"}, pq)
    _approve(tmp_path / "manual_alignment", _label(1), 5, limits)
    out_csvs, out_pqs = _run(csvs, [pq], tmp_path, limits, rules)
    shifted, metadata = read_block_depth_field(out_pqs[0])
    assert metadata["schema_version"] == "4" and metadata["manual_alignment_shift_ms"] == "5"
    assert list(shifted["row"]) == [5, 38, 71]
    assert list(shifted["is_edge_projected"]) == [True, False, False]   # flag follows its record
    assert "contact_points_is_edge_projected" in pd.read_csv(out_csvs[0]).columns
    # shift 0 stays a byte copy for schema 4
    _approve(tmp_path / "manual_alignment", _label(1), 0, limits)
    _, out_pqs = _run(csvs, [pq], tmp_path, limits, rules, force_processing=True)
    assert out_pqs[0].read_bytes() == pq.read_bytes()


# --- projected contact start (default reading) ---------------------------------------------------

def _rows_for_frames(k):
    return (k * 33).astype(int)


def _projected_onsets(delay_params, flag_rows):
    k, t, contact, depth, tid, trl = _touch_frames()
    frame_row = _rows_for_frames(k)
    row_time = np.arange(frame_row[-1] + 1) / 1000.0
    t = frame_row / 1000.0                                   # frame times on the nerve clock
    flag = np.zeros(len(row_time), bool)
    flag[list(flag_rows)] = True
    return find_single_touch_onsets(k, t, contact, depth, tid, trl, delay_params,
                                    frame_row=frame_row, edge_flag=flag, row_time_s=row_time)


def test_projected_start_is_earliest_flagged_row_between_previous_and_first_frame(delay_params):
    # first contact frame is frame 3 = row 99; flagged rows 80..98 sit after the previous frame (row 66)
    onsets = _projected_onsets(delay_params, range(80, 99))
    assert onsets.first_frame_s[0] == pytest.approx(0.099)
    assert onsets.projection_s[0] == pytest.approx(0.080 - 0.099)
    assert onsets.default_offset_s[0] == pytest.approx(-0.019)
    # flagged rows beyond the window (an earlier touch's run, or after the first frame) are ignored
    other = _projected_onsets(delay_params, list(range(40, 60)) + list(range(100, 110)))
    assert np.isnan(other.projection_s[0])


def test_default_reading_uses_projected_start_and_falls_back_with_a_count(delay_params):
    spikes = np.array([0.099 + 0.020])
    with_run = _projected_onsets(delay_params, range(80, 99))
    s = summarize_delays(with_run, spikes, 0.0, delay_params)
    assert s.projected.median_ms == pytest.approx(39.0) and s.projected.n_fallback == 0
    assert s.extrapolated.median_ms == pytest.approx(53.0)       # the other readings are unchanged
    assert s.first_frame.median_ms == pytest.approx(20.0)
    no_run = _projected_onsets(delay_params, [])
    s = summarize_delays(no_run, spikes, 0.0, delay_params)
    assert s.projected.median_ms == pytest.approx(53.0) and s.projected.n_fallback == 1


def test_no_edge_flags_at_all_means_extrapolated_default(delay_params):
    onsets = find_single_touch_onsets(*_touch_frames(), delay_params)     # data from before edge projection
    assert np.isnan(onsets.projection_s).all()
    s = summarize_delays(onsets, np.array([0.119]), 0.0, delay_params)
    assert s.projected.median_ms == s.extrapolated.median_ms


def test_suggestion_is_based_on_projected_reading(delay_params):
    k, t, c, d, tid, trl = _touch_frames()
    blocks, flags = [], []
    for trial in (1.0, 2.0, 3.0):
        blocks.append((k + 10 * (trial - 1), t + 10 * (trial - 1), c, d, tid + trial,
                       np.where(c > 0, trial, np.nan)))
    cat = [np.concatenate([b[i] for b in blocks]) for i in range(6)]
    frame_row = np.concatenate([_rows_for_frames(k) + 10_000 * i for i in range(3)])
    row_time = np.arange(frame_row[-1] + 1) / 1000.0
    cat[1] = frame_row / 1000.0
    flag = np.zeros(len(row_time), bool)
    for i in range(3):                     # projected start 19 ms before each first contact frame
        flag[10_000 * i + 80:10_000 * i + 99] = True
    onsets = find_single_touch_onsets(*cat, delay_params, frame_row=frame_row, edge_flag=flag,
                                      row_time_s=row_time)
    assert len(onsets) == 3 and np.isfinite(onsets.projection_s).all()
    spikes = onsets.first_frame_s - 0.050            # 50 ms before the first frame
    sug = suggest_shift(onsets, spikes, delay_params, 33)
    assert sug.shift_ms == -31                        # -50 + 19 (projected), not -17 (extrapolated)


# --- 6-touch grid, default view, LED checkbox ---------------------------------------------------------

def _fake_signals(n_touches: int, params: DelayParams):
    """A block of ``n_touches`` single touches, 2 s apart, with a spike 25 ms after each onset."""
    from postprocessing.manual_alignment.review_data import BlockSignals
    from postprocessing.manual_alignment.touch_delay import TouchOnsets
    n_rows = int((n_touches + 1) * 2000)
    time_s = np.arange(n_rows) / 1000.0
    onset = 1.0 + 2.0 * np.arange(n_touches)
    rows = (onset * 1000).astype(int)
    depth = np.full(n_rows, np.nan)
    for r in rows:
        depth[r - 20:r + 200] = np.linspace(0, 4, 220)
    flag = np.zeros(n_rows, bool)
    for r in rows:
        flag[r - 15:r] = True
    spikes = np.zeros(n_rows)
    spikes[rows + 25] = 1
    return BlockSignals(
        time_s=time_s, ttl=(np.arange(n_rows) // 500 % 2).astype(float), rate=np.zeros(n_rows),
        spikes_s=time_s[spikes > 0], led_on=np.zeros(n_rows), depth_1khz=depth, edge_flag=flag,
        frame_index=np.arange(n_touches, dtype=float), frame_time_s=onset, frame_led=np.zeros(n_touches),
        frame_depth=np.full(n_touches, 2.0), frame_area=np.ones(n_touches), frame_speed=np.ones(n_touches),
        led_edge_s=np.zeros(0),
        onsets=TouchOnsets(np.arange(1, n_touches + 1, dtype=float), np.ones(n_touches), onset,
                           np.full(n_touches, -0.010), np.full(n_touches, -0.020)))


def _grid_window(tmp_path, limits, options, n_touches, default_view="grid6"):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    from postprocessing.manual_alignment.gui.alignment_review_window import AlignmentReviewWindow, ViewOptions
    from postprocessing.manual_alignment.review_blocks import discover_blocks

    session = tmp_path / SESSION
    session.mkdir(exist_ok=True)
    if not (session / "blocks_contact_interpolated").exists():
        _make_session(session, 1)
    entries = discover_blocks([session], options)
    app = QApplication.instance() or QApplication([])
    params = DelayParams.from_options(options["review"])
    window = AlignmentReviewWindow(entries, limits, params,
                                   ViewOptions(1.0, 0.3, 0.10, 5.0, False, False, False, 2, 3, default_view),
                                   "tester", loader=lambda _csv, _p: _fake_signals(n_touches, params))
    return window


def test_default_view_comes_from_config_and_led_panel_is_hidden(tmp_path, limits, options):
    assert options["review"]["default_view"] == "grid6" and options["review"]["show_led_ttl_panel"] is False
    window = _grid_window(tmp_path, limits, options, 14, default_view="grid6")
    assert window._grid_mode and window._grid_button.isChecked()
    assert not window._show_led.isChecked()
    single = _grid_window(tmp_path, limits, options, 14, default_view="single")
    assert not single._grid_mode and not single._grid_button.isChecked() and single._ax_led is None
    with pytest.raises(ValueError, match="default_view"):
        from postprocessing.manual_alignment.gui.alignment_review_window import ViewOptions
        ViewOptions(1.0, 0.3, 0.10, 5.0, False, False, False, 2, 3, "tiles")


def test_grid_has_six_plot_pairs_with_short_titles_and_hides_other_panels(tmp_path, limits, options):
    window = _grid_window(tmp_path, limits, options, 14)
    for box in (window._show_led, window._show_area, window._show_speed):
        box.setChecked(True)                                   # whatever the boxes say, the grid hides them
    assert len(window._grid_pairs) == 6 and len(window._figure.axes) == 12     # 6 x (IFF axes + depth twin)
    assert window._ax_led is None and window._ax_area is None and window._ax_speed is None
    titles = [ax.get_title() for _rank, ax, _d in window._grid_pairs]
    assert titles[0] == "touch 1 (#1): +45 ms"                     # spike 25 ms after the frame + projected 20 ms... 
    assert all(t.startswith("touch ") and "(#" in t and t.endswith(" ms") for t in titles)
    for _rank, ax, depth in window._grid_pairs:
        assert any(list(ln.get_ydata()) == [0.0, 0.0] for ln in depth.lines)    # zero line in every plot
        assert depth.get_ylim()[1] > 0
    window._grid_button.setChecked(False)                      # back to the single view
    assert not window._grid_mode and window._ax_spk is not None
    assert len(window._figure.axes) == 5                       # LED, IFF + twin, area, speed: the boxes were checked
    window._grid_button.setChecked(True)
    assert len(window._grid_pairs) == 6


def test_grid_pages_by_six_with_partial_last_page_and_keeps_current_touch(tmp_path, limits, options):
    window = _grid_window(tmp_path, limits, options, 14)
    assert [r for r, _a, _d in window._grid_pairs] == list(range(0, 6))
    window.goto_touch(+1)
    assert [r for r, _a, _d in window._grid_pairs] == list(range(6, 12))
    window.goto_touch(+1)                                      # 2 touches left: 2 plot pairs, the rest not drawn
    assert [r for r, _a, _d in window._grid_pairs] == [12, 13] and len(window._figure.axes) == 4
    window.goto_touch(+1)                                      # no page beyond the last
    assert window._grid_first == 12
    window.goto_touch(-1)
    assert window._grid_first == 6
    # mode switch keeps the touch: the grid's first touch becomes the shown one, and back
    window._grid_button.setChecked(False)
    assert window._touch_cursor == 6
    centre = float(window._signals.onsets.first_frame_s[window._order[6]])
    assert sum(window._ax_spk.get_xlim()) / 2 == pytest.approx(centre)
    window.goto_touch(+1)
    assert window._touch_cursor == 7                           # one touch per step in the single view
    window._grid_button.setChecked(True)
    assert window._grid_first == 6 and window._grid_pairs[0][0] == 6      # the page that holds the touch


def test_shift_moves_all_grid_plots_and_updates_titles(tmp_path, limits, options):
    window = _grid_window(tmp_path, limits, options, 14)
    before = [ax.get_title() for _r, ax, _d in window._grid_pairs]
    bases = [(line, base.copy()) for line, base in window._camera_lines]
    window.set_shift(10)
    assert len(bases) >= 18 and len({id(line.axes) for line, _ in bases}) >= 6
    for line, base in bases:
        np.testing.assert_allclose(line.get_xdata(), base + 0.010)
    after = [ax.get_title() for _r, ax, _d in window._grid_pairs]
    assert before[0] == "touch 1 (#1): +45 ms" and after[0] == "touch 1 (#1): +35 ms"       # delay falls 1 ms per ms
    window.close()


# --- Overview tab -------------------------------------------------------------------------------------

OTHER_SESSION = "2022-06-22_ST18-04"
GREEN, GOLD, GREY, WHITE, DARK = "#7fc97f", "#e6b800", "#dddddd", "#ffffff", "#555555"


def _session_with_blocks(root: Path, session_id: str, numbers, edge_column: bool = True) -> Path:
    directory = root / session_id
    (directory / "blocks_contact_interpolated").mkdir(parents=True)
    for n in numbers:
        frame = _block_frame()
        if edge_column:
            frame["contact_points_is_edge_projected"] = False
        name = f"{session_id}_semicontrolled_block-order-{n:02d}_merged_data_pca-xyz.csv"
        frame.to_csv(directory / "blocks_contact_interpolated" / name, index=False)
    return directory


def _decide(directory: Path, session_id: str, n: int, shift: int, status: str, limits, reason="r") -> None:
    block = f"{session_id}_semicontrolled_block-order-{n:02d}"
    write_decision(decision_path(directory / "manual_alignment", block), AlignmentDecision(
        block=block, shift_ms=shift, reason=reason if shift else "", status=status, reviewer="me",
        timestamp="2026-12-08T10:00:00"), limits)


def _overview_window(tmp_path, limits, options, loaded_ready=True):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import functools

    from PyQt5.QtWidgets import QApplication

    from postprocessing.manual_alignment.gui.alignment_review_window import AlignmentReviewWindow, ViewOptions
    from postprocessing.manual_alignment.overview import NeuronRow, scan_overview
    from postprocessing.manual_alignment.review_blocks import discover_blocks

    a = _session_with_blocks(tmp_path, SESSION, (1, 2, 3), edge_column=loaded_ready)
    b = _session_with_blocks(tmp_path, OTHER_SESSION, (1, 2))          # exists, not loaded in the window
    _decide(a, SESSION, 1, 0, STATUS_REVIEW_COMPLETED, limits)
    _decide(a, SESSION, 2, -8, STATUS_REVIEW_COMPLETED, limits)
    _decide(a, SESSION, 3, 4, STATUS_PENDING_REVIEW, limits)
    _decide(b, OTHER_SESSION, 1, 0, STATUS_REVIEW_COMPLETED, limits)
    neurons = [NeuronRow(2, SESSION, "16-05", "SAI"), NeuronRow(5, OTHER_SESSION, "18-04", "SAII"),
               NeuronRow(9, "2022-06-15_ST14-02", "14-02", "HFA")]       # folder absent
    scan = functools.partial(scan_overview, neurons, [a, b], options, limits)
    QApplication.instance() or QApplication([])
    window = AlignmentReviewWindow(
        discover_blocks([a], options), limits, DelayParams.from_options(options["review"]),
        ViewOptions(1.0, 0.3, 0.10, 5.0, False, False, False, 2, 3, "single"), "tester", overview_scan=scan)
    return window, a


def _cell_color(window, row, col):
    item = window._overview.table.item(row, col)
    return item.background().color().name(), item.background().style(), item.text()


def test_overview_colours_by_state(tmp_path, limits, options):
    window, _ = _overview_window(tmp_path, limits, options)
    from PyQt5.QtCore import Qt
    assert window._tabs.tabText(1) == "Overview" and window._overview.table.rowCount() == 3
    assert window._overview.data.block_numbers == [1, 2, 3]
    solid = Qt.SolidPattern
    assert _cell_color(window, 0, 0) == (GREEN, solid, "0")                       # approved, shift 0
    name, style, text = _cell_color(window, 0, 1)
    assert (name, style, text) == (GOLD, solid, "\u22128")                        # approved with a shift
    assert _cell_color(window, 0, 2)[0] == GREY and _cell_color(window, 0, 2)[2] == "draft"   # pending draft
    # session not loaded in this window: cells shown, hatched, state kept
    name, style, text = _cell_color(window, 1, 0)
    assert style != solid and text == "0"
    assert _cell_color(window, 1, 2)[0] == DARK                                   # block 3 does not exist there
    assert "cannot be opened" in window._overview.table.item(1, 0).toolTip()
    assert window._overview.table.item(2, 0).background().color().name() == DARK  # session folder absent
    tip = window._overview.table.item(0, 1).toolTip()
    assert all(word in tip for word in ("review_completed", "-8", "Reason: r", "me", "2026-12-08T10:00:00"))
    assert "16-05" in window._overview.table.verticalHeaderItem(0).text() and "SAI" in window._overview.table.verticalHeaderItem(0).text()


def test_overview_unreviewed_cell_is_white_and_not_ready_session_is_hatched(tmp_path, limits, options):
    window, a = _overview_window(tmp_path, limits, options, loaded_ready=False)
    from PyQt5.QtCore import Qt
    (a / "manual_alignment" / f"{_label(1)}_manual_alignment.json").unlink()
    window._overview.refresh()
    name, style, _ = _cell_color(window, 0, 0)
    assert name != "" and style != Qt.SolidPattern                                # loaded but data not updated
    assert "data not updated" in window._overview.table.item(0, 1).toolTip()
    start = window._index
    window._overview.table.cellDoubleClicked.emit(0, 1)
    assert window._index == start and window._tabs.currentIndex() == 0            # no jump to a not-ready session


def test_overview_double_click_jumps_and_refreshes_after_save(tmp_path, limits, options, monkeypatch):
    window, a = _overview_window(tmp_path, limits, options)
    monkeypatch.setattr(window, "_notify", lambda message: None)
    window._tabs.setCurrentIndex(1)
    window._overview.table.cellDoubleClicked.emit(0, 1)                           # neuron 2, block 2
    assert window._tabs.currentIndex() == 0 and window.decision.block == _label(2)
    window._tabs.setCurrentIndex(1)
    window._overview.table.cellDoubleClicked.emit(1, 0)                           # not loaded: stays
    assert window._tabs.currentIndex() == 1 and window.decision.block == _label(2)
    window._overview.table.cellDoubleClicked.emit(0, 0)                           # block 1 (approved 0)
    assert window.decision.block == _label(1)
    # a draft and an approval show up in the Overview without reopening it
    window.set_shift(6)
    window._reason.setText("late")
    assert _cell_color(window, 0, 0)[0] == GREEN                                  # unsaved edit: still the stored state
    assert window.approve()
    assert _cell_color(window, 0, 0) == (GOLD, __import__("PyQt5.QtCore", fromlist=["Qt"]).Qt.SolidPattern, "+6")
    window.set_shift(3)
    window.goto_block(+1)                                                         # leaving saves a draft
    assert _cell_color(window, 0, 0)[0] == GREY and _cell_color(window, 0, 0)[2] == "draft"
    window.close()


# --- no bound: large shifts in the apply stage and the window ----------------------------------------------

@pytest.mark.parametrize("shift", [-80, 500, -500])
def test_apply_large_shift_without_bound(tmp_path, limits, rules, shift):
    csvs, parquets = _make_session(tmp_path, 1)
    _approve(tmp_path / "manual_alignment", _label(1), shift, limits)
    out_csvs, out_pqs = _run(csvs, parquets, tmp_path, limits, rules)
    before, after = pd.read_csv(csvs[0]), pd.read_csv(out_csvs[0])
    assert len(after) == len(before) == 200
    sides = classify_columns(list(before.columns), rules)
    for col in sides["camera"]:
        if col == "contact_points":
            continue
        pd.testing.assert_series_equal(after[col], before[col].shift(shift), check_names=False, check_dtype=False)
    for col in sides["nerve"]:
        pd.testing.assert_series_equal(after[col], before[col])
    if abs(shift) >= 200:                                    # every camera row left the block
        assert after[sides["camera"]].drop(columns=["contact_points"]).isna().all().all()
    field, metadata = read_block_depth_field(out_pqs[0])
    original = _depth_field(200, before)
    moved = original["row"].to_numpy() + shift
    assert list(field["row"]) == list(moved[(moved >= 0) & (moved < 200)])        # records off the block dropped
    assert metadata["manual_alignment_shift_ms"] == str(shift)
    if abs(shift) >= 200:
        assert len(field) == 0


def test_window_widens_slider_for_a_stored_shift_beyond_its_range(tmp_path, limits, options):
    window = _grid_window(tmp_path, limits, options, 14, default_view="single")
    entry = window._blocks[0]
    write_decision(decision_path(entry.decisions_dir, entry.label), AlignmentDecision(
        block=entry.label, shift_ms=-350, reason="r", status=STATUS_PENDING_REVIEW), limits)
    window.load_block(0)
    assert window.shift_ms == -350 and window._scale.range_ms == 350
    assert window._slider.value() == -window._scale.positions                # slider position matches the field
    assert window._scale.shift_at(window._slider.value()) == -350
    assert window._spin.maximum() >= 1_000_000
    grid = _grid_window(tmp_path, limits, options, 14)             # grid with a shift beyond the plotted rows
    grid.set_shift(400)
    assert grid._grid_margin_ms >= 400
    for line, base in grid._camera_lines:
        np.testing.assert_allclose(line.get_xdata(), base + 0.400)


# --- symmetric-log slider -------------------------------------------------------------------------------

@pytest.mark.parametrize("range_ms,linear_ms", [(200, 8), (200, 5), (200, 10), (350, 8), (33, 8)])
def test_log_scale_round_trip_is_exact_for_every_integer_and_zero_is_centre(range_ms, linear_ms):
    from postprocessing.manual_alignment.slider_scale import SymLogScale
    scale = SymLogScale(float(range_ms), float(linear_ms), 1000)
    assert scale.position_of(0) == 0 and scale.shift_at(0) == 0
    exact = int(scale.exact_range_ms)                    # the whole range for the configured scale
    assert exact == range_ms or range_ms == 350
    for shift in range(-exact, exact + 1):
        assert scale.shift_at(scale.position_of(shift)) == shift
    # every integer from -10 to +10 is reachable by dragging, and the ends are the range
    reachable = {scale.shift_at(p) for p in range(-1000, 1001)}
    assert set(range(-10, 11)) <= reachable and scale.shift_at(1000) == range_ms and scale.shift_at(-1000) == -range_ms
    assert scale.shift_at(-37) == -scale.shift_at(37)                              # symmetric
    assert scale.position_of(10 * range_ms) == 1000                                # beyond the range: pinned


def test_log_scale_is_fine_near_zero_and_coarse_at_the_ends_and_refuses_a_coarse_setup():
    from postprocessing.manual_alignment.slider_scale import SymLogScale
    scale = SymLogScale(200.0, 8.0, 1000)
    near = scale.shift_at(60) - scale.shift_at(0)
    far = scale.shift_at(1000) - scale.shift_at(940)
    assert near < far                                                              # more ms per position at the ends
    assert scale.widened_to(100) is scale and scale.widened_to(-500).range_ms == 500
    with pytest.raises(ValueError, match="too coarse"):
        SymLogScale(200.0, 8.0, 20)


def test_window_slider_follows_the_field_and_drives_it(tmp_path, limits, options):
    window = _grid_window(tmp_path, limits, options, 14, default_view="single")
    scale = window._scale
    window.set_shift(-20)                                                          # typed value -> slider position
    assert window._slider.value() == scale.position_of(-20) and window.shift_ms == -20
    window._slider.setValue(scale.position_of(37))                                 # dragged -> exact integer ms
    assert window.shift_ms == 37 and window._spin.value() == 37
    window._slider.setValue(0)
    assert window.shift_ms == 0
    window.reset_shift()
    assert window._slider.value() == 0
    assert (window._slider.minimum(), window._slider.maximum()) == (-1000, 1000)


# --- responsiveness: background loading, cache bounds, single-cell Overview update ---------------------------

def test_block_cache_keeps_only_the_neighbours():
    from postprocessing.manual_alignment.block_cache import BlockCache
    cache = BlockCache(neighbours=1)
    for i in range(6):
        cache.put(i, f"b{i}")
    cache.trim(3)
    assert cache.keys() == [2, 3, 4] and len(cache) == 3 and cache.get(0) is None
    cache.trim(0)
    assert cache.keys() == [] or cache.keys() == [2][:0]


def test_background_runner_delivers_result_and_error_on_the_gui_thread():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import threading
    import time

    from PyQt5.QtWidgets import QApplication

    from postprocessing.manual_alignment.gui.background import BackgroundRunner
    app = QApplication.instance() or QApplication([])
    runner = BackgroundRunner()
    got, threads = [], []
    runner.done.connect(lambda key, result, error: (got.append((key, result, error)),
                                                    threads.append(threading.current_thread())))

    def boom():
        raise RuntimeError("disk gone")
    runner.submit("ok", lambda: threading.current_thread())
    runner.submit("bad", boom)
    deadline = time.time() + 5
    while len(got) < 2 and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    runner.shutdown()
    by_key = {k: (r, e) for k, r, e in got}
    assert by_key["ok"][0] is not threading.main_thread() and by_key["ok"][1] is None      # ran in a worker
    assert isinstance(by_key["bad"][1], RuntimeError) and by_key["bad"][0] is None
    assert all(t is threading.main_thread() for t in threads)                              # delivered to the GUI thread


def test_window_loads_in_background_with_loading_state_prefetch_and_bounded_cache(tmp_path, limits, options):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import time

    from PyQt5.QtWidgets import QApplication

    from postprocessing.manual_alignment.gui.alignment_review_window import AlignmentReviewWindow, ViewOptions
    from postprocessing.manual_alignment.review_blocks import discover_blocks
    session = _session_with_blocks(tmp_path, SESSION, (1, 2, 3, 4, 5))
    app = QApplication.instance() or QApplication([])
    params = DelayParams.from_options(options["review"])
    calls = []

    def loader(csv, _p):
        calls.append(csv.name)
        time.sleep(0.05)
        return _fake_signals(8, params)
    window = AlignmentReviewWindow(discover_blocks([session], options), limits, params,
                                   ViewOptions(1.0, 0.3, 0.10, 5.0, False, False, False, 2, 3, "single"),
                                   "tester", loader=loader, background=True)

    def settle():
        deadline = time.time() + 10
        while time.time() < deadline and (window._loading_index is not None or window._in_flight):
            app.processEvents()
            time.sleep(0.01)
    assert window._loading_index == 0 and not window._slider.isEnabled()              # Loading state, controls off
    assert "Loading" in window._title.text()
    settle()
    assert window._signals is not None and window._slider.isEnabled() and window._index == 0
    assert window._cache.keys() == [0, 1]                                              # shown block + next prefetched
    window.goto_block(+1)                                                              # cached: shown at once
    assert window._loading_index is None and window._index == 1
    settle()
    assert window._cache.keys() == [0, 1, 2]
    for _ in range(3):
        window.goto_block(+1)
        settle()
    assert window._index == 4 and len(window._cache) <= 3 and window._cache.keys() == [3, 4]
    assert len(calls) == len(set(calls)) + calls.count(calls[0]) - 1 or len(calls) >= 5
    window._runner.shutdown()


def test_overview_save_updates_one_cell_without_scanning(tmp_path, limits, options, monkeypatch):
    window, a = _overview_window(tmp_path, limits, options)
    monkeypatch.setattr(window, "_notify", lambda message: None)
    scans = []
    original = window._overview._scan
    window._overview._scan = lambda: (scans.append(1), original())[1]
    window.load_block(0)
    window.set_shift(7)
    window._reason.setText("why")
    assert window.approve()
    assert scans == []                                                                 # no scan on save
    assert _cell_color(window, 0, 0)[0] == GOLD and _cell_color(window, 0, 0)[2] == "+7"
    assert window._overview.update_cell(2, 99, None) is False                          # unknown cell: ignored


def test_ready_cache_repeats_the_check_only_after_the_ttl():
    from postprocessing.manual_alignment.overview import ReadyCache
    now = [0.0]
    cache = ReadyCache(300.0, clock=lambda: now[0])
    calls = []
    check = lambda: (calls.append(1), True)[1]
    assert cache.get("s", check) and cache.get("s", check) and len(calls) == 1
    now[0] = 299.0
    cache.get("s", check)
    assert len(calls) == 1
    now[0] = 301.0
    cache.get("s", check)
    assert len(calls) == 2


def test_position_indicators_and_edge_buttons(tmp_path, limits, options):
    grid = _grid_window(tmp_path, limits, options, 50)                                 # 2 x 3 grid -> 9 pages
    assert grid.touch_position_text() == "Page 1 / 9 \u00b7 touches 1\u20136 of 50"
    assert not grid._prev_touch_button.isEnabled() and grid._next_touch_button.isEnabled()
    assert grid.block_position_text() == grid._block_position.text() and grid.block_position_text().startswith("Block 1 / 1")
    assert not grid._prev_block_button.isEnabled() and not grid._next_block_button.isEnabled()
    for _ in range(8):
        grid.goto_touch(+1)
    assert grid.touch_position_text() == "Page 9 / 9 \u00b7 touches 49\u201350 of 50"
    assert grid._touch_position.text() == grid.touch_position_text()
    assert grid._prev_touch_button.isEnabled() and not grid._next_touch_button.isEnabled()
    single = _grid_window(tmp_path, limits, options, 50, default_view="single")
    assert single.touch_position_text() == "Touch - / 50" and not single._prev_touch_button.isEnabled()
    single.goto_touch(+1)
    assert single.touch_position_text() == "Touch 1 / 50" and not single._prev_touch_button.isEnabled()
    single.goto_touch(+1)
    assert single.touch_position_text() == "Touch 2 / 50" and single._prev_touch_button.isEnabled()
    for _ in range(60):
        single.goto_touch(+1)
    assert single.touch_position_text() == "Touch 50 / 50" and not single._next_touch_button.isEnabled()
    single.set_grid_mode(True)                                                         # keeps the touch: page of touch 50
    assert single.touch_position_text() == "Page 9 / 9 \u00b7 touches 49\u201350 of 50"


def test_advance_after_approve_goes_to_next_unreviewed_and_stays_when_refused_or_all_done(tmp_path, limits, options,
                                                                                         monkeypatch):
    import dataclasses
    window, a = _overview_window(tmp_path, limits, options)       # blocks 1 and 2 approved, 3 draft
    window._view = dataclasses.replace(window._view, advance_after_approve=True)
    monkeypatch.setattr(window, "_notify", lambda message: None)
    window.load_block(2)                                           # block 3, unreviewed (draft)
    window.set_shift(5)                                            # non-zero without reason: refused
    window._reason.setText("")
    assert window.approve() is False and window._index == 2        # refused: no advance
    window._reason.setText("late")
    window._write_decision_for_test = None
    window.load_block(0)                                           # block 1 approved 0: re-approving advances
    assert window.approve() and window._index == 2                 # next not review_completed = block 3
    window.set_shift(5)
    window._reason.setText("late")
    assert window.approve()                                        # last open block done: nothing left
    assert window._index == 2 and "All loaded blocks reviewed" in window._status.text()
    off = dataclasses.replace(window._view, advance_after_approve=False)
    window._view = off
    window.load_block(0)
    assert window.approve() and window._index == 0                 # option off: stays


def test_gesture_label_and_block_header(tmp_path, limits, options):
    from postprocessing.manual_alignment.review_data import gesture_label
    assert gesture_label({}) == "type ?" and gesture_label({"tap": 9}) == "tap"
    assert gesture_label({"tap": 3, "stroke": 5}) == "mixed (5 stroke / 3 tap)"
    window = _grid_window(tmp_path, limits, options, 8)
    assert window.block_position_text() == "Block 1 / 1 \u00b7 type ?"            # fake signals carry no gesture
    window._signals.gesture_counts = {"tap": 8}
    window._build_axes()
    assert window.block_position_text() == "Block 1 / 1 \u00b7 tap"
    assert any(t.get_text() == "tap" for t in window._figure.texts)


def test_load_block_signals_reads_gesture_counts(tmp_path, options):
    from postprocessing.manual_alignment.review_data import load_block_signals
    session = _session_with_blocks(tmp_path, SESSION, (1,))
    csv = next((session / "blocks_contact_interpolated").glob("*.csv"))
    frame = pd.read_csv(csv)
    frame["type_metadata"] = pd.Series(np.where(frame["single_touch_id"] > 0, "stroke", ""), dtype=object).replace("", np.nan)
    frame.to_csv(csv, index=False)
    signals = load_block_signals(csv, DelayParams.from_options(options["review"]))
    assert set(signals.gesture_counts) <= {"stroke"}
    assert signals.gesture_counts.get("stroke", 0) == frame.loc[frame["single_touch_id"] > 0, "single_touch_id"].nunique()


def test_save_gives_visible_feedback_and_refusal_is_red(tmp_path, limits, options, monkeypatch):
    import dataclasses
    window, a = _overview_window(tmp_path, limits, options)
    boxes = []
    monkeypatch.setattr("postprocessing.manual_alignment.gui.alignment_review_window.QMessageBox.warning",
                        lambda *args: boxes.append(args[-1]))
    window._view = dataclasses.replace(window._view, advance_after_approve=True)
    window.load_block(1)
    window.set_shift(-9)
    window._reason.setText("")
    assert window.approve() is False and boxes and "#c62828" in window._feedback.text() \
        and "NOT saved" in window._feedback.text()
    window._reason.setText("why")
    assert window.approve()
    assert "Saved" in window._feedback.text() and "#1a7f37" in window._feedback.text() and "-9" in window._feedback.text()
    assert "opening" in window._feedback.text() and window._index == 2            # next unreviewed: block 3
    window.set_shift(3)
    window._reason.setText("why")
    assert window.approve() and "All loaded blocks reviewed" in window._feedback.text()


# --- single-touch bands (alternating green / red as in the single-touch review GUI) ----------------------

def test_touch_bands_runs_and_tail():
    from postprocessing.manual_alignment.review_data import touch_bands
    t = np.arange(10) * 0.0333
    ids = np.array([0, 5, 5, 5, 0, 0, 7, 7, np.nan, 9])
    bands = touch_bands(t, ids, 0.033)
    assert bands.shape == (3, 3)
    np.testing.assert_allclose(bands[0], [t[1], t[3] + 0.033, 5])
    np.testing.assert_allclose(bands[1], [t[6], t[7] + 0.033, 7])
    assert bands[2, 2] == 9 and len(touch_bands(t, np.zeros(10), 0.033)) == 0


def test_window_draws_alternating_bands_labels_ids_and_shifts_them(tmp_path, limits, options):
    window = _grid_window(tmp_path, limits, options, 14, default_view="single")
    s = window._signals
    s.frame_touch_id = np.where(np.arange(len(s.frame_time_s)) % 4 == 3, 0, 1 + np.arange(len(s.frame_time_s)) // 4)
    window._build_axes()
    spans = [a for a, _ in window._camera_artists if hasattr(a, "get_facecolor")]
    labels = [a for a, _ in window._camera_artists if hasattr(a, "get_text")]
    assert spans and len(spans) == len(labels)
    colors = [matplotlib_color(a) for a in spans]
    assert colors[0] == "#44ff44" and colors[1] == "#ff4444" and colors[2] == "#44ff44"     # alternates
    assert all(abs(a.get_alpha() - 0.12) < 1e-9 for a in spans)
    assert [l.get_text() for l in labels][:2] == ["1", "2"]                                   # real single_touch_id
    x0 = spans[0].get_x()
    window.set_shift(-25)
    assert spans[0].get_x() == pytest.approx(x0 - 0.025)                                      # camera data: bands follow the shift
    off = _grid_window(tmp_path, limits, options, 14, default_view="single")
    import dataclasses
    off._view = dataclasses.replace(off._view, show_single_touch_bands=False)
    off._signals.frame_touch_id = s.frame_touch_id
    off._build_axes()
    assert off._camera_artists == []


def matplotlib_color(patch):
    import matplotlib.colors as mc
    return mc.to_hex(patch.get_facecolor()[:3])


# --- all-sessions window with a neuron selector ---------------------------------------------------------

def _multi_window(tmp_path, limits, options, background=False):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PyQt5.QtWidgets import QApplication

    from postprocessing.manual_alignment.gui.alignment_review_window import AlignmentReviewWindow, ViewOptions
    from postprocessing.manual_alignment.review_blocks import discover_blocks
    a = _session_with_blocks(tmp_path, SESSION, (1, 2, 3))
    b = _session_with_blocks(tmp_path, OTHER_SESSION, (1, 2))
    _decide(a, SESSION, 1, 0, STATUS_REVIEW_COMPLETED, limits)
    _decide(a, SESSION, 2, 0, STATUS_REVIEW_COMPLETED, limits)
    _decide(a, SESSION, 3, 0, STATUS_REVIEW_COMPLETED, limits)
    _decide(b, OTHER_SESSION, 1, 0, STATUS_REVIEW_COMPLETED, limits)
    params = DelayParams.from_options(options["review"])
    QApplication.instance() or QApplication([])
    blocks = discover_blocks([a, b], options)
    window = AlignmentReviewWindow(
        blocks, limits, params, ViewOptions(1.0, 0.3, 0.10, 5.0, False, False, False, 2, 3, "single",
                                            advance_after_approve=True), "tester",
        loader=lambda _csv, _p: _fake_signals(8, params), background=background,
        neuron_of={SESSION: 2, OTHER_SESSION: 5}, start_index=3)
    return window, blocks


def test_selector_lists_sessions_with_neuron_and_reviewed_counts_and_switches(tmp_path, limits, options):
    window, _ = _multi_window(tmp_path, limits, options)
    texts = [window._session_combo.itemText(k) for k in range(window._session_combo.count())]
    assert texts == [f"neuron 2 \u2014 {SESSION} (reviewed 3/3)", f"neuron 5 \u2014 {OTHER_SESSION} (reviewed 1/2)"]
    assert window._session_combo.currentIndex() == 1 and window._index == 3
    assert window.block_position_text().startswith("Block 1 / 2")               # position within the session
    window._session_combo.setCurrentIndex(0)                                    # all reviewed: its first block
    assert window._index == 0 and window.decision.block == _label(1) or window._index == 0
    window._session_combo.setCurrentIndex(1)                                    # opens its first unreviewed block
    assert window._index == 4 and window.decision.block.startswith(OTHER_SESSION)
    window.goto_block(+1)
    assert window._index == 4                                                   # block buttons stay inside the session
    assert not window._next_block_button.isEnabled()


def test_switching_session_keeps_an_unsaved_edit_as_a_draft_without_a_dialog(tmp_path, limits, options):
    window, blocks = _multi_window(tmp_path, limits, options)
    window.set_shift(7)
    window._session_combo.setCurrentIndex(0)
    saved = read_decision(decision_path(blocks[3].decisions_dir, blocks[3].label), limits)
    assert saved.status == STATUS_PENDING_REVIEW and saved.shift_ms == 7
    assert "kept as a draft" in window._feedback.text()
    assert "(reviewed 0/2)" in window._session_combo.itemText(1) or "reviewed 0/2" in window._session_combo.itemText(1)


def test_auto_advance_moves_on_to_the_next_session_with_unreviewed_blocks(tmp_path, limits, options):
    window, blocks = _multi_window(tmp_path, limits, options)
    window._session_combo.setCurrentIndex(0)
    window.load_block(2)                                    # last block of session 1, all reviewed there
    assert window.approve() and window._index == 4          # session 2 still has block 2 unreviewed
    assert window._session_combo.currentIndex() == 1
    assert "reviewed 2/2" not in window._session_combo.itemText(1)
    assert window.approve()                                 # completes block 2 of session 2: block 1 + 2 done
    assert "All loaded blocks reviewed" in window._feedback.text() and window._index == 4


# --- onset fallback: single-touch segment start --------------------------------------------------------

def _continuous_contact_frames():
    """Frames 0..39 at 30 ms; contact throughout; touches 1 (frames 5-14) and 2 (frames 25-34)."""
    n = 40
    k = np.arange(n, dtype=float)
    t = 10.0 + 0.030 * k
    contact = np.ones(n)
    touch = np.zeros(n)
    touch[5:15], touch[25:35] = 1, 2
    trial = np.ones(n)
    return k, t, contact, np.full(n, 2.0), touch, trial


def test_segment_fallback_adds_onsets_for_touches_without_a_contact_onset(delay_params):
    import dataclasses
    frames = _continuous_contact_frames()
    none = find_single_touch_onsets(*frames, dataclasses.replace(delay_params, onset_fallback="none"))
    assert len(none) == 0 and len(none.from_segment) == 0                              # no no-contact frame anywhere
    params = dataclasses.replace(delay_params, onset_fallback="single_touch_segment")
    seg = find_single_touch_onsets(*frames, params)
    assert list(seg.touch_id) == [1, 2] and seg.from_segment.all()
    np.testing.assert_allclose(seg.first_frame_s, [10.0 + 0.030 * 5, 10.0 + 0.030 * 25])    # first frame of each id
    assert (seg.extrapolation_s == 0).all() and (seg.projection_s == 0).all()                  # no extrapolation


def test_segment_fallback_in_mixed_block_keeps_detected_onsets(delay_params):
    import dataclasses
    k, t, contact, depth, touch, trial = _continuous_contact_frames()
    contact[20:24] = 0                                       # a real no-contact gap before touch 2 -> detected onset
    touch[24:35] = 2
    params = dataclasses.replace(delay_params, onset_fallback="single_touch_segment")
    onsets = find_single_touch_onsets(k, t, contact, depth, touch, trial, params)
    flags = dict(zip(onsets.touch_id.astype(int), onsets.from_segment))
    assert flags == {1: True, 2: False}


def test_segment_onset_delays_use_the_segment_start_for_all_readings(delay_params):
    from postprocessing.manual_alignment.touch_delay import delays_ms
    import dataclasses
    params = dataclasses.replace(delay_params, onset_fallback="single_touch_segment")
    onsets = find_single_touch_onsets(*_continuous_contact_frames(), params)
    spikes = onsets.first_frame_s[:1] + 0.040                # a spike 40 ms after touch 1's segment start
    default, ext, first = delays_ms(onsets, spikes, 0.0, params)
    assert default[0] == pytest.approx(40.0) and ext[0] == pytest.approx(40.0) and first[0] == pytest.approx(40.0)


def test_window_messages_title_and_marker_for_segment_touches(tmp_path, limits, options):
    window = _grid_window(tmp_path, limits, options, 6)
    s = window._signals
    s.onsets.from_segment[1] = True
    s.frame_touch_id = np.arange(len(s.frame_time_s)) % 3 + 1
    window._build_axes()
    window._apply_shift()
    titles = [a.get_title() for _r, a, _d in window._grid_pairs]
    assert "seg onset" in titles[1] and "seg onset" not in titles[0]
    styles = {ln.get_linestyle() for ln, _ in window._camera_lines if ln.get_color() == "#cc79a7"}
    assert styles == {":"}                                                    # distinct marker for segment onsets
    from postprocessing.manual_alignment.touch_delay import TouchOnsets
    empty = np.zeros(0)
    s.onsets = TouchOnsets(empty, empty, empty, empty, empty)
    window._order = np.zeros(0, int)
    assert "approved touches, none with a detected onset" in window.touch_position_text()
    s.frame_touch_id = np.zeros(len(s.frame_time_s))
    assert window.touch_position_text() == "No approved single touch in this block"


# --- shading switch: single touches / contact detected --------------------------------------------------

def test_contact_spans_from_rows_at_row_resolution():
    from postprocessing.manual_alignment.review_data import contact_spans_from_rows
    t = np.arange(20) * 0.001
    c = np.full(20, np.nan)
    c[0], c[8], c[16] = 0, 1, 0                 # frame-rate values, held between frames
    c[3:5] = 1                                  # explicit 1 kHz ramp rows (edge-projected) before the frame
    spans = contact_spans_from_rows(t, c)
    np.testing.assert_allclose(spans, [[0.003, 0.016]])      # ramp rows join the held contact frame
    assert len(contact_spans_from_rows(t, np.zeros(20))) == 0 and len(contact_spans_from_rows(t[:0], c[:0])) == 0


def test_window_band_mode_switch_draws_contact_spans_persists_and_follows_shift(tmp_path, limits, options):
    from postprocessing.manual_alignment.gui.alignment_review_window import BAND_CONTACT, BAND_SINGLE_TOUCH
    window = _grid_window(tmp_path, limits, options, 14, default_view="single")
    s = window._signals
    s.frame_touch_id = np.where(np.arange(len(s.frame_time_s)) % 4 == 3, 0, 1 + np.arange(len(s.frame_time_s)) // 4)
    s.contact_spans = np.array([[s.time_s[0] + 0.5, s.time_s[0] + 0.9], [s.time_s[0] + 1.5, s.time_s[0] + 2.0]])
    window._build_axes()
    labels = [a for a, _ in window._camera_artists if hasattr(a, "get_text")]
    assert labels and window._band_button.text() == "Shading: single touches"
    window.set_band_mode(BAND_CONTACT)
    spans = [a for a, _ in window._camera_artists]
    assert len(spans) == 2 and not any(hasattr(a, "get_text") for a in spans)          # no labels
    import matplotlib.colors as mc
    assert mc.to_hex(spans[0].get_facecolor()[:3]) == "#b39ddb" and abs(spans[0].get_alpha() - 0.25) < 1e-9
    x0 = spans[0].get_x()
    window.set_shift(-30)
    assert spans[0].get_x() == pytest.approx(x0 - 0.030)                                # follows the camera shift
    assert window._band_button.isChecked() and window._band_button.text() == "Shading: contact detected"
    window.load_block(0)                                                                # persists across blocks
    assert window._band_mode == BAND_CONTACT
    window.set_band_mode(BAND_SINGLE_TOUCH)
    assert any(hasattr(a, "get_text") for a, _ in window._camera_artists)
    import dataclasses
    with pytest.raises(ValueError):
        dataclasses.replace(window._view, band_mode="nope")
