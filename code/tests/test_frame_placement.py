"""Unit tests for merging.frame_placement (synthetic data only)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from merging.frame_placement import (  # noqa: E402
    EDGE_SOURCE_BOUNDARY,
    EDGE_SOURCE_SUBFRAME,
    OFF_EDGE,
    ON_EDGE,
    FramePlacementParams,
    advance_by_samples,
    boundary_edge_uncertainty_ms,
    boundary_eligible,
    classify_transitions,
    coarse_offset_from_lag,
    conduction_lag_samples,
    corrected_lit_fraction,
    evaluate_acceptance,
    fit_block_offset,
    fit_block_placement,
    frame_gap_midpoint_ms,
    fit_offset,
    led_state_on_sample_grid,
    linearised_roi_mean,
    list_glitch_frames,
    nearest_sample_rows,
    normalise_led,
    pair_edges,
    place_frames_on_sample_rows,
    robust_levels,
    subframe_edge_offset_ms,
    ttl_edges,
    validate_frame_index,
)

# Values mirror the stage configuration (configs/merging_pipeline_frame_placement_dag.yaml).
PARAMS = FramePlacementParams(
    frame_period_ms=33.3457,
    exposure_ms=28.4,
    lit_fraction_exponent=1.595,
    lit_fraction_bounds=(0.1, 0.9),
    min_edge_contrast=0.3,
    glitch_factor=1.0,
    local_level_frames=6,
    min_local_level_frames=3,
    pairing_window_ms=100.0,
    min_usable_edges=1,
    warn_residual_sd_ms=5.0,
    max_residual_sd_ms=8.0,
    slope_alert_n_se=2.0,
    boundary_fallback=True,
    boundary_fallback_below_subframe_edges=1,
    boundary_min_stable_frames=3,
)


# ---------------------------------------------------------------------------
# Synthetic block: LED square wave integrated over exposure windows
# ---------------------------------------------------------------------------


def _simulate_block(
    a_ms,
    period_ms,
    exposure_ms,
    n_frames,
    edge_times_ms,
    off_val=10.0,
    on_val=50.0,
    exponent=PARAMS.lit_fraction_exponent,
):
    """Frames exposed over [T_k - E/2, T_k + E/2], T_k = a + k*P; LED on between
    consecutive (on, off) edge times. The brightness of a frame lit for a share s
    of its exposure follows the inverse lit-fraction correction, s ** (1/g).
    TTL sampled at 1 kHz on integer ms."""
    t_frames = a_ms + np.arange(n_frames) * period_ms
    lo, hi = t_frames - exposure_ms / 2, t_frames + exposure_ms / 2
    on_starts, on_ends = edge_times_ms[0::2], edge_times_ms[1::2]
    lit = np.zeros(n_frames)
    for s, e in zip(on_starts, on_ends):
        lit += np.clip(np.minimum(hi, e) - np.maximum(lo, s), 0, None) / exposure_ms
    x = off_val + (on_val - off_val) * lit ** (1.0 / exponent)
    led_on = (lit >= 0.5).astype(int)
    time_ms = np.arange(0.0, float(np.ceil(t_frames[-1] + period_ms)))
    ttl = np.zeros_like(time_ms)
    for s, e in zip(on_starts, on_ends):
        ttl[(time_ms >= s) & (time_ms < e)] = 1.0
    return x, led_on, ttl, time_ms


@pytest.fixture(scope="module")
def block():
    rng = np.random.default_rng(20261119)
    durations = rng.integers(400, 1500, size=24).astype(float)
    edges = 700.0 + np.cumsum(durations)  # integer ms: TTL edge times are exact
    a = 123.456
    n_frames = int((edges[-1] + 900.0 - a) / PARAMS.frame_period_ms)
    x, led_on, ttl, time_ms = _simulate_block(a, PARAMS.frame_period_ms, PARAMS.exposure_ms, n_frames, edges)
    return {"a": a, "x": x, "led_on": led_on, "ttl": ttl, "time_ms": time_ms, "edges": edges}


def _run_block(x, led_on, ttl, time_ms, coarse_offset_ms, params=PARAMS):
    off, on = robust_levels(x, led_on)
    r = normalise_led(x, off, on)
    glitches = list_glitch_frames(r, params.glitch_factor)
    led_edges = classify_transitions(r, led_on, glitches, params)
    tt, tp = ttl_edges(ttl, time_ms)
    fit, pairs = fit_block_offset(led_edges, tt, tp, coarse_offset_ms, params, glitches, r[glitches])
    return {"levels": (off, on), "r": r, "glitches": glitches, "led_edges": led_edges, "fit": fit, "pairs": pairs}


# ---------------------------------------------------------------------------
# End-to-end recovery
# ---------------------------------------------------------------------------


def test_recovers_offset_noise_free_both_polarities_unbiased(block):
    out = _run_block(block["x"], block["led_on"], block["ttl"], block["time_ms"], block["a"] + 40.0)
    fit = out["fit"]
    assert fit.n_on >= 3 and fit.n_off >= 3
    assert abs(fit.offset_ms - block["a"]) < 0.5
    assert abs(fit.on_residual_mean_ms) < 0.5
    assert abs(fit.off_residual_mean_ms) < 0.5
    # Noise-free residuals are float round-off, so only the failure list is checked.
    assert not evaluate_acceptance(fit, PARAMS).failures
    assert fit.period_ms == PARAMS.frame_period_ms and fit.exposure_ms == PARAMS.exposure_ms
    assert fit.lit_fraction_exponent == PARAMS.lit_fraction_exponent


def test_led_edge_times_match_true_edges(block):
    out = _run_block(block["x"], block["led_on"], block["ttl"], block["time_ms"], block["a"])
    for e in out["led_edges"]:
        if e.usable:
            true_edge = block["edges"][np.argmin(np.abs(block["edges"] - (block["a"] + e.subframe_offset_ms)))]
            assert abs(block["a"] + e.subframe_offset_ms - true_edge) < 0.5


# ---------------------------------------------------------------------------
# 1.1 Levels, normalisation, glitches
# ---------------------------------------------------------------------------


def test_linearised_roi_mean_and_scale_invariance():
    g = np.array([[[1.0, 3.0]], [[2.0, 2.0]]])
    assert np.allclose(linearised_roi_mean(g, 2.0), [5.0, 4.0])
    led_on = np.array([0, 1])
    x1 = linearised_roi_mean(np.stack([np.full((2, 2), 20.0), np.full((2, 2), 200.0)]), 2.2)
    x2 = linearised_roi_mean(np.stack([np.full((2, 2), 20.0), np.full((2, 2), 200.0)]) / 255.0, 2.2)
    r1, r2 = normalise_led(x1, *robust_levels(x1, led_on)), normalise_led(x2, *robust_levels(x2, led_on))
    assert np.allclose(r1, r2)


def test_robust_levels_are_medians_and_validate():
    x = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 100.0, np.nan])
    led_on = np.array([0, 0, 0, 1, 1, 1, 1])
    assert robust_levels(x, led_on) == (2.0, 11.0)
    with pytest.raises(ValueError):
        robust_levels(x, np.zeros(7, dtype=int))
    with pytest.raises(ValueError):
        robust_levels(np.array([5.0, 1.0]), np.array([0, 1]))
    with pytest.raises(ValueError):
        robust_levels(x, np.array([0, 0, 0, 1, 1, 2, 1]))


def test_glitches_do_not_change_levels_or_real_edges_and_exclude_only_their_edge(block):
    x, led_on = block["x"].copy(), block["led_on"]
    clean = _run_block(x, led_on, block["ttl"], block["time_ms"], block["a"])
    usable = [e for e in clean["led_edges"] if e.usable]
    target = usable[len(usable) // 2]
    plateau = np.flatnonzero(np.abs(clean["r"] - np.round(clean["r"])) < 1e-12)
    near_edge = np.zeros(x.size, dtype=bool)
    for e in clean["led_edges"]:
        near_edge[max(e.transition_frame - 8, 0) : e.transition_frame + 8] = True
    candidates = plateau[~near_edge[plateau]]
    glitch_idx = np.sort(
        np.concatenate([candidates[:: max(len(candidates) // 5, 1)][:5], [target.transition_frame + 1]])
    )
    assert np.all(np.diff(glitch_idx) > 1)
    on_level = clean["levels"][1]
    x[glitch_idx] = 4.0 * on_level

    dirty = _run_block(x, led_on, block["ttl"], block["time_ms"], block["a"])
    assert dirty["levels"] == clean["levels"]
    assert np.array_equal(dirty["glitches"], glitch_idx)
    assert len(dirty["fit"].glitch_frames) == 6 and all(v > 2.0 for v in dirty["fit"].glitch_values)
    for e_clean, e_dirty in zip(clean["led_edges"], dirty["led_edges"]):
        if e_clean.transition_frame == target.transition_frame:
            assert e_dirty.reason == "glitch" and not e_dirty.usable
        else:
            assert e_dirty.reason == e_clean.reason
            assert e_dirty.contrast == pytest.approx(e_clean.contrast, nan_ok=True)
    assert abs(dirty["fit"].offset_ms - block["a"]) < 0.5


def test_list_glitch_frames_isolation_and_nan():
    r = np.array([3.0, 0.0, 1.0, 2.5, 1.0, 2.5, 2.6, 0.0, np.nan, 3.0, 0.0])
    # 0: edge frame, one neighbour below -> glitch; 3: isolated -> glitch;
    # 5, 6: adjacent pair -> not isolated; 9: NaN neighbour -> not listed.
    assert list(list_glitch_frames(r, 1.0)) == [0, 3]


def test_validate_frame_index():
    validate_frame_index([0, 1, 2])
    for bad in ([1, 2, 3], [0, 2, 3], [0, 1, 1], []):
        with pytest.raises(ValueError):
            validate_frame_index(bad)


# ---------------------------------------------------------------------------
# 1.2 Classification cases
# ---------------------------------------------------------------------------


def _on_edge_case(prev, nxt, low=0.0, high=1.0, n_before=8, n_after=8):
    r = np.array([low] * n_before + [prev, nxt] + [high] * n_after, dtype=float)
    led_on = np.array([0] * (n_before + 1) + [1] * (n_after + 1))
    edges = classify_transitions(r, led_on, np.array([], dtype=int), PARAMS)
    assert len(edges) == 1 and edges[0].transition_frame == n_before + 1
    return edges[0]


def test_classification_single_on_edge_position():
    e = _on_edge_case(0.0, 0.4)
    assert (e.edge_class, e.reason, e.polarity, e.frame_k) == ("single", "", ON_EDGE, 9)
    assert e.lit_fraction == pytest.approx(0.4) and e.contrast == pytest.approx(1.0)
    share = 0.4**PARAMS.lit_fraction_exponent
    assert e.corrected_lit_fraction == pytest.approx(share)
    assert e.subframe_offset_ms == pytest.approx(9 * PARAMS.frame_period_ms + (0.5 - share) * PARAMS.exposure_ms)


def test_classification_single_off_edge_position():
    r = np.array([1.0] * 8 + [0.25, 0.0] + [0.0] * 8)
    led_on = np.array([1] * 9 + [0] * 9)
    (e,) = classify_transitions(r, led_on, np.array([], dtype=int), PARAMS)
    assert (e.edge_class, e.polarity, e.frame_k) == ("single", OFF_EDGE, 8)
    share = 0.25**PARAMS.lit_fraction_exponent
    assert e.subframe_offset_ms == pytest.approx(8 * PARAMS.frame_period_ms + (share - 0.5) * PARAMS.exposure_ms)


# ---------------------------------------------------------------------------
# Lit-fraction correction: known edge time -> brightness -> recovered edge time
# ---------------------------------------------------------------------------

EDGE_TIME_TOL_MS = 1e-6  # noise-free: float round-off only


def _measured_lit_fraction(edge_rel_ms, polarity, params=PARAMS):
    """Brightness-derived lit fraction of a frame with T_k = 0 and an LED edge at
    ``edge_rel_ms``: the lit share of the exposure through the inverse correction
    ``f_meas = share ** (1/g)`` (on-edge lit at the end, off-edge at the start)."""
    half = params.exposure_ms / 2
    lit_ms = half - edge_rel_ms if polarity == ON_EDGE else edge_rel_ms + half
    return (lit_ms / params.exposure_ms) ** (1.0 / params.lit_fraction_exponent)


@pytest.mark.parametrize("polarity", [ON_EDGE, OFF_EDGE])
@pytest.mark.parametrize("edge_rel_ms", np.linspace(-12.0, 12.0, 9))
def test_corrected_lit_fraction_recovers_edge_time(polarity, edge_rel_ms):
    f_meas = _measured_lit_fraction(edge_rel_ms, polarity)
    share = corrected_lit_fraction(f_meas, PARAMS.lit_fraction_exponent)
    recovered = subframe_edge_offset_ms(share, polarity, PARAMS.exposure_ms)
    assert recovered == pytest.approx(edge_rel_ms, abs=EDGE_TIME_TOL_MS)


@pytest.mark.parametrize("polarity", [ON_EDGE, OFF_EDGE])
@pytest.mark.parametrize("edge_rel_ms", [-8.0, -3.0, 0.0, 4.0, 8.0])
def test_classified_edge_time_from_brightness(polarity, edge_rel_ms):
    f_meas = _measured_lit_fraction(edge_rel_ms, polarity)
    if polarity == ON_EDGE:  # partly lit frame 9, the first frame flagged on
        r, led_on, k = [0.0] * 9 + [f_meas] + [1.0] * 8, [0] * 9 + [1] * 9, 9
    else:  # partly lit frame 8, the last frame flagged on
        r, led_on, k = [1.0] * 8 + [f_meas] + [0.0] * 9, [1] * 9 + [0] * 9, 8
    (e,) = classify_transitions(np.array(r), np.array(led_on), np.array([], dtype=int), PARAMS)
    assert (e.edge_class, e.polarity, e.frame_k) == ("single", polarity, k)
    assert e.subframe_offset_ms == pytest.approx(k * PARAMS.frame_period_ms + edge_rel_ms, abs=EDGE_TIME_TOL_MS)
    # Without the correction (g = 1) the same brightness misplaces a mid-frame edge by several ms.
    (u,) = classify_transitions(
        np.array(r), np.array(led_on), np.array([], dtype=int), replace(PARAMS, lit_fraction_exponent=1.0)
    )
    if edge_rel_ms == 0.0:
        assert abs(u.subframe_offset_ms - e.subframe_offset_ms) > 3.0


@pytest.mark.parametrize(
    "prev, nxt, kwargs, edge_class, reason",
    [
        (0.0, 1.0, {}, "none", "no_partly_lit_frame"),
        (0.3, 0.7, {}, "double", "two_partly_lit_frames"),
        (0.0, 0.1, {}, "none", "no_partly_lit_frame"),  # f == low bound is not partly lit
        (0.0, 0.9, {}, "none", "no_partly_lit_frame"),  # f == high bound is not partly lit
        (0.0, 0.15, {"high": 0.2}, "undetermined", "low_contrast"),
        (0.0, 0.4, {"n_after": 2}, "undetermined", "too_few_clean_frames"),
        (np.nan, 0.4, {}, "undetermined", "nan"),
    ],
)
def test_classification_exclusions(prev, nxt, kwargs, edge_class, reason):
    e = _on_edge_case(prev, nxt, **kwargs)
    assert (e.edge_class, e.reason, e.usable) == (edge_class, reason, False)
    assert e.frame_k == -1 and np.isnan(e.subframe_offset_ms)
    assert e.pairing_time_rel_ms == pytest.approx((e.transition_frame - 0.5) * PARAMS.frame_period_ms)


def test_classification_just_inside_bounds_is_single():
    assert _on_edge_case(0.0, 0.1 + 1e-6).edge_class == "single"
    assert _on_edge_case(0.0, 0.9 - 1e-6).edge_class == "single"


def test_low_contrast_records_value():
    e = _on_edge_case(0.0, 0.15, high=0.2)
    assert e.contrast == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 1.3 TTL edges and pairing
# ---------------------------------------------------------------------------


def test_ttl_edges_times_polarity_and_nan():
    t = np.arange(8.0)
    times, pol = ttl_edges(np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=float), t)
    assert list(times) == [2.0, 4.0, 6.0] and list(pol) == [ON_EDGE, OFF_EDGE, ON_EDGE]
    times, pol = ttl_edges(np.array([0, np.nan, 1, 1, np.nan, 0, 0, 1]), t)
    assert list(times) == [7.0] and list(pol) == [ON_EDGE]
    with pytest.raises(ValueError):
        ttl_edges(np.array([0.0, 0.5, 1.0]), np.arange(3.0))


def test_pair_edges_nearest_same_polarity_and_window():
    ttl_t, ttl_p = np.array([100.0, 1000.0, 2000.0]), np.array([1, -1, 1])
    led_t, led_p = np.array([90.0, 1010.0, 1030.0, 2100.5]), np.array([1, 1, -1, 1])
    pairs = pair_edges(ttl_t, ttl_p, led_t, led_p, 100.0)
    assert [(p.ttl_index, p.led_index) for p in pairs] == [(0, 0), (1, 2)]
    assert pairs[1].distance_ms == pytest.approx(-30.0)
    # window is inclusive
    assert len(pair_edges(np.array([0.0]), np.array([1]), np.array([100.0]), np.array([1]), 100.0)) == 1


def test_pair_edges_no_led_edge_used_twice():
    pairs = pair_edges(np.array([100.0, 115.0]), np.array([1, 1]), np.array([110.0]), np.array([1]), 100.0)
    assert [(p.ttl_index, p.led_index) for p in pairs] == [(1, 0)]


def test_fit_block_offset_repairs_from_coarse_error(block):
    out = _run_block(block["x"], block["led_on"], block["ttl"], block["time_ms"], block["a"] - 80.0)
    assert abs(out["fit"].offset_ms - block["a"]) < 0.5
    assert len({p.led_index for p in out["pairs"]}) == len(out["pairs"])


# ---------------------------------------------------------------------------
# 1.4 Fit and acceptance
# ---------------------------------------------------------------------------

_T = np.array([1000.0, 2000.0, 3000.0, 4000.0])
_POL = np.array([1, -1, -1, 1])
_Z = np.array([1.0, -1.0, -1.0, 1.0])  # zero mean, uncorrelated with time


def _fit_with_sd(target_sd, a=50.0):
    led_rel = _T - a
    eps = _Z * target_sd / np.std(_Z, ddof=1)
    return fit_offset(_T + eps, led_rel, _POL, PARAMS)


def test_fit_offset_mean_and_polarity_means():
    fit = _fit_with_sd(2.0)
    assert fit.offset_ms == pytest.approx(50.0)
    assert fit.residual_sd_ms == pytest.approx(2.0)
    d = 2.0 / np.std(_Z, ddof=1)
    assert fit.on_residual_mean_ms == pytest.approx(d) and fit.off_residual_mean_ms == pytest.approx(-d)
    assert fit.on_minus_off_ms == pytest.approx(2 * d)
    assert fit.residual_slope_ms_per_s == pytest.approx(0.0, abs=0.01)
    assert (fit.n_edges, fit.n_on, fit.n_off) == (4, 2, 2)


def test_no_usable_edge_fails():
    fit = fit_offset(np.array([]), np.array([]), np.array([], dtype=int), PARAMS)
    assert fit.n_edges == 0 and np.isnan(fit.offset_ms)
    acc = evaluate_acceptance(fit, PARAMS)
    assert acc.failed and "usable edges 0" in acc.failures[0]


def test_acceptance_sd_thresholds():
    assert evaluate_acceptance(_fit_with_sd(1.0), PARAMS).status == "pass"
    warn = evaluate_acceptance(_fit_with_sd(6.0), PARAMS)
    assert warn.status == "warn" and not warn.failures
    assert evaluate_acceptance(_fit_with_sd(PARAMS.warn_residual_sd_ms + 0.01), PARAMS).status == "warn"
    assert evaluate_acceptance(_fit_with_sd(9.0), PARAMS).failed
    assert evaluate_acceptance(_fit_with_sd(PARAMS.max_residual_sd_ms + 0.01), PARAMS).failed


def test_acceptance_thresholds_come_from_params():
    strict = replace(PARAMS, warn_residual_sd_ms=0.5, max_residual_sd_ms=1.5, min_usable_edges=5)
    acc = evaluate_acceptance(_fit_with_sd(2.0), strict)
    assert acc.failed and len(acc.failures) == 2


def test_single_edge_passes_with_warning():
    fit = fit_offset(np.array([500.0]), np.array([400.0]), np.array([1]), PARAMS)
    assert fit.offset_ms == pytest.approx(100.0) and np.isnan(fit.residual_sd_ms)
    acc = evaluate_acceptance(fit, PARAMS)
    assert acc.status == "warn" and not acc.failures


def test_residual_slope_and_drift_warning():
    t = np.arange(1, 21) * 30000.0  # 20 edges over 10 min
    drift = 0.4 * t / 1000.0  # 0.4 ms/s
    jitter = np.tile([0.3, -0.3], 10)
    fit = fit_offset(t + drift + jitter, t, np.tile([1, -1], 10), PARAMS)
    assert fit.residual_slope_ms_per_s == pytest.approx(0.4, rel=0.05)
    assert fit.residual_slope_se_ms_per_s > 0
    acc = evaluate_acceptance(fit, PARAMS)
    assert any("slope" in w for w in acc.warnings)


def test_params_validation():
    with pytest.raises(ValueError):
        replace(PARAMS, lit_fraction_bounds=(0.9, 0.1))
    with pytest.raises(ValueError):
        replace(PARAMS, warn_residual_sd_ms=9.0)
    with pytest.raises(ValueError):
        replace(PARAMS, lit_fraction_exponent=0.0)


# ---------------------------------------------------------------------------
# Conduction lag
# ---------------------------------------------------------------------------


def test_conduction_lag_rounds_to_nearest_sample():
    assert conduction_lag_samples(0.0126, 1000) == 13
    assert int(1000 * 0.0126) == 12


# ---------------------------------------------------------------------------
# Coarse placement helpers
# ---------------------------------------------------------------------------


def test_led_state_on_sample_grid_holds_each_frame_from_its_first_row():
    grid = led_state_on_sample_grid(np.array([0, 1, 1, 0]), frame_period_ms=2.5, sample_period_ms=1.0)
    # first rows round(k*2.5) = 0, 2, 5, 8 (banker's rounding of 2.5 and 7.5); 10 rows in total
    assert grid.tolist() == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]


def test_led_state_on_sample_grid_rejects_non_binary_state():
    with pytest.raises(ValueError):
        led_state_on_sample_grid(np.array([0, 2, 1]), 33.3, 1.0)


def test_coarse_offset_from_lag_places_frame_zero_mid_exposure():
    assert coarse_offset_from_lag(0, 0.0, 1.0, 33.3457) == pytest.approx(16.67285)
    # positive lag: grid row r matches nerve sample r - lag, so frame 0 is earlier
    assert coarse_offset_from_lag(40, 5.0, 1.0, 30.0) == pytest.approx(5.0 - 40.0 + 15.0)


def test_coarse_offset_from_correlation_lag_is_within_half_a_frame(block):
    grid = led_state_on_sample_grid(block["led_on"], PARAMS.frame_period_ms, 1.0)
    ttl = block["ttl"]
    g, t = grid - grid.mean(), ttl - ttl.mean()
    corr = signal.correlate(g, t, mode="full", method="fft")
    lag = int(signal.correlation_lags(g.size, t.size, mode="full")[np.argmax(corr)])
    coarse = coarse_offset_from_lag(lag, block["time_ms"][0], 1.0, PARAMS.frame_period_ms)
    assert abs(coarse - block["a"]) < PARAMS.frame_period_ms / 2


# ---------------------------------------------------------------------------
# Merged output layout: frames on nerve rows, conduction shift
# ---------------------------------------------------------------------------


def test_nearest_sample_rows_rounds_on_a_regular_grid_and_flags_outside():
    grid = np.arange(0.0, 10.0)  # samples at 0..9 ms
    rows = nearest_sample_rows(np.array([-0.5, -0.6, 0.4, 3.5, 3.51, 9.5, 9.6]), grid)
    # ties go to the earlier sample; more than half a sample outside gives -1
    assert rows.tolist() == [0, -1, 0, 3, 4, 9, -1]


def test_nearest_sample_rows_uses_the_actual_sample_times():
    jittered = np.array([0.0, 1.016, 2.005, 3.021])
    assert nearest_sample_rows(np.array([1.5, 1.52, 2.6]), jittered).tolist() == [1, 2, 3]


def test_nearest_sample_rows_rejects_non_increasing_samples():
    with pytest.raises(ValueError):
        nearest_sample_rows(np.array([1.0]), np.array([0.0, 1.0, 1.0]))


def test_place_frames_on_sample_rows_puts_frame_k_on_round_a_plus_k_p():
    grid = np.arange(0.0, 2000.0)
    a, period, n = 12.3, PARAMS.frame_period_ms, 50
    placement = place_frames_on_sample_rows(n, a, period, grid)
    expected = np.round(a + np.arange(n) * period).astype(int)
    assert placement.frame_rows.tolist() == expected.tolist()
    assert placement.first_row == expected[0]
    assert placement.stop_row == round(a + n * period)  # slot after the last frame, exclusive
    assert placement.n_frames_outside == 0


def test_place_frames_on_sample_rows_drops_frames_before_the_first_sample():
    grid = np.arange(0.0, 500.0)
    placement = place_frames_on_sample_rows(10, -50.0, 20.0, grid)
    # frames at -50, -30, -10 lie before the samples: dropped, never padded
    assert placement.frame_rows[:3].tolist() == [-1, -1, -1]
    assert placement.first_row == 10 and placement.n_frames_outside == 3


def test_place_frames_on_sample_rows_ends_at_the_last_sample():
    grid = np.arange(0.0, 100.0)
    placement = place_frames_on_sample_rows(6, 5.0, 20.0, grid)  # frame 5 at 105 ms: outside
    assert placement.frame_rows.tolist() == [5, 25, 45, 65, 85, -1]
    assert placement.stop_row == grid.size


def test_place_frames_on_sample_rows_raises_without_any_frame_inside():
    with pytest.raises(ValueError, match="no frame"):
        place_frames_on_sample_rows(3, 1000.0, 20.0, np.arange(0.0, 100.0))


def test_place_frames_on_sample_rows_raises_on_two_frames_per_row():
    with pytest.raises(ValueError, match="same sample row"):
        place_frames_on_sample_rows(3, 0.0, 0.4, np.arange(0.0, 100.0))


def test_advance_by_samples_matches_the_conduction_step_shift():
    import pandas as pd

    values = np.array([0, 1, 0, 0, 1, 1, 0])
    for n in (0, 2, 7, 9):
        expected = pd.Series(values).shift(-n, fill_value=0).to_numpy()
        assert advance_by_samples(values, n, 0).tolist() == expected.tolist()


def test_advance_by_samples_rejects_a_negative_shift():
    with pytest.raises(ValueError):
        advance_by_samples(np.zeros(3), -1, 0)


# ---------------------------------------------------------------------------
# Frame-boundary fallback
# ---------------------------------------------------------------------------


def _gap_block(a, pulses_frames, n_frames):
    """Block whose LED switches all fall at the midpoint of the gap between exposures.

    ``pulses_frames`` lists (first lit frame, first unlit frame); the LED edge is
    the boundary between frames j-1 and j, ``a + (j - 0.5) * P``. TTL on integer ms.
    """
    period = PARAMS.frame_period_ms
    edges = np.array([a + (j - 0.5) * period for pair in pulses_frames for j in pair])
    x, led_on, ttl, time_ms = _simulate_block(a, period, PARAMS.exposure_ms, n_frames, edges)
    return x, led_on, ttl, time_ms


def _place(x, led_on, ttl, time_ms, coarse, params=PARAMS):
    off, on = robust_levels(x, led_on)
    r = normalise_led(x, off, on)
    glitches = list_glitch_frames(r, params.glitch_factor)
    edges = classify_transitions(r, led_on, glitches, params)
    tt, tp = ttl_edges(ttl, time_ms)
    return edges, fit_block_placement(edges, tt, tp, coarse, params, glitches, r[glitches]), (tt, tp, r, glitches)


# Long pulses (>= 3 stable frames each side) and, first, a burst of 2-frame pulses.
_BURST = [(30, 32), (34, 36), (38, 40)]
_LONG = [(80, 140), (190, 260), (300, 360), (420, 500)]


def test_gap_midpoint_is_mean_of_gap_bounds_and_follows_the_exposure_model():
    j = 57
    period = PARAMS.frame_period_ms
    assert frame_gap_midpoint_ms(j, PARAMS) == pytest.approx((j - 0.5) * period)
    shorter = replace(PARAMS, exposure_ms=20.0)
    gap_start, gap_end = (j - 1) * period + 10.0, j * period - 10.0
    assert frame_gap_midpoint_ms(j, shorter) == pytest.approx(0.5 * (gap_start + gap_end))
    # Half the gap plus the exposure share of the lowest accepted lit fraction.
    expected = 0.5 * (period - 28.4) + 28.4 * 0.1**1.595
    assert boundary_edge_uncertainty_ms(PARAMS) == pytest.approx(expected)
    assert 3.0 < boundary_edge_uncertainty_ms(PARAMS) < 4.0


def test_params_refuse_an_exposure_that_leaves_no_gap():
    with pytest.raises(ValueError):
        replace(PARAMS, exposure_ms=PARAMS.frame_period_ms)
    with pytest.raises(ValueError):
        replace(PARAMS, boundary_min_stable_frames=0)


def test_fallback_runs_without_subframe_edges_and_recovers_the_offset():
    a = 210.0
    x, led_on, ttl, time_ms = _gap_block(a, _LONG, 560)
    edges, placement, _ = _place(x, led_on, ttl, time_ms, a + 25.0)
    assert all(e.edge_class == "none" for e in edges)
    assert placement.edge_source == EDGE_SOURCE_BOUNDARY
    assert placement.n_subframe_edges == 0 and placement.n_boundary_edges == 2 * len(_LONG)
    assert abs(placement.fit.offset_ms - a) < 1.0  # TTL sampled at 1 ms
    assert not evaluate_acceptance(placement.fit, PARAMS).failures


def test_fallback_can_be_switched_off():
    a = 210.0
    x, led_on, ttl, time_ms = _gap_block(a, _LONG, 560)
    off = replace(PARAMS, boundary_fallback=False)
    _, placement, _ = _place(x, led_on, ttl, time_ms, a, off)
    assert placement.edge_source == EDGE_SOURCE_SUBFRAME and placement.fit.n_edges == 0
    assert evaluate_acceptance(placement.fit, off).failed


def test_stable_frames_rule_drops_burst_edges_and_is_configurable():
    a = 210.0
    x, led_on, ttl, time_ms = _gap_block(a, _BURST + _LONG, 560)
    edges, placement, _ = _place(x, led_on, ttl, time_ms, a)
    burst = [e for e in edges if e.transition_frame <= 40]
    assert len(burst) == 6 and all(min(e.stable_frames_before, e.stable_frames_after) == 2 for e in burst)
    assert not any(boundary_eligible(e, PARAMS) for e in burst)
    assert placement.n_boundary_eligible == 2 * len(_LONG) == placement.n_boundary_edges
    loose = replace(PARAMS, boundary_min_stable_frames=2)
    classified = [e for e in burst if e.edge_class == "none"]
    assert classified and all(boundary_eligible(e, loose) for e in classified)
    _, placement_loose, _ = _place(x, led_on, ttl, time_ms, a, loose)
    assert placement_loose.n_boundary_edges > placement.n_boundary_edges


def test_block_with_subframe_edges_is_unchanged_by_the_fallback(block):
    out = _run_block(block["x"], block["led_on"], block["ttl"], block["time_ms"], block["a"] + 40.0)
    off, on = robust_levels(block["x"], block["led_on"])
    r = normalise_led(block["x"], off, on)
    glitches = list_glitch_frames(r, PARAMS.glitch_factor)
    tt, tp = ttl_edges(block["ttl"], block["time_ms"])
    placement = fit_block_placement(out["led_edges"], tt, tp, block["a"] + 40.0, PARAMS, glitches, r[glitches])
    assert placement.edge_source == EDGE_SOURCE_SUBFRAME and placement.n_boundary_edges == 0
    assert placement.fit == out["fit"] and placement.pairs == out["pairs"]
    # A raised trigger threshold above the edge count would let the fallback run, so
    # the default threshold (1) is what keeps passing blocks untouched.
    assert placement.n_subframe_edges >= PARAMS.boundary_fallback_below_subframe_edges
