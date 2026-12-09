"""Symmetric-log scale of the shift slider (no Qt).

Slider position ``p`` in ``[-N, N]`` maps to the shift
``sign(p) * round(L * (exp(|p| / N * ln(1 + R / L)) - 1))`` ms: fine control
near 0 (about ``L`` ms wide linear-ish zone), coarse control towards the ends
(``+/-R``). 0 sits exactly at position 0. With ``N`` large enough the slope
stays below 1 ms per position up to ``exact_range_ms`` (``R`` for the default
configuration), so every integer shift up to it is reachable and ``position_of`` followed by ``shift_at`` returns the same integer.
The numeric field stays the exact value; the slider is only a view of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


MIN_EXACT_RANGE_MS = 10.0     # every integer ms from -10 to +10 must be reachable by dragging


@dataclass(frozen=True)
class SymLogScale:
    range_ms: float        # R: the slider spans +/- R ms
    linear_ms: float       # L: width of the near-linear zone around 0
    positions: int         # N: slider positions on each side of 0

    def __post_init__(self) -> None:
        if not (self.range_ms > 0 and self.linear_ms > 0 and self.positions > 0):
            raise ValueError("range_ms, linear_ms and positions must be positive")
        if self.exact_range_ms < MIN_EXACT_RANGE_MS:
            raise ValueError(f"slider scale too coarse: every integer ms is reachable only up to "
                             f"+/-{self.exact_range_ms:.0f} ms; raise slider_positions or lower slider_range_ms")

    @property
    def exact_range_ms(self) -> float:
        """Largest |shift| up to which the slope is below 1 ms per position (every integer reachable)."""
        return min(self.range_ms, self.positions / self._log_span - self.linear_ms)

    @property
    def _log_span(self) -> float:
        return math.log1p(self.range_ms / self.linear_ms)

    def shift_at(self, position: int) -> int:
        """Shift in whole ms at a slider position."""
        magnitude = self.linear_ms * math.expm1(abs(position) / self.positions * self._log_span)
        return int(math.copysign(round(magnitude), position))

    def position_of(self, shift_ms: int) -> int:
        """Slider position of a shift; shifts beyond +/-R pin at the end."""
        magnitude = math.log1p(abs(shift_ms) / self.linear_ms) / self._log_span * self.positions
        return int(math.copysign(min(round(magnitude), self.positions), shift_ms))

    def widened_to(self, shift_ms: int) -> "SymLogScale":
        """A scale whose range covers ``shift_ms`` (this one if it already does)."""
        if abs(shift_ms) <= self.range_ms:
            return self
        return SymLogScale(float(abs(shift_ms)), self.linear_ms, self.positions)
