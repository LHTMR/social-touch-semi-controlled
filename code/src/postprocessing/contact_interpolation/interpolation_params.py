"""The interpolation options of the contact morph, validated once at the DAG edge.

Both workflows that run the morph read the same eight options from their DAG
YAML: the review harness (``configs/contact_interpolation_review_dag.yaml``,
task ``interpolate_contacts``) and the canonical postprocessing stage
(``configs/postprocess_workflow_kinect_auto_dag.yaml``, task
``interpolate_contacts_on_forearm``). Every option is required; the code has no
defaults (Decision L of the plan).

This module knows the option names and their types. It must not know files,
sessions, the DAG handler or the algorithm.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Mapping

# The touch scopes (Decision 54) are defined once, with the rule that applies them.
from .interpolation_rules import TOUCH_SCOPES

CONTACT_MODES = ("auto", "single", "multi")


@dataclass(frozen=True)
class InterpolationParams:
    """Interpolation options; all come from a DAG YAML."""

    k_neighbours: int
    cluster_eps_mm: float
    min_cluster_size: int
    contact_mode: str
    precision_decimals: int
    max_surface_distance_mm: float
    geodesic_cache_sources: int
    touch_scope: str

    @classmethod
    def from_options(cls, options: Mapping, where: str) -> "InterpolationParams":
        """Build from a DAG ``options`` mapping holding exactly these keys.

        Args:
            options: The task's options without ``force_processing``.
            where: Names the options block in error messages
                (e.g. ``tasks.interpolate_contacts_on_forearm.options``).

        Raises:
            KeyError: if an option is missing or unknown.
            TypeError: if an option has the wrong type (a bool is not a number).
            ValueError: if a value is out of range, or ``contact_mode`` or
                ``touch_scope`` unknown.
        """
        names = [f.name for f in fields(cls)]
        missing = [name for name in names if name not in options or options[name] is None]
        if missing:
            raise KeyError(f"{where}: required option(s) {missing} missing")
        unknown = sorted(set(options) - set(names))
        if unknown:
            raise KeyError(f"{where}: unknown option(s) {unknown}; expected exactly {names}")

        def integer(name: str, minimum: int) -> int:
            value = options[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{where}.{name} must be an integer, got {value!r}")
            if value < minimum:
                raise ValueError(f"{where}.{name} must be >= {minimum}, got {value}")
            return int(value)

        def positive(name: str) -> float:
            value = options[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{where}.{name} must be a number, got {value!r}")
            if not float(value) > 0.0:
                raise ValueError(f"{where}.{name} must be > 0, got {value}")
            return float(value)

        mode = options["contact_mode"]
        if mode not in CONTACT_MODES:
            raise ValueError(f"{where}.contact_mode {mode!r} not in {CONTACT_MODES}")
        scope = options["touch_scope"]
        if scope not in TOUCH_SCOPES:
            raise ValueError(f"{where}.touch_scope {scope!r} not in {TOUCH_SCOPES}")
        return cls(
            k_neighbours=integer("k_neighbours", 1),
            cluster_eps_mm=positive("cluster_eps_mm"),
            min_cluster_size=integer("min_cluster_size", 1),
            contact_mode=str(mode),
            precision_decimals=integer("precision_decimals", 0),
            max_surface_distance_mm=positive("max_surface_distance_mm"),
            geodesic_cache_sources=integer("geodesic_cache_sources", 1),
            touch_scope=str(scope),
        )
