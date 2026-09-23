"""Geodesic contact-point interpolation across kinect -> neural merge gaps.

Algorithm by Haonan (imported with history, see README.md); hardened for this
pipeline's fail-fast rules. Only the numpy/pandas/scipy modules are exported
here, so importing the package does not pull in OpenCV (``review_video``).
"""
from .interpolate_contact_points import (
    interpolate_between,
    interpolate_contact_column,
    read_parquet_metadata,
)
from .interpolate_depth_field import (
    aggregate_by_key,
    interpolate_depth_table,
    load_depth_field,
    read_interpolated_depth_field,
    write_interpolated_depth_field,
)
from .interpolation_rules import (
    GAP_REASONS,
    GapReasonCounts,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    check_vertex_ids_in_range,
    classify_gaps,
)
from .surface_morph import (
    GeodesicCache,
    MorphPaths,
    SurfaceModel,
    build_surface_model,
    detect_contact_mode,
    load_forearm_vertices,
    morph_paths,
    parse_contact_point_cells,
    parse_contact_points,
    serialize_contact_points,
)

__all__ = [
    "GAP_REASONS",
    "GapReasonCounts",
    "GeodesicCache",
    "MorphPaths",
    "SurfaceModel",
    "aggregate_by_key",
    "anchor_rows_from_frame_index",
    "build_surface_model",
    "check_reference_vertex_count",
    "check_vertex_ids_in_range",
    "classify_gaps",
    "detect_contact_mode",
    "interpolate_between",
    "interpolate_contact_column",
    "interpolate_depth_table",
    "load_depth_field",
    "load_forearm_vertices",
    "morph_paths",
    "parse_contact_point_cells",
    "parse_contact_points",
    "read_interpolated_depth_field",
    "read_parquet_metadata",
    "serialize_contact_points",
    "write_interpolated_depth_field",
]
