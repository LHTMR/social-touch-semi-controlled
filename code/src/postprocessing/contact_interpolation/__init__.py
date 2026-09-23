"""Geodesic contact-point interpolation across kinect -> neural merge gaps.

Algorithm by Haonan (imported with history, see README.md); hardened for this
pipeline's fail-fast rules. Only the numpy/pandas/scipy modules are exported
here, so importing the package does not pull in OpenCV (``review_video``).
"""
from .interpolate_contact_points import (
    MeasuredDepths,
    VertexDepths,
    align_measured_depths,
    interpolate_between,
    interpolate_contact_column,
    parse_depth_cells,
    read_measured_depths,
    read_parquet_metadata,
    serialize_depths,
)
from .interpolate_depth_field import (
    interpolate_depth_table,
    load_depth_field,
    read_interpolated_depth_field,
    write_interpolated_depth_field,
)
from .interpolation_rules import (
    GAP_REASONS,
    GapReasonCounts,
    aggregate_by_key,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    check_vertex_ids_in_range,
    classify_gaps,
    clip_anchors_to_nerve_span,
)
from .surface_morph import (
    GeodesicCache,
    MorphPaths,
    SurfaceModel,
    build_surface_model,
    detect_contact_mode,
    load_forearm_colours,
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
    "MeasuredDepths",
    "MorphPaths",
    "SurfaceModel",
    "VertexDepths",
    "aggregate_by_key",
    "align_measured_depths",
    "anchor_rows_from_frame_index",
    "build_surface_model",
    "check_reference_vertex_count",
    "check_vertex_ids_in_range",
    "classify_gaps",
    "clip_anchors_to_nerve_span",
    "detect_contact_mode",
    "interpolate_between",
    "interpolate_contact_column",
    "interpolate_depth_table",
    "load_depth_field",
    "load_forearm_colours",
    "load_forearm_vertices",
    "morph_paths",
    "parse_contact_point_cells",
    "parse_contact_points",
    "parse_depth_cells",
    "read_interpolated_depth_field",
    "read_measured_depths",
    "read_parquet_metadata",
    "serialize_contact_points",
    "serialize_depths",
    "write_interpolated_depth_field",
]
