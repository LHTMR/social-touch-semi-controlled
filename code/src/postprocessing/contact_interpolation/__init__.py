"""Geodesic contact-point interpolation across kinect -> neural merge gaps.

Algorithm by Haonan (imported with history, see README.md); hardened for this
pipeline's fail-fast rules. Only the numpy/pandas/scipy modules are exported
here, so importing the package pulls in neither OpenCV (``review_video``) nor
the unhardened ``interpolate_depth_field``.
"""
from .interpolate_contact_points import (
    GAP_REASONS,
    GapReasonCounts,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    interpolate_between,
    interpolate_contact_column,
    read_parquet_metadata,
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
    "anchor_rows_from_frame_index",
    "build_surface_model",
    "check_reference_vertex_count",
    "detect_contact_mode",
    "interpolate_between",
    "interpolate_contact_column",
    "load_forearm_vertices",
    "morph_paths",
    "parse_contact_point_cells",
    "parse_contact_points",
    "read_parquet_metadata",
    "serialize_contact_points",
]
