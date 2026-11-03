"""One contact group ID per contact point, using the morph's ``cluster_points``.

There is one definition of a contact group: ``cluster_points``, imported and
never copied. Its own default parameters are not relied on; callers must give
both.

An ID is unique only within one frame and numbers follow the point order of the
cell, so it has no meaning across frames or against a reordered cell. These IDs
are not the morph's labels: the interpolation stage clusters other points, after
deduplication and snapping.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from postprocessing.contact_interpolation.surface_morph import (
    cluster_points,
    parse_contact_point_cells,
)


def label_frames(
    frame_indices: Sequence[int],
    contact_point_cells: Sequence[str],
    *,
    cluster_eps_mm: float,
    min_cluster_size: int,
) -> pd.DataFrame:
    """The ``frame_index, point_index, contact_group_id`` table of a block.

    One row per point of each cell, in cell order. A frame with no contact has
    no rows. Raises ``ValueError`` on malformed cells, on frame indices that do
    not strictly increase, and on any row count that differs from the cell's.
    """
    if not cluster_eps_mm > 0:
        raise ValueError(f"cluster_eps_mm must be positive, got {cluster_eps_mm!r}")
    if not min_cluster_size >= 1:
        raise ValueError(f"min_cluster_size must be at least 1, got {min_cluster_size!r}")

    frames = np.asarray(frame_indices, dtype=np.int64)
    if frames.ndim != 1 or len(frames) != len(contact_point_cells):
        raise ValueError(f"{frames.shape} frame indices for {len(contact_point_cells)} cell(s)")
    if len(frames) > 1 and not np.all(np.diff(frames) > 0):
        raise ValueError("frame_index must strictly increase within a block")

    coords, offsets = parse_contact_point_cells(
        contact_point_cells, labels=[f"frame {frame}" for frame in frames]
    )
    point_counts = np.diff(offsets)
    group_ids = np.empty(len(coords), dtype=np.int32)
    for position in np.flatnonzero(point_counts):
        start, stop = offsets[position], offsets[position + 1]
        labels = cluster_points(coords[start:stop], cluster_eps_mm, min_cluster_size)
        if len(labels) != stop - start:
            raise ValueError(
                f"frame {frames[position]}: {len(labels)} label(s) for {stop - start} point(s)"
            )
        group_ids[start:stop] = labels

    point_indices = [np.arange(count, dtype=np.int32) for count in point_counts]
    return pd.DataFrame({
        "frame_index": np.repeat(frames, point_counts).astype(np.int32),
        "point_index": np.concatenate(point_indices) if point_indices else np.empty(0, dtype=np.int32),
        "contact_group_id": group_ids,
    })
