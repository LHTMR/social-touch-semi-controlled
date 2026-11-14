"""Find and read one block's stored outputs for the old-versus-new depth viewer.

Read only: nothing here writes.  The files are those of the
``compute_somatosensory_characteristics`` stage, in
``<kinect root>/<session>/block-order-NN/kinematics_analysis``.  The per-vertex new
depth stops there (it does not reach the merged stages), so this is the one stage
holding both depths per vertex.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import open3d as o3d
import pandas as pd
import pyarrow.parquet as pq

from preprocessing.forearm_extraction import (
    ForearmCatalog,
    ForearmFrameParametersFileHandler,
    get_forearms_with_fallback,
)
from preprocessing.motion_analysis.hand_tracking.data_access.hand_metadata_filehandler import (
    HandMetadataFileHandler,
)
from preprocessing.motion_analysis.hand_tracking.models.hand_motion_manager import (
    HandMotionManager,
)

from ..model.contact_depth_comparison import (
    FIELD_COLUMNS,
    FRAME_COLUMNS,
    INSTRUCTION_COLUMNS,
    ComparisonBlock,
)
from .contact_depth_field_io import DEPTH_ALONG_NORMAL_COLUMN, read_contact_depth_field

__all__ = ["BlockFiles", "block_files", "list_blocks", "list_sessions", "load_block", "resolve_session"]

_BLOCK_DIR = re.compile(r"^block-order-(\d+)$")
_CSV_SUFFIX = "_contact_and_kinematic_data.csv"
_FIELD_SUFFIX = "_contact_depth_field.parquet"


@dataclass(frozen=True)
class BlockFiles:
    """The stored files of one block.  Paths only."""

    session_dir: Path
    block: int
    kinematic_csv: Path
    field_parquet: Path
    hand_motion: Path
    hand_metadata: Path
    forearm_metadata: Path
    forearm_dir: Path
    video_filename: str
    trial_ids: Path
    instructions: Path


def _one(directory: Path, suffix: str) -> Path:
    found = [p for p in directory.iterdir() if p.name.endswith(suffix)]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one '*{suffix}' in {directory}, found {[p.name for p in found]}.")
    return found[0]


def _has_new_depth(session_dir: Path) -> bool:
    """Whether a session's first block with a sidecar holds the per-vertex new depth."""
    for block in sorted(session_dir.glob("block-order-*/kinematics_analysis")):
        for path in block.iterdir():
            if path.name.endswith(_FIELD_SUFFIX):
                return DEPTH_ALONG_NORMAL_COLUMN in pq.read_schema(path).names
    return False


def list_sessions(kinect_root: Path) -> List[Path]:
    """Return the session folders holding the new depth, in name order.

    Raises:
        FileNotFoundError: If there are none.
    """
    if not kinect_root.is_dir():
        raise FileNotFoundError(f"The kinect data root does not exist: {kinect_root}")
    sessions = [p for p in sorted(kinect_root.iterdir()) if p.is_dir() and _has_new_depth(p)]
    if not sessions:
        raise FileNotFoundError(f"No session in {kinect_root} holds {DEPTH_ALONG_NORMAL_COLUMN!r}.")
    return sessions


def resolve_session(sessions: List[Path], name: str) -> Path:
    """Return the session whose folder name is ``name`` or ends in ``_name``.

    Raises:
        ValueError: Unless exactly one matches.
    """
    found = [p for p in sessions if p.name == name or p.name.endswith("_" + name)]
    if len(found) != 1:
        raise ValueError(f"Session {name!r} matches {[p.name for p in found]}; have {[p.name for p in sessions]}.")
    return found[0]


def list_blocks(session_dir: Path) -> List[int]:
    """Return the block numbers with a per-vertex sidecar, ascending.

    Raises:
        FileNotFoundError: If there are none.
    """
    blocks = []
    for path in sorted(session_dir.iterdir()):
        match = _BLOCK_DIR.match(path.name)
        analysis = path / "kinematics_analysis"
        # Some block folders hold only earlier stages (e.g. handstickers); those aren't viewable blocks.
        if match and analysis.is_dir() and any(p.name.endswith(_FIELD_SUFFIX) for p in analysis.iterdir()):
            blocks.append(int(match.group(1)))
    if not blocks:
        raise FileNotFoundError(f"No block in {session_dir} has a depth sidecar.")
    return blocks


def block_files(session_dir: Path, block: int) -> BlockFiles:
    """Resolve one block's files.

    Raises:
        FileNotFoundError: If a file is missing or not unique.
    """
    directory = session_dir / f"block-order-{block:02d}" / "kinematics_analysis"
    if not directory.is_dir():
        raise FileNotFoundError(f"Block folder not found: {directory}")
    csv = _one(directory, _CSV_SUFFIX)
    segmentation = directory.parent / "temporal_segmentation"
    if not segmentation.is_dir():
        raise FileNotFoundError(f"This block has no instruction data, as {segmentation} does not exist.")
    forearm_dir = session_dir / "forearm_pointclouds"
    forearm_metadata = forearm_dir / f"{session_dir.name}_arm_roi_metadata.json"
    if not forearm_metadata.is_file():
        raise FileNotFoundError(f"Forearm metadata not found: {forearm_metadata}")
    return BlockFiles(
        session_dir=session_dir,
        block=block,
        kinematic_csv=csv,
        field_parquet=_one(directory, _FIELD_SUFFIX),
        hand_motion=_one(directory, "_handmodel_motion.npz"),
        hand_metadata=_one(directory, "_handmodel_metadata.json"),
        forearm_metadata=forearm_metadata,
        forearm_dir=forearm_dir,
        video_filename=csv.name[: -len(_CSV_SUFFIX)] + ".mp4",
        trial_ids=_one(segmentation, "_trial-ids.csv"),
        instructions=_one(segmentation, "_trial-ids_with-stimuli-data_frame-aligned.csv"),
    )


def load_block(files: BlockFiles) -> ComparisonBlock:
    """Read one block, with the same hand and scans the stage measured.

    Raises:
        FileNotFoundError: If a file is missing or no forearm scan applies.
        StoredDepthMismatch: If the stored values disagree with each other.
    """
    rows = pd.read_csv(files.kinematic_csv, usecols=list(FRAME_COLUMNS), keep_default_na=True)
    field, _ = read_contact_depth_field(files.field_parquet, include_depth_along_normal=True)
    field = field[list(FIELD_COLUMNS)]
    # As text, so that values print as stored.  Row order is frame order in both files.
    trials = pd.read_csv(files.trial_ids, dtype=str)
    stimuli = pd.read_csv(files.instructions, dtype=str)
    if len(trials) != len(stimuli):
        raise ValueError(f"{files.trial_ids.name} has {len(trials)} rows, {files.instructions.name} {len(stimuli)}.")
    missing = [c for c in INSTRUCTION_COLUMNS if c not in stimuli.columns]
    if missing:
        raise ValueError(f"{files.instructions.name} has no column(s) {missing}.")
    instructions = pd.concat([trials, stimuli[list(INSTRUCTION_COLUMNS)]], axis=1)

    motion = HandMotionManager(fps=30.0)
    motion.load(str(files.hand_motion))
    if len(motion) != len(rows):
        raise ValueError(
            f"{files.hand_motion.name} holds {len(motion)} frames and "
            f"{files.kinematic_csv.name} {len(rows)}: not the same run."
        )
    metadata = HandMetadataFileHandler.load(files.hand_metadata)
    if metadata is None:
        raise FileNotFoundError(f"Could not read hand metadata: {files.hand_metadata}")
    excluded = metadata.excluded_vertex_ids

    def hand_mesh(frame_index: int) -> o3d.geometry.TriangleMesh:
        # Same order as the stage: the world-space mesh, then vertex removal.
        mesh = motion[frame_index]
        if excluded:
            mesh.remove_vertices_by_index(excluded)
        return mesh

    parameters = ForearmFrameParametersFileHandler.load(files.forearm_metadata)
    catalog = ForearmCatalog(parameters, files.forearm_dir)
    forearms: Dict[int, o3d.geometry.TriangleMesh] = get_forearms_with_fallback(
        catalog, files.video_filename, use_mesh=True
    )
    if not forearms:
        raise FileNotFoundError(f"No forearm scan applies to {files.video_filename}.")

    label = f"{files.session_dir.name}, block {files.block}"
    return ComparisonBlock(rows, field, forearms, hand_mesh, instructions=instructions, label=label)
