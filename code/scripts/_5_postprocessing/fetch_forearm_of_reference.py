"""Postprocessing step 0: Fetch the forearm-of-reference PLY into a canonical location.

Resolves the session's forearm-of-reference PLY from the forearm ROI metadata
and copies it to ``forearm_source/{session_id}_forearm.ply`` under the pipeline
output directory.

This makes the forearm a first-class, explicitly-tracked artifact that flows
through every subsequent pipeline stage.

The selection rule
------------------
The forearm ROI metadata ``{session_id}_arm_roi_metadata.json`` is the source
of truth for which forearm snapshots the session has. Preprocessing computes
the contact points against exactly those snapshots (``ForearmCatalog`` loads
``{output_stem}_with_normals.ply`` / ``{output_stem}_mesh.obj`` per metadata
entry), so the postprocessing reference must come from the same entries:

* **One snapshot** -> ``{output_stem}_with_normals.ply`` of that entry (the file
  ``register_session_forearms`` would have used; registration is a no-op for a
  single snapshot and writes no unified PLY).
* **Two or more snapshots** -> ``{session_id}_unified_registered.ply``, which
  ``register_session_forearms`` builds from those entries' ``_with_normals.ply``
  files. Its ``_registration_transforms.json`` must list exactly the metadata's
  snapshots.

Anything else -- no metadata, an empty metadata list, a missing file, a unified
PLY next to a single-snapshot metadata, transforms keyed on other snapshots, or
a PLY older than the metadata it derives from -- raises. There is deliberately
no "any ``*.ply`` in the directory" fallback: one silently picked a stale
pre-annotation snapshot for 2022-06-22_ST18-01 (see
docs/changelogs/fix-stale-forearm-reference.md).
"""
import filecmp
import json
import logging
import shutil
from pathlib import Path
from typing import List

from utils.should_process_task import clean_task_outputs
from primary_processing import KinectConfig
from preprocessing.forearm_extraction.data_access.forearm_frame_parameters_filehandler import (
    ForearmFrameParametersFileHandler,
)
from preprocessing.forearm_extraction.models.forearm_parameters import ForearmParameters

logger = logging.getLogger(__name__)


def forearm_metadata_path(forearm_dir: Path, session_id: str) -> Path:
    """Return the forearm ROI metadata path of *session_id* in *forearm_dir*."""
    return forearm_dir / f"{session_id}_arm_roi_metadata.json"


def unified_registered_ply_path(forearm_dir: Path, session_id: str) -> Path:
    """Return the path ``register_session_forearms`` writes the unified cloud to."""
    return forearm_dir / f"{session_id}_unified_registered.ply"


def registration_transforms_path(forearm_dir: Path, session_id: str) -> Path:
    """Return the path ``register_session_forearms`` writes the transforms to."""
    return forearm_dir / f"{session_id}_registration_transforms.json"


def snapshot_key(params: ForearmParameters) -> str:
    """Return the ``"<video_stem>:<representative_frame_id>"`` key registration uses."""
    return f"{Path(params.video_filename).stem}:{params.representative_frame_id}"


def snapshot_ply_path(forearm_dir: Path, params: ForearmParameters) -> Path:
    """Return the ``_with_normals.ply`` of one snapshot (registration's input)."""
    stem = params.build_output_stem(Path(params.video_filename).stem)
    return forearm_dir / f"{stem}_with_normals.ply"


def _session_identity(session_configs: List[KinectConfig]) -> tuple:
    """Return ``(session_id, forearm_dir)``, proven identical across all blocks."""
    if not session_configs:
        raise ValueError("fetch_forearm_of_reference received no session configs.")
    identities = {
        (config.session_id, Path(config.session_processed_output_dir))
        for config in session_configs
    }
    if len(identities) != 1:
        raise ValueError(
            "Session configs disagree on session_id / session_processed_output_dir: "
            f"{sorted(map(str, identities))}. One forearm of reference is resolved "
            "per session, so every block config must name the same session."
        )
    session_id, processed_dir = identities.pop()
    return session_id, processed_dir / "forearm_pointclouds"


def _describe_directory(forearm_dir: Path) -> str:
    plies = sorted(p.name for p in forearm_dir.glob("*.ply")) if forearm_dir.is_dir() else []
    return f"directory {forearm_dir} contains PLY candidates {plies}"


def _require_not_older_than_metadata(
    ply: Path, metadata: Path, session_id: str
) -> None:
    """Raise if *ply* predates the metadata it is derived from (stale reference)."""
    if ply.stat().st_mtime < metadata.stat().st_mtime:
        raise ValueError(
            f"[{session_id}] Stale forearm reference: {ply.name} is older than "
            f"the forearm ROI metadata {metadata.name} it is derived from, so it "
            "was produced from a previous annotation. Re-run the forearm "
            "preprocessing (extraction / registration) for this session."
        )


def _find_forearm_ply(session_configs: List[KinectConfig]) -> Path:
    """Return the forearm-of-reference PLY the current ROI metadata designates.

    Args:
        session_configs: KinectConfig objects for the session (one per block).

    Returns:
        Path to the resolved forearm PLY in ``forearm_pointclouds/``.

    Raises:
        FileNotFoundError: If the metadata or the designated PLY is missing.
        ValueError: If the metadata is unreadable or empty, or the on-disk
            registration artifacts disagree with it (ambiguous or stale
            reference).
    """
    session_id, forearm_dir = _session_identity(session_configs)
    metadata_path = forearm_metadata_path(forearm_dir, session_id)
    unified = unified_registered_ply_path(forearm_dir, session_id)
    transforms = registration_transforms_path(forearm_dir, session_id)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"[{session_id}] Forearm ROI metadata not found: {metadata_path}. It is "
            "the source of truth for the session's forearm snapshots; without it "
            f"the reference forearm cannot be chosen ({_describe_directory(forearm_dir)})."
        )
    params_list = ForearmFrameParametersFileHandler.load(metadata_path)
    if params_list is None:
        raise ValueError(f"[{session_id}] Forearm ROI metadata is unreadable: {metadata_path}.")
    if not params_list:
        raise ValueError(
            f"[{session_id}] Forearm ROI metadata {metadata_path} lists no snapshot."
        )

    keys = [snapshot_key(params) for params in params_list]
    if len(set(keys)) != len(keys):
        raise ValueError(
            f"[{session_id}] Forearm ROI metadata {metadata_path} lists duplicate "
            f"snapshots: {keys}."
        )

    if len(params_list) == 1:
        expected = snapshot_ply_path(forearm_dir, params_list[0])
        stale_registration = [p.name for p in (unified, transforms) if p.exists()]
        if stale_registration:
            raise ValueError(
                f"[{session_id}] Ambiguous forearm reference: the metadata "
                f"{metadata_path.name} lists one snapshot ({keys[0]}), which "
                f"designates {expected.name}, but registration artifacts "
                f"{stale_registration} also exist; registration writes none for a "
                "single snapshot, so they come from a previous annotation. Remove "
                "them or re-run registration."
            )
        if not expected.exists():
            raise FileNotFoundError(
                f"[{session_id}] The metadata {metadata_path.name} lists one snapshot "
                f"({keys[0]}), whose reference PLY {expected.name} does not exist; "
                f"{_describe_directory(forearm_dir)}. Re-run forearm preprocessing."
            )
        _require_not_older_than_metadata(expected, metadata_path, session_id)
        return expected

    if not unified.exists() or not transforms.exists():
        raise FileNotFoundError(
            f"[{session_id}] The metadata {metadata_path.name} lists {len(keys)} "
            f"snapshots {keys}, so the reference is {unified.name} with "
            f"{transforms.name}, but at least one is missing; "
            f"{_describe_directory(forearm_dir)}. Run register_forearms."
        )
    with transforms.open("r", encoding="utf-8") as handle:
        registered_keys = set(json.load(handle)["transforms"])
    if registered_keys != set(keys):
        raise ValueError(
            f"[{session_id}] Stale forearm reference: {transforms.name} registers "
            f"snapshots {sorted(registered_keys)} but the metadata "
            f"{metadata_path.name} lists {sorted(keys)}. Re-run register_forearms."
        )
    _require_not_older_than_metadata(unified, metadata_path, session_id)
    return unified


def fetch_forearm_of_reference(
    session_configs: List[KinectConfig],
    output_dir: Path,
    *,
    force_processing: bool = False,
) -> Path:
    """Resolve and copy the session forearm PLY into ``forearm_source/``.

    Locates the forearm-of-reference PLY designated by the session's forearm
    ROI metadata (see the module docstring for the rule) and copies it to
    ``{output_dir}/{session_id}_forearm.ply``.

    Args:
        session_configs: KinectConfig objects for the session (one per block).
        output_dir: Destination directory (``forearm_source/``).
        force_processing: Re-copy even if the staged PLY already matches.

    Returns:
        Path to the copied forearm PLY in *output_dir*.

    Raises:
        FileNotFoundError, ValueError: If the reference cannot be determined
            unambiguously from the metadata, or (without *force_processing*)
            if the already-staged PLY is not byte-identical to it (fail-fast).
    """
    session_id = session_configs[0].session_id
    source_ply = _find_forearm_ply(session_configs)
    dest_ply = output_dir / f"{session_id}_forearm.ply"

    if not force_processing and dest_ply.exists():
        if filecmp.cmp(source_ply, dest_ply, shallow=False):
            logger.info("[%s] Forearm source up-to-date. Skipping.", session_id)
            return dest_ply
        # Content, not timestamps: a reference that changed to an *older* file
        # would look up to date by mtime. A staged forearm that is not the
        # designated one means every later output was built on another forearm.
        raise ValueError(
            f"[{session_id}] Stale staged forearm: {dest_ply} differs from the "
            f"designated reference {source_ply}. Every downstream postprocessing "
            "output was built on the staged one. Re-run with force_processing: "
            "true on fetch_forearm_of_reference and every task after it."
        )
    clean_task_outputs(dest_ply)
    output_dir.mkdir(parents=True, exist_ok=True)

    # A fresh mtime (not copy2's preserved one): the staged file is a new
    # input for the mtime-driven downstream stages and must look newer than
    # their outputs.
    shutil.copyfile(source_ply, dest_ply)
    logger.info(
        "[%s] Fetched forearm PLY: %s → %s",
        session_id,
        source_ply.name,
        dest_ply,
    )
    return dest_ply
