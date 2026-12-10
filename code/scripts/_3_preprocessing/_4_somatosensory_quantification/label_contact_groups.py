"""Task ``label_contact_groups``: store the contact group ID of each contact point.

Reads the kinematic CSV that ``compute_somatosensory_characteristics`` wrote,
and writes only ``<stem>_contact_group_ids.parquet``. The output is not an input
or output of any other task, so it can never make a later stage stale.
"""
import hashlib
import io
import subprocess
from functools import lru_cache
from pathlib import Path

import pandas as pd

from utils.should_process_task import should_process_task
from preprocessing.contact_groups.contact_group_ids_io import (
    build_metadata,
    write_contact_group_ids,
)
from preprocessing.contact_groups.labelling import label_frames


@lru_cache(maxsize=1)
def _code_commit() -> str:
    """The checked-out commit, read from git. Raises outside a git repository."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parent,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def label_contact_groups(
    contact_csv_path: Path,
    output_path: Path,
    *,
    cluster_eps_mm: float,
    min_cluster_size: int,
    force_processing: bool = False,
) -> Path:
    """Label one block, unless its output is newer than the CSV."""
    if not should_process_task(
        output_paths=output_path,
        input_paths=contact_csv_path,
        force=force_processing,
    ):
        print(f"✅ Output file '{output_path}' already exists. Use force_processing to overwrite.")
        return output_path

    # One read, so the hash always describes the bytes that were labelled.
    csv_bytes = Path(contact_csv_path).read_bytes()
    frame = pd.read_csv(
        io.BytesIO(csv_bytes),
        usecols=["frame_index", "contact_points"],
        dtype={"frame_index": "int64", "contact_points": str},
        keep_default_na=False,
    )
    if frame.empty:
        raise ValueError(f"{contact_csv_path}: no frames")

    table = label_frames(
        frame["frame_index"].to_numpy(),
        frame["contact_points"].tolist(),
        cluster_eps_mm=cluster_eps_mm,
        min_cluster_size=min_cluster_size,
    )
    metadata = build_metadata(
        source_csv=Path(contact_csv_path).name,
        source_sha256=hashlib.sha256(csv_bytes).hexdigest(),
        cluster_eps_mm=cluster_eps_mm,
        min_cluster_size=min_cluster_size,
        code_commit=_code_commit(),
    )
    write_contact_group_ids(table, metadata, output_path)
    return output_path
