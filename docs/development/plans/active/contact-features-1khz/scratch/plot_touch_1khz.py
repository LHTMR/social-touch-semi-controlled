"""Plot one touch's 1 kHz contact features with the 30 Hz anchor values as markers (Phase 3).

Picks, in the given block, the validated touch (``in_valid_touch``) with the most
filled rows, unless ``--touch`` is given, and saves a 5-panel PNG.

    PYTHONPATH="<wt>/code/src" python plot_touch_1khz.py --session S --block 01 --out fig.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_ROOT = Path(r"F:/liu-onedrive-nospecial-carac/_Teams/Social touch Kinect MNG/02_data/semi-controlled")
SOURCES = ("contact_area", "contact_depth", "contact_location_x", "contact_location_y",
           "contact_location_z")
UNITS = ("mm²", "mm", "mm", "mm", "mm")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--touch", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sdir = DATA_ROOT / "3_merged" / args.session / "blocks_contact_interpolated"
    csv = sdir / f"{args.session}_semicontrolled_block-order-{args.block}_merged_data_pca-xyz.csv"
    cols = ["time_nerve", "frame_index", "in_valid_touch", "contact_points_is_interpolated",
            *SOURCES, *(f"{s}_1khz" for s in SOURCES)]
    df = pd.read_csv(csv, usecols=cols, float_precision="round_trip", low_memory=False)
    touch = args.touch
    if touch is None:
        filled = df[df["contact_points_is_interpolated"]]
        touch = int(filled["in_valid_touch"].value_counts().idxmax())
    sel = df[df["in_valid_touch"] == touch]
    lo, hi = sel.index.min(), sel.index.max()
    win = df.loc[max(lo - 50, 0): hi + 50]
    t = win["time_nerve"].to_numpy()
    anchors = win[win["frame_index"].notna()]
    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    for ax, name, unit in zip(axes, SOURCES, UNITS):
        ax.plot(t, win[f"{name}_1khz"], lw=1.0, color="#0072B2", label=f"{name}_1khz (1 kHz)")
        ax.plot(anchors["time_nerve"], anchors[name], "o", ms=3.5, mfc="none", color="#D55E00",
                label=f"{name} (30 Hz anchors)")
        ax.set_ylabel(f"{name}\n[{unit}]", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("time_nerve [s]")
    n_filled = int(sel["contact_points_is_interpolated"].sum())
    fig.suptitle(f"{args.session} block-order-{args.block} touch {touch}: {n_filled} filled rows",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"saved {args.out} (touch {touch}, {n_filled} filled rows)")


if __name__ == "__main__":
    main()
