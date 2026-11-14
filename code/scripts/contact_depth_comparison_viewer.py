"""Old and new contact depth side by side, on stored outputs.  Reads only.

    python code/scripts/contact_depth_comparison_viewer.py --session ST13-01 --block 3 --frame 2355

Left: ``contact_depth``, the distance to the nearest hand surface.  Right:
``contact_depth_along_normal``, along the scan's mean normal.  With no arguments it opens
the first session and block on the block's first contact frame.

``--screenshot PATH`` renders off screen and exits, with no window opened.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# numpy's dot and matmul and pandas die silently without this conda folder on PATH
# (see the environment notes of the contact-depth rerun).  Before any numpy import.
_CONDA_DLLS = Path(sys.prefix) / "Library" / "bin"
if _CONDA_DLLS.is_dir():
    os.environ["PATH"] = str(_CONDA_DLLS) + os.pathsep + os.environ["PATH"]
# point_cloud_visualizer.py prints an emoji on import, which raises on a piped cp1252
# stdout, as under the pipeline GUI.
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
os.environ.setdefault("QT_API", "pyqt5")

# CuPy must load before the preprocessing tree, see note-cupy-import-order.md.
try:
    import cupy  # noqa: F401
except Exception:
    pass

import pyvista as pv  # noqa: E402

import utils.path_tools as path_tools  # noqa: E402
from preprocessing.motion_analysis.tactile_quantification.gui.contact_depth_comparison_scene import (  # noqa: E402
    DEFAULT_DEPTH_MAX_MM,
    DEFAULT_MAX_LINES,
    ContactDepthComparisonScene,
)
from preprocessing.motion_analysis.tactile_quantification.io.contact_depth_comparison_source import (  # noqa: E402
    block_files,
    list_blocks,
    list_sessions,
    load_block,
    resolve_session,
)
from preprocessing.motion_analysis.tactile_quantification.model.contact_depth_comparison import (  # noqa: E402
    first_contact_frame,
    frame_readout_lines,
)


def _kinect_root(data_root: str | None) -> Path:
    if data_root:
        return Path(data_root)
    project_root = path_tools.get_project_data_root()
    if project_root is None:
        raise RuntimeError("No project data folder was selected.")
    return Path(project_root) / "2_processed" / "kinect"


def _screenshot(session_dir: Path, block_number: int, frame_index: int | None, path: Path, args) -> None:
    block = load_block(block_files(session_dir, block_number))
    frame = block.frame(first_contact_frame(block) if frame_index is None else frame_index)
    plotter = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(1800, 1000), border=False)
    scene = ContactDepthComparisonScene(plotter, depth_max_mm=args.depth_max)
    scene.set_block(block)
    scene.update(frame)
    scene.set_max_lines(args.max_lines)
    if args.view == "normal":
        scene.view_from_normal()
    else:
        scene.view_along_arm()
    plotter.screenshot(str(path))
    plotter.close()
    print("\n".join(frame_readout_lines(frame)))
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", help="Session, e.g. ST13-01 or its full folder name.")
    parser.add_argument("--block", type=int, help="Block number, e.g. 3 for block-order-03.")
    parser.add_argument("--frame", type=int, help="Frame; default the block's first contact frame.")
    parser.add_argument("--data-root", help="Folder of the sessions; default the project's 2_processed/kinect.")
    parser.add_argument("--depth-max", type=float, default=DEFAULT_DEPTH_MAX_MM, help="Top of the colour scale, mm.")
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help="Most thin lines drawn per side.")
    parser.add_argument("--screenshot", type=Path, help="Render off screen to this PNG and exit, no window.")
    parser.add_argument("--view", choices=("arm", "normal"), default="arm", help="Camera of --screenshot.")
    args = parser.parse_args()

    root = _kinect_root(args.data_root)
    sessions = list_sessions(root)
    session_dir = resolve_session(sessions, args.session) if args.session else sessions[0]
    blocks = list_blocks(session_dir)
    if args.block is not None and args.block not in blocks:
        raise ValueError(f"{session_dir.name} has no block {args.block} with a depth sidecar; it has {blocks}.")
    block_number = blocks[0] if args.block is None else args.block

    if args.screenshot is not None:
        _screenshot(session_dir, block_number, args.frame, args.screenshot, args)
        return

    # Qt only here: a screenshot must not need a window system.
    from PyQt5.QtWidgets import QApplication

    from preprocessing.motion_analysis.tactile_quantification.gui.contact_depth_comparison_viewer import (
        ContactDepthComparisonViewer,
        install_fail_fast_excepthook,
    )

    app = QApplication.instance() or QApplication(sys.argv)
    install_fail_fast_excepthook()
    window = ContactDepthComparisonViewer(
        sessions=sessions,
        session_dir=session_dir,
        block=block_number,
        frame=args.frame,
        depth_max_mm=args.depth_max,
        max_lines=args.max_lines,
    )
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
