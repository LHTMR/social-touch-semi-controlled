import glob
import os
import re
import tkinter as tk
from tkinter import filedialog
from pathlib import Path


def winapi_path(dos_path, encoding=None):
    if not isinstance(dos_path, str) and encoding is not None:
        dos_path = dos_path.decode(encoding)
    path = os.path.abspath(dos_path)
    if path.startswith(u"\\\\"):
        return u"\\\\?\\UNC\\" + path[2:]
    return u"\\\\?\\" + path


def find_files_in_sessions(input_path, sessions, ending='.csv'):
    if not isinstance(sessions, list):
        sessions = [sessions]

    files_abs = []
    files = []
    files_session = []

    for session in sessions:
        dir_path = os.path.join(input_path, session)
        [curr_files_abs, curr_files] = find_files_in_directory(dir_path, ending=ending)

        files_abs.append(curr_files_abs)
        files.append(curr_files)
        files_session.append([session * len(curr_files)])

    return files_abs, files, files_session


def find_files_in_directory(dir_path, ending=r'.csv$'):
    # ensure that the ending string written by user finished by a dollar for Regular Expression
    if not ending.endswith('$'):
        ending += r'$'

    files = []
    files_abs = []

    # Walk through the directory recursively
    for root, _, f in os.walk(dir_path):
        for file in f:
            if re.search(ending, file):
            #  if file.endswith(ending):
                files.append(file)
                files_abs.append(os.path.join(root, file))

    return files_abs, files


DATA_ROOT_ENV_VAR = "SOCIAL_TOUCH_DATA_ROOT"
"""Environment variable that, when set, gives the project data root."""

REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_PATHS_FILE = REPO_ROOT / "configs" / "local_paths.yaml"
"""Git-ignored, per-machine file holding ``project_data_root``.

``configs/local_paths.example.yaml`` is the tracked template to copy from.
"""

LOCAL_PATHS_DATA_ROOT_KEY = "project_data_root"


def _data_root_from_local_file(local_paths_file: Path) -> Path:
    import yaml

    with open(local_paths_file, "r", encoding="utf-8") as f:
        content = yaml.safe_load(f)
    if not isinstance(content, dict) or not content.get(LOCAL_PATHS_DATA_ROOT_KEY):
        raise ValueError(
            f"{local_paths_file} must define a non-empty "
            f"'{LOCAL_PATHS_DATA_ROOT_KEY}' key. See "
            f"configs/local_paths.example.yaml."
        )
    return Path(str(content[LOCAL_PATHS_DATA_ROOT_KEY])).expanduser()


def get_project_data_root(local_paths_file: Path = LOCAL_PATHS_FILE) -> Path:
    """Return the project data root (the ``semi-controlled`` data folder).

    Resolution order:

    1. the ``SOCIAL_TOUCH_DATA_ROOT`` environment variable, when set and not empty;
    2. the ``project_data_root`` key of ``configs/local_paths.yaml``
       (git-ignored; copy ``configs/local_paths.example.yaml`` to create it).

    Raises:
        RuntimeError: neither the variable nor the local file is configured.
        ValueError: the local file exists but has no ``project_data_root``.
        FileNotFoundError: the configured path is not an existing directory.
    """
    env_value = os.environ.get(DATA_ROOT_ENV_VAR, "").strip()
    if env_value:
        project_data_root = Path(env_value).expanduser()
        source = f"environment variable {DATA_ROOT_ENV_VAR}"
    elif local_paths_file.is_file():
        project_data_root = _data_root_from_local_file(local_paths_file)
        source = str(local_paths_file)
    else:
        raise RuntimeError(
            "Project data root is not configured. Either set the environment "
            f"variable {DATA_ROOT_ENV_VAR} to the 'semi-controlled' data folder, "
            f"or copy configs/local_paths.example.yaml to {local_paths_file} "
            f"and set '{LOCAL_PATHS_DATA_ROOT_KEY}' in it."
        )

    if not project_data_root.is_dir():
        raise FileNotFoundError(
            f"Project data root '{project_data_root}' (from {source}) is not an "
            "existing directory."
        )
    print(f"Project DATA root: {project_data_root} (from {source})")
    return project_data_root


def select_files_processed_data(input_dir, mode="manual"):
    if mode == "automatic":
        selected_files = glob.glob(os.path.join(input_dir, '*ST*-unit*-semicontrol.csv'))
    elif mode == "manual":
        selected_files = select_files_manual(input_dir)
    else:
        selected_files = ""
    return selected_files


def select_files_manual(initial_folder):
    # Create the root window
    root = tk.Tk()
    root.withdraw()  # Hide the root window

    # File dialog to select multiple files, starting from the specified folder
    file_paths = filedialog.askopenfilenames(
        title="Select Files",
        initialdir=initial_folder,
        filetypes=[("All Files", "*.*")]
    )
    # Print the absolute paths of the selected files
    for file_path in file_paths:
        print(file_path)

    return list(file_paths)
