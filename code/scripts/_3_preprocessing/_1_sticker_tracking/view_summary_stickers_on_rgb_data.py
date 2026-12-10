# main_script.py

from pathlib import Path

# Assuming all files are in a 'preprocessing/common' structure
from preprocessing.common import define_custom_colors, VideoMP4Manager
from preprocessing.stickers_analysis import (
    ConsolidatedTracksFileHandler,
    ConsolidatedTracksManager,
    ConsolidatedTracksReviewGUI
)
import utils.path_tools as path_tools


def view_summary_stickers_on_rgb_data(
    xy_csv_path: Path,
    rgb_video_path: Path
):
    """
    Loads tracking data and a video, then launches a GUI to visualize the results.
    """
    print("Loading tracking data...")
    try:
        # Load the tracking data from the CSV file
        tracked_data: ConsolidatedTracksManager = ConsolidatedTracksFileHandler.load(xy_csv_path)
        sticker_names = tracked_data.object_names
        print(f"Successfully loaded data for objects: {sticker_names}")
    except Exception as e:
        print(f"An error occurred during data loading: {e}")
        return
    
    print("Loading video...")
    try:
        # Initialize the video manager
        video_manager = VideoMP4Manager(rgb_video_path)
        print(f"Successfully loaded video: {rgb_video_path.name}")
    except Exception as e:
        print(f"An error occurred during video loading: {e}")
        return

    # Automatically determine colors for each sticker based on its name
    sticker_colors = define_custom_colors(sticker_names)
    print(f"Assigned colors: {sticker_colors}")

    # Initialize and start the GUI
    print("Launching review GUI...")
    gui = ConsolidatedTracksReviewGUI(
        video_manager=video_manager,
        tracks_manager=tracked_data,
        object_colors=sticker_colors,
        title=f"Reviewing: {rgb_video_path.name}",
        windowState='maximized'
    )
    gui.start()


# --- Example Usage ---
if __name__ == '__main__':
    data_root = path_tools.get_project_data_root()
    # Replace with the actual paths to your files
    path_to_csv = Path(data_root, "2_processed/kinect/2022-06-15_ST14-01/block-order-07/handstickers/2022-06-15_ST14-01_semicontrolled_block-order07_kinect_handstickers_summary_2d_coordinates.csv")
    path_to_video = Path(data_root, "1_primary/kinect/2022-06-15_ST14-01/block-order-07/2022-06-15_ST14-01_semicontrolled_block-order07_kinect.mp4")

    if not path_to_csv.exists() or not path_to_video.exists():
        print("="*60)
        print("!! PLEASE UPDATE THE FILE PATHS IN THE `if __name__ == '__main__':` BLOCK !!")
        print(f"CSV Path Check: {'EXISTS' if path_to_csv.exists() else 'NOT FOUND -> ' + str(path_to_csv)}")
        print(f"Video Path Check: {'EXISTS' if path_to_video.exists() else 'NOT FOUND -> ' + str(path_to_video)}")
        print("="*60)
    else:
        view_summary_stickers_on_rgb_data(
            xy_csv_path=path_to_csv,
            rgb_video_path=path_to_video
        )