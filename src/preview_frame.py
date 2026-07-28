"""
Displays the first frame of a video with a coordinate grid overlaid, so you
can read off pixel coordinates by eye and pass them to pipeline.py as
--point X Y or --box X1 Y1 X2 Y2 - no interactive click UI needed yet
(that's a later, real-app upgrade - see the roadmap discussion).

Usage (in a Colab/Kaggle cell):
    from src.preview_frame import show_grid
    show_grid("my_short.mp4")
"""

import cv2
import matplotlib.pyplot as plt


def show_grid(video_path: str, grid_step: int = 100, figsize=(6, 10)):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read a frame from {video_path}")

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]

    plt.figure(figsize=figsize)
    plt.imshow(frame)
    plt.xticks(range(0, w, grid_step))
    plt.yticks(range(0, h, grid_step))
    plt.grid(color="red", linewidth=0.5, alpha=0.6)
    plt.title(f"{video_path} - frame 0 ({w}x{h}). Read off X,Y for --point / --box.")
    plt.show()


if __name__ == "__main__":
    import sys
    show_grid(sys.argv[1])