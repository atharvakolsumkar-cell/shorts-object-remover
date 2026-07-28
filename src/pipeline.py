"""
Shorts Object Remover — MVP pipeline (Colab/Kaggle GPU version)

Given a video and either a click point or a box drawn around an unwanted
object on frame 0, this:
  1. extracts frames
  2. resolves the point/box into a precise mask on frame 0, then propagates
     it across every frame with SAM 2's video predictor
  3. hands the frames + per-frame masks to ProPainter for inpainting
  4. remuxes the original audio back onto ProPainter's output video

Run this from inside Colab/Kaggle where sam2 is pip-installed and the
ProPainter repo has been git-cloned alongside this project (see README.md
for the exact one-time setup cells).

Example:
    python src/pipeline.py \\
        --video my_short.mp4 \\
        --point 540 960 \\
        --propainter-repo ProPainter \\
        --output final.mp4
"""

import argparse
import os
import subprocess

import cv2
import numpy as np
import torch
from PIL import Image


def extract_frames(video_path: str, frames_dir: str) -> None:
    """Extract every frame at native resolution/fps, no resampling."""
    os.makedirs(frames_dir, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-q:v", "2",  # near-lossless JPEG quality
        os.path.join(frames_dir, "%05d.jpg"),
    ]
    subprocess.run(cmd, check=True)


def get_video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def build_mask_sequence(
    frames_dir: str,
    point=None,
    box=None,
    sam2_model_id: str = "facebook/sam2.1-hiera-large",
) -> str:
    """
    Resolves a point/box prompt into a mask on frame 0 and propagates it
    across the whole clip using SAM 2's video predictor. Returns the path
    to a directory of per-frame binary mask PNGs (same count/order as
    frames_dir, so ProPainter can pair them up by position).
    """
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    predictor = SAM2VideoPredictor.from_pretrained(sam2_model_id)
    frame_files = sorted(os.listdir(frames_dir))

    masks_dir = frames_dir.rstrip("/\\") + "_masks"
    os.makedirs(masks_dir, exist_ok=True)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.init_state(frames_dir)

        ann_frame_idx = 0
        ann_obj_id = 1

        if point is not None:
            points = np.array([point], dtype=np.float32)
            labels = np.array([1], dtype=np.int32)  # 1 = foreground click
            predictor.add_new_points_or_box(
                state, frame_idx=ann_frame_idx, obj_id=ann_obj_id,
                points=points, labels=labels,
            )
        elif box is not None:
            predictor.add_new_points_or_box(
                state, frame_idx=ann_frame_idx, obj_id=ann_obj_id,
                box=np.array(box, dtype=np.float32),
            )
        else:
            raise ValueError("Provide either --point X Y or --box X1 Y1 X2 Y2")

        for out_frame_idx, _out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
            mask = (out_mask_logits[0] > 0.0).cpu().numpy().squeeze().astype(np.uint8) * 255
            out_path = os.path.join(masks_dir, frame_files[out_frame_idx])
            # Save as PNG regardless of source frame extension - ProPainter
            # pairs frames/masks by sorted position, not by matching filename.
            Image.fromarray(mask).save(
                os.path.splitext(out_path)[0] + ".png"
            )

    return masks_dir


def run_propainter(
    frames_dir: str,
    masks_dir: str,
    propainter_repo: str,
    output_root: str = "results",
    fps: float = 30.0,
    fp16: bool = True,
    mask_dilation: int = 4,
) -> str:
    """
    Calls ProPainter's own inference script. It auto-downloads its
    checkpoints on first run and writes results/<name>/inpaint_out.mp4
    (plus a masked_in.mp4 preview) directly - no re-encoding needed on our
    side afterwards, just an audio remux.

    If shadows/reflections are still visible in the output, re-run with a
    larger --mask-dilation (ProPainter's own flag for this).
    """
    frames_dir = os.path.abspath(frames_dir)
    masks_dir = os.path.abspath(masks_dir)
    output_root = os.path.abspath(output_root)

    cmd = [
        "python", "inference_propainter.py",
        "--video", frames_dir,
        "--mask", masks_dir,
        "--output", output_root,
        "--save_fps", str(int(round(fps))),
        "--mask_dilation", str(mask_dilation),
    ]
    if fp16:
        cmd.append("--fp16")

    subprocess.run(cmd, check=True, cwd=propainter_repo)

    video_name = os.path.basename(frames_dir)
    return os.path.join(output_root, video_name, "inpaint_out.mp4")


def mux_original_audio(inpainted_video: str, original_video: str, final_output: str) -> None:
    """Copies ProPainter's generated video stream, drops in the original
    audio untouched (no re-encoding of audio = no quality loss)."""
    cmd = [
        "ffmpeg", "-y",
        "-i", inpainted_video,
        "-i", original_video,
        "-c", "copy",
        "-map", "0:v:0", "-map", "1:a:0?",
        "-shortest",
        final_output,
    ]
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to the input clip")
    parser.add_argument("--point", type=int, nargs=2, default=None, metavar=("X", "Y"))
    parser.add_argument("--box", type=int, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--propainter-repo", default="ProPainter", help="Path to the cloned ProPainter repo")
    parser.add_argument("--workdir", default="work")
    parser.add_argument("--output", default="final.mp4")
    parser.add_argument("--mask-dilation", type=int, default=4)
    parser.add_argument("--no-fp16", action="store_true", help="Disable fp16 (use if you hit NaNs, rare)")
    args = parser.parse_args()

    frames_dir = os.path.join(args.workdir, "frames")
    fps = get_video_fps(args.video)

    print(f"[1/4] Extracting frames at {fps:.2f} fps ...")
    extract_frames(args.video, frames_dir)

    print("[2/4] Resolving prompt to mask + propagating across video with SAM 2 ...")
    masks_dir = build_mask_sequence(frames_dir, point=args.point, box=args.box)

    print("[3/4] Running ProPainter ...")
    inpainted_video = run_propainter(
        frames_dir, masks_dir, args.propainter_repo,
        fps=fps, fp16=not args.no_fp16, mask_dilation=args.mask_dilation,
    )

    print("[4/4] Re-attaching original audio ...")
    mux_original_audio(inpainted_video, args.video, args.output)

    print(f"\nDone -> {args.output}")


if __name__ == "__main__":
    main()