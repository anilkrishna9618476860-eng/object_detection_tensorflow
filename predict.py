"""
predict.py
==========

Standalone inference & visualization script for the Car Object Detection project.

This script does NOT touch the original notebook (car-object-detection-study.ipynb).
It mirrors the same inference / visualization workflow shown there (custom-trained
YOLOv8 weights + Ultralytics + Matplotlib), but wraps it in a clean, reusable CLI
so you don't have to run the whole notebook by hand.

Extra feature over the notebook: optional dataset download straight from Roboflow,
in case you don't have the Kaggle dataset locally and just want to grab a
YOLO-formatted version of it (or your own re-hosted version) to test the script on.

Usage examples
--------------
# Predict on a folder of images and save a matplotlib grid + annotated images
python predict.py --weights runs/car_detection/weights/best.pt --source data/testing_images --save-dir outputs

# Predict on a single image and pop up a matplotlib window
python predict.py --weights best.pt --source vid_5_26420.jpg --show

# Stitch predictions on a folder of frames into an annotated mp4 (like the notebook's finale)
python predict.py --weights best.pt --source data/testing_images --video outputs/car_tracking_output.mp4

# Download a dataset from Roboflow before predicting on its test split
python predict.py --weights best.pt --roboflow-api-key YOUR_KEY \
    --roboflow-workspace your-workspace --roboflow-project car-object-detection \
    --roboflow-version 1 --source rf_dataset/test/images
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def download_from_roboflow(api_key: str, workspace: str, project: str, version: int,
                            fmt: str = "yolov8", location: str = "rf_dataset") -> str:
    """Download a dataset from Roboflow and return the local dataset path."""
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    rf_project = rf.workspace(workspace).project(project)
    rf_version = rf_project.version(version)
    dataset = rf_version.download(fmt, location=location)
    print(f"Roboflow dataset downloaded to: {dataset.location}")
    return dataset.location


def collect_image_paths(source: str) -> list[str]:
    """Resolve a source (single file or directory) into a sorted list of image paths."""
    path = Path(source)
    if path.is_file():
        return [str(path)]

    if path.is_dir():
        paths = [
            str(p) for p in path.iterdir()
            if p.suffix.lower() in IMAGE_EXTS
        ]
        return sorted(paths)

    # fall back to a glob pattern
    return sorted(glob.glob(source))


def run_predictions(model: YOLO, image_paths: list[str], conf: float, imgsz: int):
    """Run YOLO inference and return the Ultralytics Results list."""
    print(f"Running inference on {len(image_paths)} image(s)...")
    return model.predict(source=image_paths, conf=conf, imgsz=imgsz, verbose=False)


def visualize_grid(results, image_paths: list[str], save_dir: str | None, show: bool,
                    max_cols: int = 3):
    """Plot predictions in a matplotlib grid (mirrors the notebook's side-by-side view)."""
    n = len(results)
    cols = min(max_cols, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, (r, img_path) in enumerate(zip(results, image_paths)):
        annotated_bgr = r.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        axes[i].imshow(annotated_rgb)
        axes[i].set_title(f"{Path(img_path).name} ({len(r.boxes)} car(s))")
        axes[i].axis("off")

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, f"pred_{Path(img_path).name}")
            cv2.imwrite(out_path, annotated_bgr)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        grid_path = os.path.join(save_dir, "prediction_grid.png")
        plt.savefig(grid_path, dpi=150, bbox_inches="tight")
        print(f"Saved prediction grid to: {grid_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def build_video(model: YOLO, image_paths: list[str], output_path: str, conf: float,
                 imgsz: int, fps: int = 15):
    """Run inference frame-by-frame and stitch the annotated frames into an mp4."""
    if not image_paths:
        raise ValueError("No images found to build a video from.")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    first_frame = cv2.imread(image_paths[0])
    height, width = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"Building annotated video from {len(image_paths)} frame(s)...")
    for i, img_path in enumerate(image_paths):
        frame = cv2.imread(img_path)
        results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)
        annotated = results[0].plot()

        if annotated.shape[:2] != (height, width):
            annotated = cv2.resize(annotated, (width, height))

        video.write(annotated)

        if (i + 1) % 25 == 0 or (i + 1) == len(image_paths):
            print(f"  processed {i + 1}/{len(image_paths)} frames")

    video.release()
    print(f"Saved annotated video to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference and visualize predictions for the Car Object Detection model."
    )
    parser.add_argument("--weights", type=str, default="yolov8n.pt",
                         help="Path to trained YOLO weights (e.g. runs/car_detection/weights/best.pt).")
    parser.add_argument("--source", type=str, default=None,
                         help="Image file, directory of images, or glob pattern to predict on.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--save-dir", type=str, default="outputs",
                         help="Directory to save annotated images and the prediction grid.")
    parser.add_argument("--show", action="store_true", help="Display the matplotlib grid window.")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only run on the first N images found (handy for quick tests).")
    parser.add_argument("--video", type=str, default=None,
                         help="If set, also stitch predictions into an annotated mp4 at this path.")
    parser.add_argument("--fps", type=int, default=15, help="FPS to use for --video output.")

    # Roboflow options
    parser.add_argument("--roboflow-api-key", type=str, default=None,
                         help="Roboflow API key. If set, downloads a dataset before predicting.")
    parser.add_argument("--roboflow-workspace", type=str, default=None, help="Roboflow workspace slug.")
    parser.add_argument("--roboflow-project", type=str, default=None, help="Roboflow project slug.")
    parser.add_argument("--roboflow-version", type=int, default=None, help="Roboflow dataset version.")
    parser.add_argument("--roboflow-format", type=str, default="yolov8", help="Roboflow export format.")
    parser.add_argument("--roboflow-location", type=str, default="rf_dataset",
                         help="Local directory to download the Roboflow dataset into.")

    return parser.parse_args()


def main():
    args = parse_args()

    source = args.source
    if args.roboflow_api_key:
        if not (args.roboflow_workspace and args.roboflow_project and args.roboflow_version):
            raise ValueError(
                "--roboflow-workspace, --roboflow-project and --roboflow-version are required "
                "when --roboflow-api-key is set."
            )
        dataset_path = download_from_roboflow(
            api_key=args.roboflow_api_key,
            workspace=args.roboflow_workspace,
            project=args.roboflow_project,
            version=args.roboflow_version,
            fmt=args.roboflow_format,
            location=args.roboflow_location,
        )
        if source is None:
            source = os.path.join(dataset_path, "test", "images")

    if source is None:
        raise ValueError("You must provide --source, or Roboflow download options that resolve one.")

    print(f"Loading model: {args.weights}")
    model = YOLO(args.weights)

    image_paths = collect_image_paths(source)
    if args.limit:
        image_paths = image_paths[: args.limit]

    if not image_paths:
        raise FileNotFoundError(f"No images found at source: {source}")

    results = run_predictions(model, image_paths, args.conf, args.imgsz)
    visualize_grid(results, image_paths, args.save_dir, args.show)

    if args.video:
        build_video(model, image_paths, args.video, args.conf, args.imgsz, args.fps)


if __name__ == "__main__":
    main()
