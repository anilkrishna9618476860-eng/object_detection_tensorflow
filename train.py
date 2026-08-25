"""
train.py
========

Standalone, plug-and-play training script for the Car Object Detection project.

This mirrors the data-prep and training pipeline from the notebook
(car-object-detection-study.ipynb) without modifying it: it reads the Pascal VOC
bounding-box CSV, converts it to YOLO format, splits the data into train/val,
builds the folder structure + dataset.yaml YOLOv8 expects, and then trains a
YOLOv8 model with Ultralytics.

Usage
-----
# Plug-and-play with the default Kaggle dataset layout
python train.py --data-root /kaggle/input/datasets/sshikamaru/car-object-detection/data

# Custom paths / hyperparameters
python train.py \
    --csv "data/train_solution_bounding_boxes (1).csv" \
    --images-dir data/training_images \
    --output-dir car_dataset \
    --model yolov8n.pt \
    --epochs 25 \
    --imgsz 640 \
    --batch 16
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from ultralytics import YOLO


def convert_to_yolo(row, img_w: int, img_h: int) -> str:
    """Convert a Pascal VOC row (xmin, ymin, xmax, ymax) to a YOLO label line."""
    box_w = row["xmax"] - row["xmin"]
    box_h = row["ymax"] - row["ymin"]

    x_center = (row["xmin"] + box_w / 2) / img_w
    y_center = (row["ymin"] + box_h / 2) / img_h
    box_w /= img_w
    box_h /= img_h

    return f"0 {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"


def build_yolo_dataset(csv_path: str, images_dir: str, output_dir: str,
                        val_size: float, seed: int) -> str:
    """Read the bounding-box CSV, convert to YOLO format, split, and write out
    the images/labels folder structure + dataset.yaml. Returns the dataset.yaml path."""
    print(f"Loading annotations from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape}")

    img_dir = os.path.join(output_dir, "images")
    label_dir = os.path.join(output_dir, "labels")
    for split in ("train", "val"):
        os.makedirs(os.path.join(img_dir, split), exist_ok=True)
        os.makedirs(os.path.join(label_dir, split), exist_ok=True)

    unique_images = df["image"].unique()
    train_imgs, val_imgs = train_test_split(unique_images, test_size=val_size, random_state=seed)
    train_set, val_set = set(train_imgs), set(val_imgs)

    def process_row(row):
        img_name = row["image"]
        split_name = "train" if img_name in train_set else "val"

        src_img_path = os.path.join(images_dir, img_name)
        if not os.path.exists(src_img_path):
            return None

        dst_img_path = os.path.join(img_dir, split_name, img_name)
        if not os.path.exists(dst_img_path):
            shutil.copy(src_img_path, dst_img_path)

        img = cv2.imread(src_img_path)
        img_h, img_w = img.shape[:2]
        yolo_line = convert_to_yolo(row, img_w, img_h)

        label_path = os.path.join(label_dir, split_name, Path(img_name).stem + ".txt")
        with open(label_path, "a") as f:
            f.write(yolo_line + "\n")
        return split_name

    print(f"Processing {len(df)} annotations "
          f"({len(train_set)} train images / {len(val_set)} val images)...")
    for _, row in df.iterrows():
        process_row(row)

    dataset_yaml = {
        "path": os.path.abspath(output_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["car"],
    }
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(dataset_yaml, f)

    print(f"Dataset ready. Config written to: {yaml_path}")
    return yaml_path


def train_model(dataset_yaml: str, model_name: str, epochs: int, imgsz: int,
                 batch: int, project: str, name: str, device) -> YOLO:
    print(f"Loading base model: {model_name}")
    model = YOLO(model_name)

    print("Starting training...")
    model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        device=device,
    )
    print(f"Training complete! Weights saved to {os.path.join(project, name, 'weights')}")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plug-and-play training script for the Car Object Detection YOLOv8 model."
    )
    parser.add_argument("--data-root", type=str, default=None,
                         help="Root of the Kaggle dataset layout (contains the CSV and "
                              "training_images/). If set, --csv and --images-dir are derived "
                              "from it automatically.")
    parser.add_argument("--csv", type=str, default=None,
                         help="Path to train_solution_bounding_boxes (1).csv.")
    parser.add_argument("--images-dir", type=str, default=None,
                         help="Directory containing the training images.")
    parser.add_argument("--output-dir", type=str, default="car_dataset",
                         help="Where to build the YOLO images/labels folder structure.")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the train/val split.")
    parser.add_argument("--skip-prepare", action="store_true",
                         help="Skip dataset prep and train directly on an existing dataset.yaml "
                              "(pass its path via --output-dir).")

    parser.add_argument("--model", type=str, default="yolov8n.pt",
                         help="Base YOLO model to fine-tune (e.g. yolov8n.pt, yolov8s.pt).")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--project", type=str, default="runs", help="Ultralytics project directory.")
    parser.add_argument("--name", type=str, default="car_detection", help="Run name.")
    parser.add_argument("--device", type=str, default=None,
                         help="Device to train on, e.g. '0' for GPU 0 or 'cpu'. "
                              "Defaults to Ultralytics' auto-detection.")

    return parser.parse_args()


def main():
    args = parse_args()

    csv_path = args.csv
    images_dir = args.images_dir
    if args.data_root:
        csv_path = csv_path or os.path.join(args.data_root, "train_solution_bounding_boxes (1).csv")
        images_dir = images_dir or os.path.join(args.data_root, "training_images")

    if args.skip_prepare:
        dataset_yaml = os.path.join(args.output_dir, "dataset.yaml")
        if not os.path.exists(dataset_yaml):
            raise FileNotFoundError(f"--skip-prepare set but no dataset.yaml found at {dataset_yaml}")
    else:
        if not csv_path or not images_dir:
            raise ValueError(
                "Provide either --data-root, or both --csv and --images-dir, "
                "so the dataset can be prepared."
            )
        dataset_yaml = build_yolo_dataset(
            csv_path=csv_path,
            images_dir=images_dir,
            output_dir=args.output_dir,
            val_size=args.val_size,
            seed=args.seed,
        )

    device = args.device
    if device is None:
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"

    train_model(
        dataset_yaml=dataset_yaml,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=device,
    )


if __name__ == "__main__":
    main()
