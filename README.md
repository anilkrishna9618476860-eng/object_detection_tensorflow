🇬🇧 English | [🇹🇷 Türkçe](README.tr.md)

# object_detection_tensorflow

A **Car Object Detection** project built with TensorFlow and YOLOv8, aimed at identifying and locating cars in images. The project covers dataset preprocessing, bounding box format conversion, model training, validation, and testing on unseen images. It achieves strong detection performance using deep learning and computer vision techniques.

## 📁 Project Contents

- **`car-object-detection-study.ipynb`** — A step-by-step notebook that walks through exploring the dataset, training the model, benchmarking different YOLO versions (YOLOv5, YOLOv8, YOLO11) on speed/accuracy, and compiling the final result video. This file has not been modified.
- **`train.py`** — A standalone, plug-and-play training script based on the notebook's data-prep and training steps: converts the Pascal VOC CSV to YOLO format, builds the train/val folder structure and `dataset.yaml`, and trains a YOLOv8 model.
- **`predict.py`** — A standalone, CLI-driven Python script based on the notebook's inference and visualization steps. It uses `ultralytics`, `matplotlib`, and optionally `roboflow`.

## 🗂️ Dataset

The project uses the [Car Object Detection dataset on Kaggle](https://www.kaggle.com/datasets/sshikamaru/car-object-detection):

- `train_solution_bounding_boxes (1).csv` — car coordinates for the training images in Pascal VOC format (`xmin, ymin, xmax, ymax`).
- `training_images/` — training images named `vid_4_XXXXX.jpg` (Video 4).
- `testing_images/` — unseen test images named `vid_5_XXXXX.jpg` (Video 5).

The notebook converts these Pascal VOC coordinates into YOLO's normalized `class_id x_center y_center width height` format, splits the data into an `images/train`, `images/val`, `labels/train`, `labels/val` folder structure, and generates a `dataset.yaml` file.

## 🧠 Model

- Base model: **YOLOv8n** (Nano) — lightweight and fast, trained via transfer learning.
- The notebook also benchmarks YOLOv5s, YOLOv8s, YOLO11s, and Faster R-CNN for speed (FPS). Result: on older-generation GPUs (like the Tesla T4), **YOLOv8** stands out as the best balance of accuracy and speed.

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## 🏋️ Using train.py

`train.py` is plug-and-play: point it at the Kaggle dataset folder and it prepares the data and starts training in one go.

```bash
python train.py --data-root /kaggle/input/datasets/sshikamaru/car-object-detection/data
```

Or with custom paths and hyperparameters:

```bash
python train.py \
  --csv "data/train_solution_bounding_boxes (1).csv" \
  --images-dir data/training_images \
  --output-dir car_dataset \
  --model yolov8n.pt \
  --epochs 25 \
  --imgsz 640 \
  --batch 16
```

Trained weights are saved to `runs/car_detection/weights/best.pt` by default, ready to hand off to `predict.py --weights runs/car_detection/weights/best.pt`.

### Key arguments

| Argument | Description | Default |
|---|---|---|
| `--data-root` | Kaggle dataset root (CSV + `training_images/` are derived from it) | — |
| `--csv` / `--images-dir` | Explicit CSV and images paths (alternative to `--data-root`) | — |
| `--output-dir` | Where the YOLO images/labels structure + `dataset.yaml` are built | `car_dataset` |
| `--val-size` | Validation split fraction | `0.2` |
| `--model` | Base YOLO model to fine-tune | `yolov8n.pt` |
| `--epochs` | Training epochs | `25` |
| `--imgsz` | Training image size | `640` |
| `--batch` | Batch size | `16` |
| `--device` | `0` for GPU 0, `cpu` for CPU (auto-detected by default) | auto |

## 🚀 Using predict.py

`predict.py` runs inference with trained YOLO weights, visualizes results with matplotlib, can optionally download a dataset from Roboflow, and can stitch predictions into an mp4 video.

### Run predictions on a folder of images

```bash
python predict.py --weights runs/car_detection/weights/best.pt --source data/testing_images --save-dir outputs
```

This draws bounding boxes for every image, saves the results to the `outputs/` folder, and combines all predictions into a single `prediction_grid.png` grid.

### Run prediction on a single image and display it

```bash
python predict.py --weights best.pt --source vid_5_26420.jpg --show
```

### Stitch predictions into a video

```bash
python predict.py --weights best.pt --source data/testing_images --video outputs/car_tracking_output.mp4
```

### Download a dataset from Roboflow and predict on it

If you don't have access to the Kaggle dataset, or want to use your own Roboflow project:

```bash
python predict.py --weights best.pt \
  --roboflow-api-key YOUR_KEY \
  --roboflow-workspace your-workspace \
  --roboflow-project car-object-detection \
  --roboflow-version 1
```

### Key arguments

| Argument | Description | Default |
|---|---|---|
| `--weights` | Trained model weights (`.pt`) | `yolov8n.pt` |
| `--source` | Single image, folder, or glob pattern | — |
| `--conf` | Confidence threshold | `0.25` |
| `--imgsz` | Inference image size | `640` |
| `--save-dir` | Directory to save visualizations | `outputs` |
| `--show` | Display the matplotlib window | off |
| `--video` | Save predictions as an mp4 at this path | — |
| `--limit` | Only process the first N images (quick testing) | — |

## 📊 Results

Validation metrics from a 25-epoch YOLOv8n training run:

- **Recall = 0.973** — the model finds ~97% of all real cars.
- **Precision = 0.572** — ~57% of the model's "car" predictions are correct.

For a small dataset (559 labels) trained for 25 epochs, this is a strong baseline; precision can be improved further with more epochs or a larger YOLO variant (`yolov8s`, `yolov8m`).

## 📄 License

This project is provided under the license specified in [LICENSE](LICENSE).
