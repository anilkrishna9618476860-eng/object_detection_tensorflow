# object_detection_tensorflow
Car Object Detection using TensorFlow and YOLOv8 to identify and locate cars in images. The project includes dataset preprocessing, bounding box annotation conversion, model training, validation, and testing on unseen images. Achieved high detection performance using deep learning and computer vision techniques.


## 💡 Why I Chose This Project

I chose this project because I wanted to explore how **Artificial Intelligence and Computer Vision can be used to solve real-world problems and help people**.

Car detection has several practical applications, such as **improving road safety, supporting smart traffic management, monitoring vehicles, reducing traffic congestion, and assisting in the development of intelligent transportation systems**.

Through this project, I wanted to understand how an AI model can analyze images, identify objects, and make meaningful predictions. It also gave me hands-on experience with **Deep Learning, TensorFlow, YOLO, Computer Vision, data preprocessing, model training, and object detection**.

My goal was not only to build a technical project but also to explore how AI-powered solutions can contribute to creating **safer, smarter, and more efficient transportation systems that can ultimately help people in their daily lives**.

# 🚗 Car Object Detection Using TensorFlow and YOLOv8

## 📌 Project Overview

This project implements a **Car Object Detection system** using deep learning and computer vision techniques. The model detects cars in images and draws bounding boxes around the detected objects.

The project includes data preprocessing, bounding box conversion, model training, validation, and testing on unseen images.

## 🎯 Features

* 🚗 Detects cars in images
* 📦 Generates bounding boxes around detected cars
* 🔄 Converts annotations into YOLO format
* 🧠 Uses a pre-trained YOLOv8 model
* 📊 Trains and validates the model
* 🖼️ Tests the model on unseen images
* 🎥 Supports detection across sequential image frames

## 🛠️ Technologies Used

* Python
* TensorFlow
* YOLOv8
* OpenCV
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* Ultralytics

## 📂 Dataset

The dataset contains car images with bounding-box annotations. The annotations include the following coordinates:

* xmin
* ymin
* xmax
* ymax

The bounding boxes are converted into YOLO format:

class_id x_center y_center width height

The dataset is divided into:

* **80% Training Data**
* **20% Validation Data**

## 🧠 Model

A pre-trained **YOLOv8 Nano** model is fine-tuned using transfer learning for car detection.

### Training Configuration

* **Model:** YOLOv8 Nano
* **Image Size:** 640 × 640
* **Epochs:** 25
* **Task:** Object Detection

## 📊 Results

The trained model was evaluated on validation and unseen test images. It successfully detects cars and generates bounding boxes around them.

The project achieved approximately **97.3% recall**, demonstrating strong performance in identifying cars.

## 🚀 Project Workflow


Dataset
   ↓
Data Preprocessing
   ↓
Bounding Box Annotation Conversion
   ↓
YOLO Format Labels
   ↓
Train/Validation Split
   ↓
YOLOv8 Model Training
   ↓
Model Evaluation
   ↓
Car Detection on Unseen Images


## ▶️ How to Run

1. Clone the repository.

2. Install the required libraries:

bash
pip install tensorflow opencv-python ultralytics pandas numpy matplotlib scikit-learn


3. Open the Jupyter Notebook:

bash
jupyter notebook


4. Run the notebook:

text
car-object-detection-study.ipynb


## 📁 Project Structure

text
Car-Object-Detection/
│
├── car-object-detection-study.ipynb
├── README.md
├── dataset/
├── models/
└── results/


## 🔮 Future Improvements

* Real-time car detection using a webcam
* Vehicle counting
* Vehicle tracking
* Traffic density analysis
* Deployment as a web application
* Integration with smart traffic management systems

## 👩‍💻 Author

**Bachu Anitha**

Aspiring AI/ML Engineer | Python | Machine Learning | Deep Learning | Computer Vision

