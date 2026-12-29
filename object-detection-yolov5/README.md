# YOLOv5 Object Detection & Vision Inspection Dashboard

> A practical computer vision project built with YOLOv5, PyTorch, OpenCV and Streamlit for image-based object detection and visual inspection.
> 
---

## 📌 About the Project

This project is built around **YOLOv5**, a real-time object detection framework developed by Ultralytics.

The repository provides the complete YOLOv5 implementation for:

- Object detection
- Model training
- Model validation
- Image and video inference
- Model export
- Classification
- Segmentation
- Dataset configuration

In addition to the standard YOLOv5 workflow, this project includes a **Streamlit-based Vision Inspection Dashboard**.

The dashboard provides a simple interface where users can upload one or multiple images, run YOLOv5 inference, visualize detected objects, review confidence scores and export the inspection results.

The goal is to make the object-detection pipeline easier to use for practical computer-vision and inspection applications.

---

# 🎯 Project Goals

The project focuses on two main goals:

### 1. YOLOv5 Object Detection

Provide a complete and reusable YOLOv5 environment for:

- Training custom object-detection models
- Running inference on images and videos
- Testing pretrained models
- Evaluating detection results
- Exporting trained models

### 2. Visual Inspection Dashboard

Provide a user-friendly interface for non-command-line users.

Instead of running detection commands manually, users can:

```text
Upload Image
     ↓
YOLOv5 Model
     ↓
Object Detection
     ↓
Bounding Boxes
     ↓
Confidence Scores
     ↓
Inspection Results
     ↓
CSV Export
