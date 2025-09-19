# RZV Model

A ROS2 package providing AI model abstractions and implementations for Renesas RZ/V MPU platforms. This package implements various models for computer vision tasks using the DRP-AI accelerator.

## Overview

This package provides a collection of AI models and a base framework for:
- Object Detection (YOLOX based models)
- Pose Estimation (HRNetV2, RTMPose based models)
- Hand Landmark Detection (MediaPipe, HRNetV2, RTMPose based models)

## Features

### Base Framework
- Abstracted model interface with hardware acceleration support
- Common preprocessing and postprocessing utilities
- DRP-AI runtime integration
- Support for YUV422 and RGB image formats

### Implemented Models

#### Object Detection Models
- YOLOX Base Model
- YOLOX Hand Detection
- YOLOX Pascal VOC Detection
- Gold YOLOX Hand Detection
- YOLOv8 Base Model
- YOLOv8n Rock-Paper-Scissors Gesture Detection

#### Pose Estimation Models
- HRNetV2 Base Model
- HRNetV2 Hand Landmark Model
- RTMPose Base Model
- RTMPose Hand Model
- MediaPipe Hand Landmark Model

## Architecture

The package follows a modular architecture:
- Base Model: `BaseModel` class providing common functionality
- Model-specific implementations inheriting from base classes
- Utility functions for image processing and data conversion

## Usage

### Model Loading and Inference
```cpp
// Example using HRNetV2 Hand Landmark model
auto model = std::make_unique<rzv_model::HRNetV2HandLandmarkModel>();
model->load(model_path);

// Prepare input
rzv_model::ModelInput input{image, roi};

// Run inference
auto result = model->run<rzv_model::KeyPointResult>(input);
```

## Dependencies

- ROS2
- OpenCV
- Renesas DRP-AI Runtime
- Memory Manager (MMNgr)