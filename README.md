# RZV Model

A C++ package providing AI model abstractions and implementations for Renesas RZ/V MPU platforms. This package implements various models for computer vision tasks using the DRP-AI accelerator.

## Overview

This package serves as a base model framework, offering shared components and utilities for developing and extending additional models.

## Features

### Base Framework
- Abstracted model interface with hardware acceleration support
- Common preprocessing and postprocessing utilities
- DRP-AI runtime integration
- Support for YUV422 and RGB image formats

## Architecture

The package follows a modular architecture:
- Base Model: `BaseModel` class providing common functionality
- Model-specific implementations inheriting from base classes
- Utility functions for image processing and data conversion

## Usage

### Model Loading and Inference
```cpp

// Detection is a generic data structure representing the output
// of any custom detection model.
struct Detection
{
    // Custom model output should be defined here by the user.
};

struct DetectionResult : public ModelResult
{
  std::vector<Detection> detections;
};

class CustomModel : public BaseModel
{
public:
  CustomModel();
  virtual ~CustomModel();
  // Usage example for any custom model in this framework:
  //
  // 1. Recommended: typed inference using the templated run() API
  //      auto result = model->run<rzv_model::DetectionResult>(input);
  //
  // 2. Generic usage through BaseModel pointer:
  //      auto base = model->run(input);
  //      auto typed = dynamic_cast<rzv_model::DetectionResult*>(base.get());
  //
  // All custom models follow this same execution pattern.

protected:
  cv::Mat preprocess(const ModelInput & input) override;
  cv::Mat fallback_preprocess(const ModelInput & input) override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat> & output_tensors) override;

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};
```

## ROS2 Integration
This package optionally provides a CMake integration module to simplify usage in ROS2
packages. When enabled, the exported CMake files allow other ROS2 nodes to link against
this model framework using `find_package(rzv_model)` and `ament_target_dependencies`.

It can also be built as a standalone C++ library using
make or CMake when ROS2 dependencies (ament and other ROS packages) are removed.

## Dependencies

- OpenCV
- Renesas DRP-AI Runtime
- Memory Manager (MMNgr)