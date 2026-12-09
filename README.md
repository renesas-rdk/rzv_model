# RZV Model

A C++ package providing AI model abstractions and implementations for Renesas RZ/V MPU platforms.

## Overview

This package serves as a base model framework, offering shared components and utilities for developing and extending additional models.

Implements a base-model framework with shared components for building and extending AI models, using DRP-AI acceleration to enable high power‑efficiency inference that current AI technology cannot support.

DRP-AI consists of AI-MAC (multiply-accumulate processor) and DRP (reconfigurable processor). AI processing can be executed at high speed by assigning AI-MAC for operations on the convolution layer and fully connected layer, and DRP for other complex processing such as preprocessing and pooling layer.

## Features

### Base Framework
- Abstracted model interface with hardware acceleration support
- Common preprocessing and postprocessing utilities
- DRP-AI runtime integration (DRP-AI runtime of RUHMI MPU DRP-AI3, `src/platform/DrpAiRuntimeWrapper.cpp`)
- Support for YUV422 and RGB image formats

## Architecture

The package follows a modular architecture:
- Base Model: `BaseModel` class providing common functionality
- Model-specific implementations inheriting from base classes
- Utility functions for image processing and data conversion

## Model Files

`rzv_model` loads models compiled with RUHMI MPU DRP-AI3. Models compiled with
DRP-AI TVM (`mera.plan`, `deploy.so`) are not supported.

A model folder needs only the files that the runtime reads:

```text
my_model/
├── addr_map.txt
├── aimac_cmd.bin
├── aimac_desc.bin
├── aimac_param_cmd.bin
├── aimac_param_desc.bin
├── data_in_list.txt
├── data_out_list.txt
├── drp_config.mem
├── drp_desc.bin
├── drp_param.bin
├── drp_param_info.txt
├── prepost_auto.yaml
├── weight.bin
└── preprocess/          # optional; CPU pre-processing is used without it
    ├── addr_map.txt
    ├── aimac_cmd.bin
    ├── aimac_desc.bin
    ├── aimac_param_cmd.bin
    ├── aimac_param_desc.bin
    ├── drp_config.mem
    ├── drp_desc.bin
    ├── drp_param.bin
    ├── drp_param_info.txt
    └── weight.bin
```

The other files that the compiler writes (`addr_map.yaml`, `drp_lib_info.txt`,
`drp_param.txt`, `<model>_addr_map.txt`, `preprocess/preprocess.yaml`, and the
`.png`/`.xlsx` reports) are not needed at runtime.

Each model and its pre-processing are placed in the DRP-AI memory area at
16 MB-aligned addresses, based on `addr_map.txt`. All models of one process
must fit in this area (512 MB with the default RZ/V2H RDK device tree).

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

### Model Logging

This package provides logging function to facilitate debugging and information output at runtime with [spdlog library](https://github.com/gabime/spdlog).

By default, the logging level is set to `info`. You can change the logging level by setting the `SPDLOG_LEVEL` environment variable to one of the following levels: `trace`, `debug`, `info`, `warn`, `err`, `critical`, or `off`.

For example, to set the logging level to `debug`, you can use the following command in your terminal before running your application:

```bash
export SPDLOG_LEVEL=debug
```

The following code snippet demonstrates how to use the logging functionality:

```cpp
#include "rzv_model/base_model.hpp"

MODEL_INFO("This is an info message.");
// Output: [info] This is an info message.

MODEL_DEBUG("This is a debug message with value: {}", 42);
// Output: [debug] This is a debug message with value: 42

MODEL_WARN("This is a warning message with more details: {}", "additional info");
// Output: [warning] This is a warning message with more details: additional info

MODEL_ERROR("This is an error message with error code: {}", -1);
// Output: [error] This is an error message with error code: -1
```

### Model benchmarking

The result of inference contains the time taken for each stage of the model execution, which can be used for benchmarking and performance analysis.

```cpp
auto result = model->run<rzv_model::DetectionResult>(input);
std::cout << "Preprocessing time: " << result->preprocess_ms << " ms" << std::endl;
std::cout << "Inference time: " << result->inference_ms << " ms" << std::endl;
std::cout << "Postprocessing time: " << result->postprocess_ms << " ms" << std::endl;
```

## ROS2 Integration
This package optionally provides a CMake integration module to simplify usage in ROS2
packages. When enabled, the exported CMake files allow other ROS2 nodes to link against
this model framework using `find_package(rzv_model)` and `ament_target_dependencies`.

It can also be built as a standalone C++ library using
make or CMake when ROS2 dependencies.

## Dependencies

- OpenCV
- DRP-AI driver (`/dev/drpai0`); the DRP-AI runtime of RUHMI MPU DRP-AI3 is built into the package
- Memory Manager (MMNgr)