// ********************************************************************************************************************
// Copyright [2025] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
// ********************************************************************************************************************
#pragma once

#include <memory>
#include <opencv2/opencv.hpp>
#include <vector>

#include "rzv_model/base_model.hpp"

// Number of DFL channel (default:16)
#define REG_MAX 16

// Tuning of sigmoid timing for acceleration of CPU DFL and post processing.
//    n = 0: Do sigmoid in DFL (Original implementation)
//    n = 1: Skip sigmoid in DFL and do sigmoid after argmax in post processing. (Reduce the sigmoid time to 1/(NUM_CLASS))
//    n = 2: Skip sigmoid in DFL and do sigmoid after threshold processing in post processing.
//           (Reduce the sigmoid time to the number of the detected bounding box before NMS.)
#define CPU_DFL_SIGMOID_SKIP (2)

namespace rzv_model
{

struct YOLOv8Detection
{
  cv::Rect2f bbox;
  int class_id;
  float confidence;
  bool is_valid = false;
  std::string class_name;
};

struct YOLOv8DetectionResult : public ModelResult
{
  std::vector<YOLOv8Detection> detections;
};

class Yolov8Model : public BaseModel
{
public:
  Yolov8Model();
  virtual ~Yolov8Model();

  void set_class_names(const std::vector<std::string> & class_names);
  void set_confidence_threshold(float threshold);
  void set_iou_threshold(float threshold);

  float get_confidence_threshold() const;
  float get_iou_threshold() const;
  const std::vector<std::string> & get_class_names() const;

  // Usage examples for running the model:
  // 1. Using the templated run method (recommended):
  //    auto result = model->run<rzv_model::YOLOv8DetectionResult>(input);
  //
  // 2. Alternatively, if you're working with the base class:
  //    auto base_result = model->run(input);
  //    auto typed_result = dynamic_cast<rzv_model::YOLOv8DetectionResult*>(base_result.get());

protected:
  cv::Mat preprocess(const ModelInput & input) override;
  cv::Mat fallback_preprocess(const ModelInput & input) override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat> & output_tensors) override;

  void split_output_tensors(
    const std::vector<cv::Mat> & output_tensors, std::vector<cv::Mat> & prediction_tensors,
    std::vector<cv::Mat> & dfl_tensors);

  void postprocess_dfl_predictions(
    std::vector<cv::Mat> & prediction_tensors, std::vector<cv::Mat> & dfl_tensors,
    float * output_buf, int num_classes);

  // Box Processing Functions
  void filter_boxes_nms(std::vector<YOLOv8Detection> & det, int32_t size, float th_nms);
  float overlap(float x1, float w1, float x2, float w2);
  float box_intersection(cv::Rect2f a, cv::Rect2f b);
  float box_union(cv::Rect2f a, cv::Rect2f b);
  float box_iou(cv::Rect2f a, cv::Rect2f b);

private:
  class DFL;
  class Impl;
  std::unique_ptr<Impl> pimpl_;
  std::unique_ptr<DFL> DFL_;
  // Output feature map sizes (width/height) for YOLOv8: 80×80, 40×40, 20×20
  constexpr static size_t num_grids[3] = {80, 40, 20};
  const static size_t num_grid_points =
    num_grids[0] * num_grids[0] + num_grids[1] * num_grids[1] + num_grids[2] * num_grids[2];
  constexpr static size_t num_80_out = num_grids[0] * num_grids[0];
  constexpr static size_t num_40_out = num_grids[1] * num_grids[1];
  constexpr static size_t num_20_out = num_grids[2] * num_grids[2];
};

class Yolov8Model::DFL
{
public:
  double sigmoid(double x);
  void dfl_process(const cv::Mat dfl_tensors, float * dfl_all_out);
  void sigmoid_process(const cv::Mat prediction_tensors, float * sigmoid_all_out);

private:
  void softmax(const float * input, int size, float * output);
  float stage_conv(const float * input, int size);
  float * stage_add_0(float * arr, int32_t h, int32_t w);
  float * stage_add_1(float * arr, int32_t h, int32_t w);
  float * stage_sub_0(float * arr, int32_t h, int32_t w);
  float * stage_sub_1(float * arr, int32_t h, int32_t w);
};

}  // namespace rzv_model
