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

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "spdlog/cfg/env.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "spdlog/spdlog.h"

namespace rzv_model
{

class DrpScheduler;

struct ModelInput
{
  cv::Mat original_image;
  cv::Rect roi;
};

struct ModelResult
{
  virtual ~ModelResult() = default;
  float score = 0.0f;
  float preprocess_ms = 0.0f;
  float inference_ms = 0.0f;
  float postprocess_ms = 0.0f;
};
struct KeyPoint
{
  float x;
  float y;
  float confidence;
  int class_id;
};

struct KeyPointResult : public ModelResult
{
  std::vector<KeyPoint> keypoints;
};

struct ModelShapeInfo
{
  std::vector<int64_t> input_shape;
  std::string input_dtype;
  std::vector<std::vector<int64_t>> output_shapes;
  std::vector<std::string> output_dtypes;

  int input_height() const
  {
    return input_shape.size() >= 3 ? static_cast<int>(input_shape[2]) : 0;
  }

  int input_width() const { return input_shape.size() >= 4 ? static_cast<int>(input_shape[3]) : 0; }

  int input_channels() const
  {
    return input_shape.size() >= 2 ? static_cast<int>(input_shape[1]) : 0;
  }
};

class BaseModel
{
public:
  explicit BaseModel();
  virtual ~BaseModel();
  BaseModel(const BaseModel &) = delete;
  BaseModel & operator=(const BaseModel &) = delete;

  bool load(const std::string & model_path);
  bool is_loaded() const;
  const ModelShapeInfo & get_shape_info() const;

  // Select channel order produced by preprocessing and expected by the network.
  // Defaults to RGB; set true for models trained on BGR input.
  void set_bgr_input(bool bgr);
  bool get_bgr_input() const;

  template <typename ResultType>
  std::unique_ptr<ResultType> run(const ModelInput & input)
  {
    std::unique_ptr<ModelResult> base_result = predict(input);
    if (!base_result) {
      return nullptr;
    }
    ResultType * typed_result = dynamic_cast<ResultType *>(base_result.get());
    if (!typed_result) {
      return nullptr;
    }
    std::unique_ptr<ResultType> result(static_cast<ResultType *>(base_result.release()));
    return result;
  }

protected:
  virtual std::string get_default_model_path() const;
  virtual void extract_model_specific_shapes(const ModelShapeInfo & shape_info);

  virtual cv::Mat preprocess(const ModelInput & input);
  virtual cv::Mat fallback_preprocess(const ModelInput & input);
  virtual bool get_letterbox_center_align() const { return true; }
  virtual cv::Mat software_preprocess(
    const ModelInput & input, bool imagenet_preprocess = true,
    const std::vector<float> mean = {0.485f, 0.456f, 0.406f},  // Mean for ImageNet models
    const std::vector<float> std =
      {0.229f, 0.224f, 0.225f},  // Standard deviation for ImageNet models
    bool center_align = true);
  virtual std::vector<cv::Mat> inference(const cv::Mat & processed);
  virtual std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat> & output_tensors) = 0;

  std::unique_ptr<ModelResult> predict(const ModelInput & input);
  std::tuple<cv::Mat, float, cv::Rect> letterbox(
    const cv::Mat & im, const cv::Size & new_shape = cv::Size(640, 480),
    const cv::Scalar & color = cv::Scalar(114, 114, 114), bool center_align = true,
    bool do_resize = true);
  bool is_preprocess_loaded() const;
  void set_padding_color(const cv::Scalar & color);
  cv::Point2f map_coordinates_to_original(const cv::Point2f & point);
  cv::Size2f map_size_to_original(const cv::Size2f & size);

  // Logger wrapper methods
  // ERROR level
  template <typename... Args>
  void MODEL_ERROR(fmt::format_string<Args...> fmt, Args &&... args)
  {
    logger()->error(fmt, std::forward<Args>(args)...);
  }

  // WARN level
  template <typename... Args>
  void MODEL_WARN(fmt::format_string<Args...> fmt, Args &&... args)
  {
    logger()->warn(fmt, std::forward<Args>(args)...);
  }

  // INFO level
  template <typename... Args>
  void MODEL_INFO(fmt::format_string<Args...> fmt, Args &&... args)
  {
    logger()->info(fmt, std::forward<Args>(args)...);
  }

  // DEBUG level
  template <typename... Args>
  void MODEL_DEBUG(fmt::format_string<Args...> fmt, Args &&... args)
  {
    logger()->debug(fmt, std::forward<Args>(args)...);
  }

  std::shared_ptr<spdlog::logger> & logger() const;

private:
  friend class DrpScheduler;
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};
}  // namespace rzv_model