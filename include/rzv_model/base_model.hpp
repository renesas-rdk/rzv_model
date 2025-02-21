#pragma once

#include <opencv2/opencv.hpp>
#include "rclcpp/rclcpp.hpp"

namespace rzv_model
{
struct ModelResult
{
  virtual ~ModelResult() = default;
  float score = 0.0f;
};

struct ModelInput
{
  cv::Mat original_image;
  cv::Rect roi;
};

class BaseModel
{
public:
  explicit BaseModel();
  virtual ~BaseModel();

  BaseModel(const BaseModel&) = delete;
  BaseModel& operator=(const BaseModel&) = delete;

  std::unique_ptr<ModelResult> run(const ModelInput& input);
  virtual bool load(const std::string& model_path);

protected:
  virtual cv::Mat preprocess(const ModelInput& input);
  virtual cv::Mat inference(const cv::Mat& processed);
  virtual std::unique_ptr<ModelResult> postprocess(const cv::Mat& raw_output) = 0;

  bool is_preprocess_loaded() const;
  rclcpp::Logger& get_logger();

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};
}  // namespace rzv_model