#pragma once

#include <opencv2/opencv.hpp>
#include "rclcpp/rclcpp.hpp"

namespace rzv_model
{
struct ModelResult
{
  virtual ~ModelResult() = default;
};

class BaseModel
{
public:
  explicit BaseModel();
  virtual ~BaseModel();

  // Prevent copying
  BaseModel(const BaseModel&) = delete;
  BaseModel& operator=(const BaseModel&) = delete;

  std::unique_ptr<ModelResult> run(const cv::Mat& input_image);
  virtual bool load(const std::string& model_path);

protected:
  virtual cv::Mat preprocess(const cv::Mat& input_image) = 0;
  virtual cv::Mat inference(const cv::Mat& processed);
  virtual std::unique_ptr<ModelResult> postprocess(const cv::Mat& raw_output) = 0;
  rclcpp::Logger& get_logger();

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};
}  // namespace rzv_model