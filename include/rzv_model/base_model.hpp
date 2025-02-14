#pragma once

#include <opencv2/opencv.hpp>
#include <memory>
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
  std::unique_ptr<ModelResult> run(const cv::Mat& input_image);

protected:
  virtual cv::Mat preprocess(const cv::Mat& input_image) = 0;
  virtual cv::Mat inference(const cv::Mat& processed);
  virtual std::unique_ptr<ModelResult> postprocess(const cv::Mat& raw_output) = 0;
  rclcpp::Logger& get_logger()
  {
    return logger_;
  }

private:
  rclcpp::Logger logger_;
};
}  // namespace rzv_model