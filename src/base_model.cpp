#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>
#include "rzv_model/base_model.hpp"

#include "platform/PreRuntime.h"
#include "platform/MeraDrpRuntimeWrapper.h"

namespace rzv_model
{

namespace
{
static PreRuntime* g_pre_runtime = new PreRuntime();
static MeraDrpRuntimeWrapper* g_drp_runtime = new MeraDrpRuntimeWrapper();
}  // namespace

BaseModel::BaseModel() : logger_(rclcpp::get_logger("BaseModel"))
{
  RCLCPP_INFO(logger_, "BaseModel initialized");
}

BaseModel::~BaseModel()
{
  RCLCPP_INFO(logger_, "BaseModel destroyed");
}

std::unique_ptr<ModelResult> BaseModel::run(const cv::Mat& input_image)
{
  cv::Mat processed = this->preprocess(input_image);
  auto raw_output = this->inference(processed);
  return this->postprocess(raw_output);
}

cv::Mat BaseModel::inference(const cv::Mat& processed)
{
  // Default implementation
  return processed;
}

}  // namespace rzv_model
