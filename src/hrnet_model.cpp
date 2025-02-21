#include "rzv_model/hrnet_model.hpp"

namespace rzv_model
{

HRNetModel::HRNetModel() : BaseModel(), input_size_(input_width_, input_height_)
{
  RCLCPP_INFO(get_logger(), "HRNet model initialized");
}

HRNetModel::~HRNetModel() = default;

std::unique_ptr<ModelResult> HRNetModel::postprocess(const cv::Mat& raw_output)
{
  auto result = std::make_unique<KeyPointResult>();

  // Process each joint heatmap
  for (int joint = 0; joint < num_joints_; ++joint)
  {
    cv::Mat heatmap(raw_output.size[0], raw_output.size[1], CV_32FC1,
                    (float*)raw_output.data + joint * raw_output.size[0] * raw_output.size[1]);

    double minVal, maxVal;
    cv::Point minLoc, maxLoc;
    cv::minMaxLoc(heatmap, &minVal, &maxVal, &minLoc, &maxLoc);

    if (maxVal > confidence_threshold_)
    {
      KeyPoint kp;
      // Convert back to original image coordinates
      kp.x = (maxLoc.x * 4 - offset_.x) / scale_factor_;
      kp.y = (maxLoc.y * 4 - offset_.y) / scale_factor_;
      kp.confidence = static_cast<float>(maxVal);
      kp.class_id = joint;
      result->keypoints.push_back(kp);
    }
  }

  return result;
}

}  // namespace rzv_model