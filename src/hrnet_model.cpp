#include "rzv_model/hrnet_model.hpp"

namespace rzv_model
{

HRNetModel::HRNetModel() : BaseModel(), input_size_(input_width_, input_height_)
{
  RCLCPP_INFO(get_logger(), "HRNet model initialized");
}

HRNetModel::~HRNetModel() = default;

cv::Mat HRNetModel::preprocess(const cv::Mat& input_image)
{
  cv::Mat resized;
  float scale_x = static_cast<float>(input_width_) / input_image.cols;
  float scale_y = static_cast<float>(input_height_) / input_image.rows;
  scale_factor_ = std::min(scale_x, scale_y);

  int scaled_width = static_cast<int>(input_image.cols * scale_factor_);
  int scaled_height = static_cast<int>(input_image.rows * scale_factor_);

  cv::resize(input_image, resized, cv::Size(scaled_width, scaled_height));

  // Calculate padding
  int pad_left = (input_width_ - scaled_width) / 2;
  int pad_top = (input_height_ - scaled_height) / 2;
  offset_ = cv::Point2f(pad_left, pad_top);

  // Create canvas and place the resized image
  cv::Mat canvas = cv::Mat::zeros(input_size_, CV_8UC3);
  resized.copyTo(canvas(cv::Rect(pad_left, pad_top, scaled_width, scaled_height)));

  // Normalize
  cv::Mat float_mat;
  canvas.convertTo(float_mat, CV_32F, 1.0 / 255.0);

  // Normalize with mean and std
  std::vector<float> mean = { 0.485f, 0.456f, 0.406f };
  std::vector<float> std = { 0.229f, 0.224f, 0.225f };
  std::vector<cv::Mat> channels(3);
  cv::split(float_mat, channels);

  for (int i = 0; i < 3; ++i)
  {
    channels[i] = (channels[i] - mean[i]) / std[i];
  }

  cv::merge(channels, float_mat);
  return float_mat;
}

cv::Mat HRNetModel::inference(const cv::Mat& processed)
{
  // Override base class implementation
  cv::Mat heatmaps(cv::Size(input_width_ / 4, input_height_ / 4), CV_32FC3, cv::Scalar(0));
  return heatmaps;
}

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