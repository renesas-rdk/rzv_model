#include "rzv_model/hrnet_model.hpp"

namespace rzv_model
{

HRNetModel::HRNetModel() : BaseModel(), input_size_(input_width_, input_height_)
{
  RCLCPP_INFO(get_logger(), "HRNet model initialized");
}

HRNetModel::~HRNetModel() = default;

cv::Mat HRNetModel::preprocess(const ModelInput& input)
{
  // Calculate desired scale to maintain aspect ratio
  float scale_w = static_cast<float>(input_width_) / input.roi.width;
  float scale_h = static_cast<float>(input_height_) / input.roi.height;
  scale_factor_ = std::min(scale_w, scale_h);

  if (is_preprocess_loaded())
  {
    // Hardware preprocessing path - adjust ROI in original image space
    int target_width = static_cast<int>(input_width_ / scale_factor_);
    int target_height = static_cast<int>(input_height_ / scale_factor_);

    // Calculate padding needed in original image space
    int pad_width = target_width - input.roi.width;
    int pad_height = target_height - input.roi.height;

    // Create expanded ROI with desired dimensions
    cv::Rect expanded_roi = input.roi;
    expanded_roi.width = target_width;
    expanded_roi.height = target_height;

    // Calculate initial center-aligned position
    expanded_roi.x = input.roi.x - pad_width / 2;
    expanded_roi.y = input.roi.y - pad_height / 2;

    // Check if ROI exceeds image bounds and adjust while maintaining center alignment
    if (expanded_roi.x < 0)
    {
      int shift = -expanded_roi.x;
      expanded_roi.x = 0;
      // Try to shift right to maintain center alignment
      if (expanded_roi.x + expanded_roi.width + shift <= input.original_image.cols)
      {
        expanded_roi.x += shift;
      }
    }
    if (expanded_roi.y < 0)
    {
      int shift = -expanded_roi.y;
      expanded_roi.y = 0;
      // Try to shift down to maintain center alignment
      if (expanded_roi.y + expanded_roi.height + shift <= input.original_image.rows)
      {
        expanded_roi.y += shift;
      }
    }

    // Final bounds check
    expanded_roi.x = std::min(expanded_roi.x, input.original_image.cols - expanded_roi.width);
    expanded_roi.y = std::min(expanded_roi.y, input.original_image.rows - expanded_roi.height);

    // Calculate actual offset in model input space
    offset_.x = (expanded_roi.x - input.roi.x) * scale_factor_;
    offset_.y = (expanded_roi.y - input.roi.y) * scale_factor_;

    // Store adjusted ROI for postprocessing
    current_roi_ = expanded_roi;

    return BaseModel::preprocess(ModelInput{ input.original_image, expanded_roi });
  }

  // Software preprocessing path - keep existing logic
  current_roi_ = input.roi;

  // Calculate target size maintaining aspect ratio
  int target_width = static_cast<int>(input.roi.width * scale_factor_);
  int target_height = static_cast<int>(input.roi.height * scale_factor_);

  // Calculate padding offsets for final padded image
  offset_.x = (input_width_ - target_width) / 2.0f;
  offset_.y = (input_height_ - target_height) / 2.0f;

  // Software preprocessing path
  // 1. Extract ROI from original image
  cv::Mat roi = input.original_image(input.roi);

  // 2. Resize ROI maintaining aspect ratio
  cv::Mat resized;
  cv::resize(roi, resized, cv::Size(target_width, target_height));

  // 3. Create canvas with padding (black background)
  cv::Mat padded = cv::Mat::zeros(input_height_, input_width_, CV_8UC3);

  // 4. Copy resized image to center of padded canvas
  cv::Rect roi_rect(offset_.x, offset_.y, target_width, target_height);
  resized.copyTo(padded(roi_rect));

  // 5. Convert to float32 and normalize to [0,1]
  cv::Mat float_img;
  padded.convertTo(float_img, CV_32F, 1.0 / 255.0);

  // 6. Normalize using ImageNet mean and std
  std::vector<cv::Mat> channels(3);
  cv::split(float_img, channels);
  channels[0] = (channels[0] - 0.485f) / 0.229f;  // B
  channels[1] = (channels[1] - 0.456f) / 0.224f;  // G
  channels[2] = (channels[2] - 0.406f) / 0.225f;  // R

  cv::merge(channels, float_img);

  return float_img;
}

std::unique_ptr<ModelResult> HRNetModel::postprocess(const cv::Mat& raw_output)
{
  auto result = std::make_unique<KeyPointResult>();

  // HRNet output shape transformations:
  // 1. Original network output: [1, num_joints_, height, width] (NCHW format)
  // 2. After removing batch dimension: [num_joints_, height, width]
  // 3. Flattened input to this function: [1, num_joints_ * height * width] (1D array)
  // 4. Final required shape: [num_joints_, height, width] (3D matrix for processing)

  // Calculate expected dimensions
  const int heatmap_height = output_height_;
  const int heatmap_width = output_width_;

  // Validate total elements matches num_joints * height * width
  const size_t expected_size = num_joints_ * heatmap_height * heatmap_width;
  if (raw_output.empty() || raw_output.total() != expected_size)
  {
    RCLCPP_ERROR(get_logger(), "Invalid input size: Expected %zu elements, got %zu", expected_size, raw_output.total());
    return result;
  }

  // Reshape steps:
  // 1. First reshape: [num_joints_, (height * width)] - 2D matrix where each row is a flattened heatmap
  // 2. Second reshape: Converts each row back to [height, width] when processing individual joints
  cv::Mat reshaped_output(num_joints_, heatmap_height * heatmap_width, CV_32FC1, (void*)raw_output.data);
  reshaped_output = reshaped_output.reshape(1, num_joints_);

  // Process each joint heatmap
  for (int joint = 0; joint < num_joints_; ++joint)
  {
    // Extract single joint heatmap
    cv::Mat heatmap = reshaped_output.row(joint).reshape(1, heatmap_height);

    double minVal, maxVal;
    cv::Point minLoc, maxLoc;
    cv::minMaxLoc(heatmap, &minVal, &maxVal, &minLoc, &maxLoc);

    if (maxVal > confidence_threshold_)
    {
      KeyPoint kp;
      // Convert coordinates: network -> ROI -> original image space
      // 1. Multiply by 4 to account for network's downsampling
      // 2. Subtract offset to handle padding
      // 3. Divide by scale_factor_ to handle input image scaling
      float roi_x = (maxLoc.x * 4 - offset_.x) / scale_factor_;
      float roi_y = (maxLoc.y * 4 - offset_.y) / scale_factor_;

      // Add ROI offset to get coordinates in original image
      kp.x = roi_x + current_roi_.x;
      kp.y = roi_y + current_roi_.y;
      kp.confidence = static_cast<float>(maxVal);
      kp.class_id = joint;
      result->keypoints.push_back(kp);
    }
  }

  return result;
}

}  // namespace rzv_model