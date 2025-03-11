#include "rzv_model/hrnet_model.hpp"
#include <ament_index_cpp/get_package_prefix.hpp>

namespace rzv_model
{

class HRNetModel::Impl
{
public:
  int input_height = 256;
  int input_width = 256;
  int num_joints = 21;
  int output_height = 64;
  int output_width = 64;
  float confidence_threshold = 0.3f;

  cv::Rect current_roi;
  float scale_factor;
  cv::Point2f offset;
};

HRNetModel::HRNetModel() : BaseModel(), pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(get_logger(), "HRNet model instance created with default settings");
}

HRNetModel::~HRNetModel() = default;

std::string HRNetModel::get_default_model_path() const
{
  // Try to find model using environment or package paths
  try
  {
    // First attempt: Use package share directory
    std::string install_dir = ament_index_cpp::get_package_prefix("rzv_model");
    std::string model_path = install_dir + "/lib/rzv_model/config/models/hrnetv2";
    return model_path;
  }
  catch (const std::exception& e)
  {
    // Don't try to log from a const method that gets called during static/global initialization
    // This can cause issues with rclcpp logger not being fully initialized yet
    // RCLCPP_WARN(get_logger(), "Failed to find model using package prefix: %s", e.what());
    return "";
  }

  // Fallback to empty string if all methods fail
  return "";
}

void HRNetModel::extract_model_specific_shapes(const ModelShapeInfo& shape_info)
{
  // Try to extract input dimensions from the input shape
  if (!shape_info.input_shape.empty())
  {
    int input_channels = shape_info.input_channels();
    pimpl_->input_height = shape_info.input_height();
    pimpl_->input_width = shape_info.input_width();

    RCLCPP_INFO(get_logger(), "Extracted HRNet input parameters: %dx%dx%d", input_channels, pimpl_->input_width,
                pimpl_->input_height);
  }

  // Try to extract num_joints and output dimensions from the output shapes
  if (!shape_info.output_shapes.empty())
  {
    const auto& output_shape = shape_info.output_shapes[0];

    // For HRNet, output shape is typically [batch, num_joints, height, width]
    if (output_shape.size() >= 4)
    {
      pimpl_->num_joints = output_shape[1];
      pimpl_->output_height = output_shape[2];
      pimpl_->output_width = output_shape[3];

      RCLCPP_INFO(get_logger(), "Extracted HRNet output parameters: num_joints=%d, output_size=%dx%d",
                  pimpl_->num_joints, pimpl_->output_width, pimpl_->output_height);
    }
  }
}

cv::Mat HRNetModel::preprocess(const ModelInput& input)
{
  // Calculate desired scale to maintain aspect ratio
  float scale_w = static_cast<float>(pimpl_->input_width) / input.roi.width;
  float scale_h = static_cast<float>(pimpl_->input_height) / input.roi.height;
  pimpl_->scale_factor = std::min(scale_w, scale_h);

  if (is_preprocess_loaded())
  {
    // Hardware preprocessing path - adjust ROI in original image space
    int target_width = static_cast<int>(pimpl_->input_width / pimpl_->scale_factor);
    int target_height = static_cast<int>(pimpl_->input_height / pimpl_->scale_factor);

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
    pimpl_->offset.x = (expanded_roi.x - input.roi.x) * pimpl_->scale_factor;
    pimpl_->offset.y = (expanded_roi.y - input.roi.y) * pimpl_->scale_factor;

    // Store adjusted ROI for postprocessing
    pimpl_->current_roi = expanded_roi;

    return BaseModel::preprocess(ModelInput{ input.original_image, expanded_roi });
  }

  // Software preprocessing path - keep existing logic
  pimpl_->current_roi = input.roi;

  // Calculate target size maintaining aspect ratio
  int target_width = static_cast<int>(input.roi.width * pimpl_->scale_factor);
  int target_height = static_cast<int>(input.roi.height * pimpl_->scale_factor);

  // Calculate padding offsets for final padded image
  pimpl_->offset.x = (pimpl_->input_width - target_width) / 2.0f;
  pimpl_->offset.y = (pimpl_->input_height - target_height) / 2.0f;

  // Software preprocessing path
  // 1. Extract ROI from original image
  cv::Mat roi = input.original_image(input.roi);

  // 2. Resize ROI maintaining aspect ratio
  cv::Mat resized;
  cv::resize(roi, resized, cv::Size(target_width, target_height));

  // 3. Create canvas with padding (black background)
  cv::Mat padded = cv::Mat::zeros(pimpl_->input_height, pimpl_->input_width, CV_8UC3);

  // 4. Copy resized image to center of padded canvas
  cv::Rect roi_rect(pimpl_->offset.x, pimpl_->offset.y, target_width, target_height);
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
  result->keypoints.resize(pimpl_->num_joints);

  // HRNet output shape transformations:
  // 1. Original network output: [1, num_joints_, height, width] (NCHW format)
  // 2. After removing batch dimension: [num_joints_, height, width]
  // 3. Flattened input to this function: [1, num_joints_ * height * width] (1D array)
  // 4. Final required shape: [num_joints_, height, width] (3D matrix for processing)

  // Calculate expected dimensions
  const int heatmap_height = pimpl_->output_height;
  const int heatmap_width = pimpl_->output_width;

  // Validate total elements matches num_joints * height * width
  const size_t expected_size = pimpl_->num_joints * heatmap_height * heatmap_width;
  if (raw_output.empty() || raw_output.total() != expected_size)
  {
    RCLCPP_ERROR(get_logger(), "Invalid input size: Expected %zu elements, got %zu", expected_size, raw_output.total());
    return result;
  }

  // Reshape steps:
  // 1. First reshape: [num_joints_, (height * width)] - 2D matrix where each row is a flattened heatmap
  // 2. Second reshape: Converts each row back to [height, width] when processing individual joints
  cv::Mat reshaped_output(pimpl_->num_joints, heatmap_height * heatmap_width, CV_32FC1, (void*)raw_output.data);
  reshaped_output = reshaped_output.reshape(1, pimpl_->num_joints);

  // Process each joint heatmap
  float lowest_score = 1.0f;
  for (int joint = 0; joint < pimpl_->num_joints; ++joint)
  {
    // Create keypoint with default invalid state
    KeyPoint& kp = result->keypoints[joint];
    kp.class_id = joint;
    kp.is_valid = false;
    kp.confidence = 0.0f;

    // Extract single joint heatmap
    cv::Mat heatmap = reshaped_output.row(joint).reshape(1, heatmap_height);

    double min_val, max_val;
    cv::Point min_loc, max_loc;
    cv::minMaxLoc(heatmap, &min_val, &max_val, &min_loc, &max_loc);

    if (max_val > pimpl_->confidence_threshold)
    {
      // Add sub-pixel refinement if point isn't at border
      float refined_x = max_loc.x;
      float refined_y = max_loc.y;
      if (max_loc.x > 0 && max_loc.x < (heatmap_width - 1) && max_loc.y > 0 && max_loc.y < (heatmap_height - 1))
      {
        float diff_x = heatmap.at<float>(max_loc.y, max_loc.x + 1) - heatmap.at<float>(max_loc.y, max_loc.x - 1);
        float diff_y = heatmap.at<float>(max_loc.y + 1, max_loc.x) - heatmap.at<float>(max_loc.y - 1, max_loc.x);

        refined_x += (diff_x > 0 ? 0.25f : -0.25f);
        refined_y += (diff_y > 0 ? 0.25f : -0.25f);
      }

      // Convert coordinates using refined positions
      float roi_x = (refined_x * 4 - pimpl_->offset.x) / pimpl_->scale_factor;
      float roi_y = (refined_y * 4 - pimpl_->offset.y) / pimpl_->scale_factor;

      // Add ROI offset to get coordinates in original image
      kp.x = roi_x + pimpl_->current_roi.x;
      kp.y = roi_y + pimpl_->current_roi.y;
      kp.confidence = static_cast<float>(max_val);
      kp.is_valid = true;

      lowest_score = std::min(lowest_score, kp.confidence);
    }
  }

  // Only consider valid keypoints for overall score
  if (std::any_of(result->keypoints.begin(), result->keypoints.end(), [](const KeyPoint& kp) { return kp.is_valid; }))
  {
    result->score = lowest_score;
  }
  else
  {
    result->score = 0.0f;  // No valid keypoints found
  }

  return result;
}

}  // namespace rzv_model