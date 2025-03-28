#include "rzv_model/hrnetv2_model.hpp"
#include "rzv_model/utils.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>

namespace rzv_model
{

class HRNetV2Model::Impl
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

HRNetV2Model::HRNetV2Model() : BaseModel(), pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(get_logger(), "HRNetV2 model instance created with default settings");
}

HRNetV2Model::~HRNetV2Model() = default;

std::string HRNetV2Model::get_default_model_path() const
{
  // Base implementation returns an empty string
  // Derived classes should override this to provide a default path
  return "";
}

void HRNetV2Model::set_confidence_threshold(float threshold)
{
  if (threshold >= 0.0f && threshold <= 1.0f)
  {
    pimpl_->confidence_threshold = threshold;
    RCLCPP_INFO(get_logger(), "Set confidence threshold to %.2f", threshold);
  }
  else
  {
    RCLCPP_WARN(get_logger(), "Invalid confidence threshold: %.2f (must be between 0.0 and 1.0)", threshold);
  }
}

void HRNetV2Model::extract_model_specific_shapes(const ModelShapeInfo& shape_info)
{
  if (!shape_info.input_shape.empty())
  {
    pimpl_->input_height = shape_info.input_height();
    pimpl_->input_width = shape_info.input_width();
  }

  if (!shape_info.output_shapes.empty())
  {
    const auto& output_shape = shape_info.output_shapes[0];

    // For HRNetV2, output shape is typically [batch, num_joints, height, width]
    if (output_shape.size() >= 4)
    {
      pimpl_->num_joints = output_shape[1];
      pimpl_->output_height = output_shape[2];
      pimpl_->output_width = output_shape[3];
    }
    else if (output_shape.size() == 3)
    {
      // If output shape is [num_joints, height, width]
      pimpl_->num_joints = output_shape[0];
      pimpl_->output_height = output_shape[1];
      pimpl_->output_width = output_shape[2];
    }
    else
    {
      RCLCPP_ERROR(get_logger(), "Unexpected output shape size: %zu", output_shape.size());
    }
  }
}

cv::Mat HRNetV2Model::preprocess(const ModelInput& input)
{
  return BaseModel::preprocess(input);
}

cv::Mat HRNetV2Model::software_preprocess(const ModelInput& input)
{
  // Extract the ROI
  cv::Mat img = input.original_image(input.roi).clone();
  cv::Size target_size(get_shape_info().input_width(), get_shape_info().input_height());

  // Convert from YUV422 (YUYV) to RGB if needed
  cv::Mat rgb_img;
  if (img.type() == CV_8UC2)  // YUV422 format has 2 channels
  {
    cv::Mat bgr_img;
    cv::cvtColor(img, bgr_img, cv::COLOR_YUV2BGR_YUYV);
    cv::cvtColor(bgr_img, rgb_img, cv::COLOR_BGR2RGB);
  }
  else if (img.type() == CV_8UC3)
  {
    cv::cvtColor(img, rgb_img, cv::COLOR_BGR2RGB);
  }
  else
  {
    RCLCPP_ERROR(get_logger(), "Unsupported image format: type=%d", img.type());
    return cv::Mat();
  }

  // Use letterbox to resize and pad the image
  float ratio;
  cv::Rect padding;
  cv::Mat img_resized;
  std::tie(img_resized, ratio, padding) = letterbox(rgb_img, target_size);

  // Convert to float32 and normalize to [0,1]
  img_resized.convertTo(img_resized, CV_32F, 1.0 / 255.0);

  // Normalize using ImageNet mean and std
  std::vector<cv::Mat> channels(3);
  cv::split(img_resized, channels);
  channels[0] = (channels[0] - 0.485f) / 0.229f;  // B
  channels[1] = (channels[1] - 0.456f) / 0.224f;  // G
  channels[2] = (channels[2] - 0.406f) / 0.225f;  // R

  // Create the final preprocessed image as float32
  cv::Mat preprocessed(1, 3 * target_size.height * target_size.width, CV_32F);
  float* preprocessed_ptr = preprocessed.ptr<float>();

  // Transpose from HWC to CHW format
  for (int c = 0; c < 3; c++)
  {
    memcpy(preprocessed_ptr + c * target_size.height * target_size.width, channels[c].data,
           target_size.height * target_size.width * sizeof(float));
  }

  return preprocessed;
}

std::unique_ptr<ModelResult> HRNetV2Model::postprocess(const std::vector<cv::Mat>& output_tensors)
{
  // HRNetV2 output explanation:
  // - Output is typically a single tensor with heatmaps for each keypoint
  // - Format: [batch, num_joints, height, width] or [num_joints, height, width]
  // - Each channel represents a heatmap for a specific body joint
  // - Higher values in the heatmap indicate higher confidence for joint location

  auto result = std::make_unique<KeyPointResult>();
  result->keypoints.resize(pimpl_->num_joints);

  // Check if we have any output tensors
  if (output_tensors.empty())
  {
    RCLCPP_ERROR(get_logger(), "No output tensors received from model");
    return result;
  }

  // For HRNetV2, we typically have a single output tensor with heatmaps
  const cv::Mat& heatmaps = output_tensors[0];

  // Calculate expected dimensions
  const int heatmap_height = pimpl_->output_height;
  const int heatmap_width = pimpl_->output_width;

  // Validate the shape of the tensor
  if (heatmaps.empty())
  {
    RCLCPP_ERROR(get_logger(), "Empty heatmaps tensor");
    return result;
  }

  RCLCPP_DEBUG(get_logger(), "Processing heatmaps tensor with dims=%d", heatmaps.dims);

  // Process each joint heatmap
  float lowest_score = 1.0f;
  for (int joint = 0; joint < pimpl_->num_joints; ++joint)
  {
    // Create keypoint with default invalid state
    KeyPoint& kp = result->keypoints[joint];
    kp.class_id = joint;
    kp.is_valid = false;
    kp.confidence = 0.0f;

    // Extract single joint heatmap - the tensor is already properly reshaped by base_model
    cv::Mat heatmap;

    if (heatmaps.dims == 4 && joint < heatmaps.size[1])
    {
      // If 4D tensor [batch, joints, height, width], extract the correct slice
      heatmap = cv::Mat(heatmap_height, heatmap_width, CV_32F);
      // Extract the 2D heatmap from the 4D tensor
      const float* src_ptr = heatmaps.ptr<float>(0, joint);
      float* dst_ptr = heatmap.ptr<float>();
      std::memcpy(dst_ptr, src_ptr, heatmap_height * heatmap_width * sizeof(float));
    }
    else if (heatmaps.dims == 3 && joint < heatmaps.size[0])
    {
      // If 3D tensor [joints, height, width], extract the correct slice
      heatmap = cv::Mat(heatmap_height, heatmap_width, CV_32F, (void*)heatmaps.ptr<float>(joint));
    }
    else
    {
      RCLCPP_ERROR(get_logger(), "Unexpected heatmap tensor format: dims=%d", heatmaps.dims);
      continue;
    }

    // Find the location with maximum confidence in the heatmap
    double min_val, max_val;
    cv::Point min_loc, max_loc;
    cv::minMaxLoc(heatmap, &min_val, &max_val, &min_loc, &max_loc);

    // Only consider keypoints above the confidence threshold
    if (max_val > pimpl_->confidence_threshold)
    {
      // Add sub-pixel refinement if point isn't at border
      float refined_x = max_loc.x;
      float refined_y = max_loc.y;
      if (max_loc.x > 0 && max_loc.x < (heatmap_width - 1) && max_loc.y > 0 && max_loc.y < (heatmap_height - 1))
      {
        // Compute sub-pixel location by analyzing neighboring pixel differences
        float diff_x = heatmap.at<float>(max_loc.y, max_loc.x + 1) - heatmap.at<float>(max_loc.y, max_loc.x - 1);
        float diff_y = heatmap.at<float>(max_loc.y + 1, max_loc.x) - heatmap.at<float>(max_loc.y - 1, max_loc.x);

        refined_x += (diff_x > 0 ? 0.25f : -0.25f);
        refined_y += (diff_y > 0 ? 0.25f : -0.25f);
      }

      // Scale point from heatmap dimensions to input dimensions
      // Note: Scale factor of 4 is used because heatmap is typically 1/4 the size of the input
      float x = refined_x * 4;
      float y = refined_y * 4;

      // Map coordinates back to original image space using the same function as YOLOX
      cv::Point2f mapped_point = map_coordinates_to_original(cv::Point2f(x, y));

      // Set the keypoint properties
      kp.x = mapped_point.x;
      kp.y = mapped_point.y;
      kp.confidence = static_cast<float>(max_val);
      kp.is_valid = true;

      RCLCPP_DEBUG(get_logger(), "Detected keypoint %d at (%.1f, %.1f) with confidence %.2f", joint, kp.x, kp.y,
                   kp.confidence);

      lowest_score = std::min(lowest_score, kp.confidence);
    }
    else
    {
      RCLCPP_DEBUG(get_logger(), "Keypoint %d below threshold (%.2f < %.2f)", joint, max_val,
                   pimpl_->confidence_threshold);
    }
  }

  // Only consider valid keypoints for overall score
  if (std::any_of(result->keypoints.begin(), result->keypoints.end(), [](const KeyPoint& kp) { return kp.is_valid; }))
  {
    result->score = lowest_score;
    RCLCPP_DEBUG(get_logger(), "Found valid keypoints with overall score: %.2f", result->score);
  }
  else
  {
    result->score = 0.0f;  // No valid keypoints found
    RCLCPP_DEBUG(get_logger(), "No valid keypoints found above threshold");
  }

  return result;
}

}  // namespace rzv_model