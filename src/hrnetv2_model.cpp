#include "rzv_model/hrnetv2_model.hpp"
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
  // Try to find model using environment or package paths
  try
  {
    // First attempt: Use package share directory
    std::string install_dir = ament_index_cpp::get_package_share_directory("rzv_model");
    std::string model_path = install_dir + "/config/models/hrnetv2_hand_landmark";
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
  }
}

cv::Mat HRNetV2Model::preprocess(const ModelInput& input)
{
  // Store ROI for postprocessing
  pimpl_->current_roi = input.roi;

  if (is_preprocess_loaded())
  {
    // Hardware preprocessing path
    return BaseModel::preprocess(input);
  }

  // Software preprocessing path
  return software_preprocess(input);
}

cv::Mat HRNetV2Model::software_preprocess(const ModelInput& input)
{
  // Extract ROI from original image
  cv::Mat roi = input.original_image(input.roi).clone();

  // Use letterbox method from BaseModel for aspect ratio preserving resize
  cv::Mat padded;
  float scale;
  cv::Rect padding;
  std::tie(padded, scale, padding) =
      letterbox(roi, cv::Size(pimpl_->input_width, pimpl_->input_height), cv::Scalar(0, 0, 0),  // Black padding
                true);                                                                          // Center align

  // Store scale and offset for postprocessing
  pimpl_->scale_factor = scale;
  pimpl_->offset = cv::Point2f(padding.x, padding.y);

  // Convert to float32 and normalize to [0,1]
  cv::Mat float_img;
  padded.convertTo(float_img, CV_32F, 1.0 / 255.0);

  // Normalize using ImageNet mean and std
  std::vector<cv::Mat> channels(3);
  cv::split(float_img, channels);
  channels[0] = (channels[0] - 0.485f) / 0.229f;  // B
  channels[1] = (channels[1] - 0.456f) / 0.224f;  // G
  channels[2] = (channels[2] - 0.406f) / 0.225f;  // R

  cv::merge(channels, float_img);

  return float_img;
}

std::unique_ptr<ModelResult> HRNetV2Model::postprocess(const std::vector<cv::Mat>& output_tensors)
{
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