// ********************************************************************************************************************
// Copyright [2025] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
// ********************************************************************************************************************
#include "rzv_model/rtmpose_model.hpp"

#include "rzv_model/utils.hpp"

namespace rzv_model
{

class RTMPoseModel::Impl
{
public:
  // Input dimensions
  int input_height = 256;
  int input_width = 192;
  int num_joints = 17;  // Default for COCO dataset

  // SimCC specific parameters
  int simcc_split_ratio = 2;  // Ratio between the number of joints and the total output channels
  int x_channel_offset = 0;   // Starting index for x-coordinate channels
  int y_channel_offset = 0;   // Starting index for y-coordinate channels
  int simcc_x_size = 192;     // Width of x-axis classification range
  int simcc_y_size = 256;     // Height of y-axis classification range
};

RTMPoseModel::RTMPoseModel() : BaseModel(), pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(get_logger(), "RTMPose SimCC model instance created with default settings");
}

RTMPoseModel::~RTMPoseModel() = default;

std::string RTMPoseModel::get_default_model_path() const
{
  // Derived classes should override this to provide a default path
  return "";
}

void RTMPoseModel::extract_model_specific_shapes(const ModelShapeInfo & shape_info)
{
  // Set input dimensions from input shape
  if (!shape_info.input_shape.empty()) {
    pimpl_->input_height = shape_info.input_height();
    pimpl_->input_width = shape_info.input_width();
  }

  // Process output shapes if available
  if (!shape_info.output_shapes.empty()) {
    const auto & output_shape = shape_info.output_shapes[0];

    if (output_shape.size() >= 3) {
      if (shape_info.output_shapes.size() >= 2) {
        // Dual tensor format: separate x and y tensors
        pimpl_->num_joints = output_shape[1];
        pimpl_->simcc_x_size = output_shape[2];

        if (shape_info.output_shapes.size() > 1 && shape_info.output_shapes[1].size() >= 3) {
          pimpl_->simcc_y_size = shape_info.output_shapes[1][2];
        }
      } else {
        // Single tensor format
        int total_channels = output_shape[1];
        pimpl_->num_joints = total_channels / pimpl_->simcc_split_ratio;

        // Set SimCC dimensions based on tensor shape
        if (output_shape.size() > 3) {
          pimpl_->simcc_x_size = output_shape[2];
          pimpl_->simcc_y_size = output_shape[3];
        } else {
          pimpl_->simcc_x_size = output_shape[2];
          pimpl_->simcc_y_size = output_shape[2];
        }

        // Set offsets for accessing data in the single tensor
        pimpl_->x_channel_offset = 0;
        pimpl_->y_channel_offset = pimpl_->num_joints;
      }

      RCLCPP_INFO(
        get_logger(), "SimCC dimensions: x_size=%d, y_size=%d, num_joints=%d", pimpl_->simcc_x_size,
        pimpl_->simcc_y_size, pimpl_->num_joints);
    } else {
      RCLCPP_ERROR(get_logger(), "Unexpected output shape size: %zu", output_shape.size());
    }
  }
}

cv::Mat RTMPoseModel::preprocess(const ModelInput & input) { return BaseModel::preprocess(input); }

cv::Mat RTMPoseModel::fallback_preprocess(const ModelInput & input)
{
  return BaseModel::software_preprocess(input, true);
}

std::unique_ptr<ModelResult> RTMPoseModel::postprocess(const std::vector<cv::Mat> & output_tensors)
{
  // RTMPose SimCC output explanation:
  // - Instead of 2D heatmaps, SimCC uses 1D heatmaps (vectors) for x and y coordinates
  // - Format: [batch, 2*num_joints, width|height] where:
  //   - First num_joints channels are 1D heatmaps for x-coordinates (width-sized vectors)
  //   - Second num_joints channels are 1D heatmaps for y-coordinates (height-sized vectors)
  // - Or it could be split into two tensors:
  //   - [batch, num_joints, width] for x-coordinates
  //   - [batch, num_joints, height] for y-coordinates

  auto result = std::make_unique<KeyPointResult>();
  result->keypoints.resize(pimpl_->num_joints);

  // Validation checks
  if (output_tensors.empty()) {
    RCLCPP_ERROR(get_logger(), "No output tensors received from model");
    return result;
  }

  const cv::Mat & main_output = output_tensors[0];
  if (main_output.empty()) {
    RCLCPP_ERROR(get_logger(), "Empty main output tensor");
    return result;
  }

  bool has_separate_tensors = (output_tensors.size() >= 2);
  RCLCPP_DEBUG(get_logger(), "Processing SimCC tensor with dims=%d", main_output.dims);

  // Process each joint
  float lowest_score = 1.0f;
  for (int joint = 0; joint < pimpl_->num_joints; ++joint) {
    // Initialize keypoint
    KeyPoint & kp = result->keypoints[joint];
    kp.class_id = joint;
    kp.confidence = 0.0f;

    // Extract and analyze heatmaps
    cv::Mat x_heatmap, y_heatmap;
    double x_max_val = 0, y_max_val = 0;
    cv::Point x_max_loc, y_max_loc;

    // Extract heatmaps based on tensor format
    if (has_separate_tensors) {
      // Separate tensors for x and y coordinates
      const cv::Mat & x_tensor = output_tensors[0];
      const cv::Mat & y_tensor = output_tensors[1];

      if (x_tensor.dims == 3 && joint < x_tensor.size[1]) {
        x_heatmap = cv::Mat(1, pimpl_->simcc_x_size, CV_32F, (void *)x_tensor.ptr<float>(0, joint));
        cv::minMaxLoc(x_heatmap, nullptr, &x_max_val, nullptr, &x_max_loc);
      }

      if (y_tensor.dims == 3 && joint < y_tensor.size[1]) {
        y_heatmap = cv::Mat(1, pimpl_->simcc_y_size, CV_32F, (void *)y_tensor.ptr<float>(0, joint));
        cv::minMaxLoc(y_heatmap, nullptr, &y_max_val, nullptr, &y_max_loc);
      }
    } else if (main_output.dims == 3) {
      // Single tensor with both x and y data
      int x_channel_idx = pimpl_->x_channel_offset + joint;
      int y_channel_idx = pimpl_->y_channel_offset + joint;

      if (x_channel_idx < main_output.size[1]) {
        x_heatmap = cv::Mat(
          1, pimpl_->simcc_x_size, CV_32F, (void *)main_output.ptr<float>(0, x_channel_idx));
        cv::minMaxLoc(x_heatmap, nullptr, &x_max_val, nullptr, &x_max_loc);
      }

      if (y_channel_idx < main_output.size[1]) {
        y_heatmap = cv::Mat(
          1, pimpl_->simcc_y_size, CV_32F, (void *)main_output.ptr<float>(0, y_channel_idx));
        cv::minMaxLoc(y_heatmap, nullptr, &y_max_val, nullptr, &y_max_loc);
      }
    }

    // Process valid keypoints
    if (!x_heatmap.empty() && !y_heatmap.empty()) {
      // Get coordinates
      float x = static_cast<float>(x_max_loc.x);
      float y = static_cast<float>(y_max_loc.x);  // Using x because y_heatmap is a 1D vector
      float confidence = static_cast<float>((x_max_val + y_max_val) / 2.0);

      // Apply sub-pixel refinement
      if (x > 0 && x < pimpl_->simcc_x_size - 1) {
        float diff_x =
          x_heatmap.at<float>(0, x_max_loc.x + 1) - x_heatmap.at<float>(0, x_max_loc.x - 1);
        x += (diff_x > 0 ? 0.25f : -0.25f);
      }

      if (y > 0 && y < pimpl_->simcc_y_size - 1) {
        float diff_y =
          y_heatmap.at<float>(0, y_max_loc.x + 1) - y_heatmap.at<float>(0, y_max_loc.x - 1);
        y += (diff_y > 0 ? 0.25f : -0.25f);
      }

      // Convert from SimCC output resolution to model input resolution
      float norm_x = x * pimpl_->input_width / pimpl_->simcc_x_size;
      float norm_y = y * pimpl_->input_height / pimpl_->simcc_y_size;

      // Then map to original image coordinates
      cv::Point2f mapped_point = map_coordinates_to_original(cv::Point2f(norm_x, norm_y));

      // Store keypoint data
      kp.x = mapped_point.x;
      kp.y = mapped_point.y;
      kp.confidence = confidence;

      RCLCPP_DEBUG(
        get_logger(), "Keypoint %d: (%.1f, %.1f), conf=%.2f", joint, kp.x, kp.y, kp.confidence);

      lowest_score = std::min(lowest_score, kp.confidence);
    } else {
      RCLCPP_ERROR(get_logger(), "Failed to extract heatmaps for joint %d", joint);
    }
  }

  // Set overall result score
  result->score = lowest_score;
  RCLCPP_DEBUG(get_logger(), "Overall score: %.2f", result->score);

  return result;
}

}  // namespace rzv_model
