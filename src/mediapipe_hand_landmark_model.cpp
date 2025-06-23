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
#include "rzv_model/mediapipe_hand_landmark_model.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>

#include "rzv_model/utils.hpp"

namespace rzv_model
{

class MediaPipeHandLandmarkModel::Impl
{
public:
  // Input dimensions
  int input_height = 224;
  int input_width = 224;
  int num_keypoints = 21;  // 21 landmarks for hand
};

MediaPipeHandLandmarkModel::MediaPipeHandLandmarkModel()
: BaseModel(), pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(get_logger(), "MediaPipe Hand Landmark model instance created");
}

MediaPipeHandLandmarkModel::~MediaPipeHandLandmarkModel() = default;

std::string MediaPipeHandLandmarkModel::get_default_model_path() const
{
  // Try to find model using package paths
  try {
    std::string install_dir = ament_index_cpp::get_package_share_directory("rzv_model");
    std::string model_path = install_dir + "/config/models/mediapipe_hand_landmark";
    return model_path;
  } catch (const std::exception & e) {
    return "";
  }
}

void MediaPipeHandLandmarkModel::extract_model_specific_shapes(const ModelShapeInfo & shape_info)
{
  // Set input dimensions from input shape
  if (!shape_info.input_shape.empty()) {
    pimpl_->input_height = shape_info.input_height();
    pimpl_->input_width = shape_info.input_width();
    RCLCPP_INFO(get_logger(), "Input dimensions: %dx%d", pimpl_->input_width, pimpl_->input_height);
  }
}

cv::Mat MediaPipeHandLandmarkModel::preprocess(const ModelInput & input)
{
  return BaseModel::preprocess(input);
}

cv::Mat MediaPipeHandLandmarkModel::fallback_preprocess(const ModelInput & input)
{
  return BaseModel::software_preprocess(input, true);
}

std::unique_ptr<ModelResult> MediaPipeHandLandmarkModel::postprocess(
  const std::vector<cv::Mat> & output_tensors)
{
  auto result = std::make_unique<HandLandmarkResult>();
  result->keypoints.resize(pimpl_->num_keypoints);

  // Validation checks
  if (output_tensors.empty() || output_tensors[0].empty()) {
    RCLCPP_ERROR(get_logger(), "No output tensors received from model");
    return result;
  }

  // MediaPipe hand landmark model typically outputs:
  // - output[0]: Landmark coordinates [1, 63] (21 landmarks × 3 values x,y,z)
  // - output[1]: Confidence score [1, 1]
  // - output[2]: Handedness score [1, 1] (left/right hand)
  // - output[3]: World coordinates [1, 63] (not used here)

  if (output_tensors.size() < 3) {
    RCLCPP_ERROR(
      get_logger(), "Expected at least 3 output tensors, got %zu", output_tensors.size());
    return result;
  }

  // Extract landmark coordinates
  const cv::Mat & landmarks_tensor = output_tensors[0];
  if (landmarks_tensor.total() < static_cast<size_t>(pimpl_->num_keypoints * 3)) {
    RCLCPP_ERROR(get_logger(), "Unexpected landmarks tensor size: %zu", landmarks_tensor.total());
    return result;
  }

  // Extract confidence and handedness
  float confidence = 0.0f;
  if (!output_tensors[1].empty()) {
    confidence = output_tensors[1].ptr<float>()[0];
  }

  float handedness = 0.5f;
  if (!output_tensors[2].empty()) {
    handedness = output_tensors[2].ptr<float>()[0];
  }

  // Process landmarks
  const float * landmark_data = landmarks_tensor.ptr<float>();

  for (int i = 0; i < pimpl_->num_keypoints; i++) {
    float x = landmark_data[i * 3];
    float y = landmark_data[i * 3 + 1];
    float z = landmark_data[i * 3 + 2];  // z value (depth)

    // Check if coordinates are already normalized (0-1) or in pixel space
    if (x <= 1.0f && y <= 1.0f) {
      // Convert normalized coordinates to pixel space
      x *= pimpl_->input_width;
      y *= pimpl_->input_height;
    }

    // Map pixel coordinates to original image coordinates
    cv::Point2f mapped_point = map_coordinates_to_original(cv::Point2f(x, y));

    KeyPoint & kp = result->keypoints[i];
    kp.class_id = i;
    kp.x = mapped_point.x;
    kp.y = mapped_point.y;
    kp.confidence = confidence;  // Individual keypoint confidence

    RCLCPP_DEBUG(get_logger(), "Keypoint %d: (%.1f, %.1f), z=%.2f", i, kp.x, kp.y, z);
  }

  // Set overall result properties
  result->score = confidence;
  result->handedness = handedness;

  RCLCPP_DEBUG(
    get_logger(), "Hand detection: confidence=%.2f, handedness=%.2f (%s hand)", confidence,
    handedness, handedness > 0.5f ? "Right" : "Left");

  return result;
}

}  // namespace rzv_model
