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
#include "rzv_model/utils.hpp"

#include <algorithm>

namespace rzv_model
{

cv::Mat Utils::bgr_to_yuv422(const cv::Mat & bgr_image, YUV422Format format)
{
  // Convert BGR to YUV (I420/YUV420p)
  cv::Mat yuv;
  cv::cvtColor(bgr_image, yuv, cv::COLOR_BGR2YUV);

  // Create YUV422 format image
  cv::Mat yuv422 = cv::Mat(bgr_image.rows, bgr_image.cols, CV_8UC2);

  for (int i = 0; i < bgr_image.rows; i++) {
    for (int j = 0; j < bgr_image.cols; j += 2) {
      // For each 2x1 block of pixels
      if (j + 1 < bgr_image.cols) {
        if (format == YUV422Format::YUYV) {
          // YUYV format (Y0, U0, Y1, V0)
          yuv422.at<cv::Vec2b>(i, j)[0] = yuv.at<cv::Vec3b>(i, j)[0];          // Y0
          yuv422.at<cv::Vec2b>(i, j)[1] = yuv.at<cv::Vec3b>(i, j)[1];          // U0
          yuv422.at<cv::Vec2b>(i, j + 1)[0] = yuv.at<cv::Vec3b>(i, j + 1)[0];  // Y1
          yuv422.at<cv::Vec2b>(i, j + 1)[1] = yuv.at<cv::Vec3b>(i, j)[2];      // V0
        } else {
          // UYVY format (U0, Y0, V0, Y1)
          yuv422.at<cv::Vec2b>(i, j)[0] = yuv.at<cv::Vec3b>(i, j)[1];          // U0
          yuv422.at<cv::Vec2b>(i, j)[1] = yuv.at<cv::Vec3b>(i, j)[0];          // Y0
          yuv422.at<cv::Vec2b>(i, j + 1)[0] = yuv.at<cv::Vec3b>(i, j)[2];      // V0
          yuv422.at<cv::Vec2b>(i, j + 1)[1] = yuv.at<cv::Vec3b>(i, j + 1)[0];  // Y1
        }
      }
    }
  }

  return yuv422;
}

cv::Mat Utils::rgba_to_yuv422(const cv::Mat & rgba_image, YUV422Format format)
{
  // First convert RGBA to RGB by dropping the alpha channel
  cv::Mat rgb_image;
  cv::cvtColor(rgba_image, rgb_image, cv::COLOR_RGBA2RGB);

  // Then convert RGB to YUV
  cv::Mat yuv;
  cv::cvtColor(rgb_image, yuv, cv::COLOR_RGB2YUV);

  // Create YUV422 format image
  cv::Mat yuv422 = cv::Mat(rgba_image.rows, rgba_image.cols, CV_8UC2);

  for (int i = 0; i < rgba_image.rows; i++) {
    for (int j = 0; j < rgba_image.cols; j += 2) {
      // For each 2x1 block of pixels
      if (j + 1 < rgba_image.cols) {
        if (format == YUV422Format::YUYV) {
          // YUYV format (Y0, U0, Y1, V0)
          yuv422.at<cv::Vec2b>(i, j)[0] = yuv.at<cv::Vec3b>(i, j)[0];          // Y0
          yuv422.at<cv::Vec2b>(i, j)[1] = yuv.at<cv::Vec3b>(i, j)[1];          // U0
          yuv422.at<cv::Vec2b>(i, j + 1)[0] = yuv.at<cv::Vec3b>(i, j + 1)[0];  // Y1
          yuv422.at<cv::Vec2b>(i, j + 1)[1] = yuv.at<cv::Vec3b>(i, j)[2];      // V0
        } else {
          // UYVY format (U0, Y0, V0, Y1)
          yuv422.at<cv::Vec2b>(i, j)[0] = yuv.at<cv::Vec3b>(i, j)[1];          // U0
          yuv422.at<cv::Vec2b>(i, j)[1] = yuv.at<cv::Vec3b>(i, j)[0];          // Y0
          yuv422.at<cv::Vec2b>(i, j + 1)[0] = yuv.at<cv::Vec3b>(i, j)[2];      // V0
          yuv422.at<cv::Vec2b>(i, j + 1)[1] = yuv.at<cv::Vec3b>(i, j + 1)[0];  // Y1
        }
      }
    }
  }

  return yuv422;
}

float Utils::calculate_iou(const cv::Rect2f & rect1, const cv::Rect2f & rect2)
{
  float x_left = std::max(rect1.x, rect2.x);
  float y_top = std::max(rect1.y, rect2.y);
  float x_right = std::min(rect1.x + rect1.width, rect2.x + rect2.width);
  float y_bottom = std::min(rect1.y + rect1.height, rect2.y + rect2.height);

  if (x_right < x_left || y_bottom < y_top) return 0.0f;  // No intersection

  float intersection_area = (x_right - x_left) * (y_bottom - y_top);
  float area1 = rect1.width * rect1.height;
  float area2 = rect2.width * rect2.height;

  return intersection_area / (area1 + area2 - intersection_area);
}

std::vector<int> Utils::non_maximum_suppression(
  const std::vector<cv::Rect2f> & boxes, const std::vector<float> & scores, float score_threshold,
  float iou_threshold)
{
  // Resulting indices of kept boxes
  std::vector<int> indices;

  // Return empty result if no boxes
  if (boxes.empty()) return indices;

  // Filter and collect score-index pairs that meet the threshold
  std::vector<std::pair<float, int>> score_index_pairs;
  score_index_pairs.reserve(scores.size());  // Pre-allocate memory
  for (size_t i = 0; i < scores.size(); ++i) {
    if (scores[i] >= score_threshold) {
      score_index_pairs.push_back({scores[i], static_cast<int>(i)});
    }
  }

  // Early return if no boxes pass the score threshold
  if (score_index_pairs.empty()) return indices;

  // Early return if only one box passes the score threshold
  if (score_index_pairs.size() == 1) {
    indices.push_back(score_index_pairs[0].second);
    return indices;
  }

  // Sort by score in descending order
  std::sort(
    score_index_pairs.begin(), score_index_pairs.end(),
    [](const std::pair<float, int> & a, const std::pair<float, int> & b) {
      return a.first > b.first;
    });

  // Pre-allocate memory for results (assuming we'll keep some percentage of boxes)
  indices.reserve(score_index_pairs.size() / 2);

  // Apply NMS - only use is_suppressed for filtered boxes
  std::vector<bool> is_suppressed(score_index_pairs.size(), false);
  for (size_t i = 0; i < score_index_pairs.size(); ++i) {
    int idx_i = score_index_pairs[i].second;

    // Skip if already suppressed
    if (is_suppressed[i])  // Use i instead of idx_i (faster array lookup)
      continue;

    // Keep this box
    indices.push_back(idx_i);

    const cv::Rect2f & rect_i = boxes[idx_i];

    // Suppress boxes with lower scores that have high IoU with this box
    for (size_t j = i + 1; j < score_index_pairs.size(); ++j) {
      // Skip if already suppressed
      if (is_suppressed[j])  // Use j instead of idx_j (faster array lookup)
        continue;

      int idx_j = score_index_pairs[j].second;
      const cv::Rect2f & rect_j = boxes[idx_j];

      // Quick rejection test - check if boxes are far apart
      if (
        rect_i.x > rect_j.x + rect_j.width || rect_j.x > rect_i.x + rect_i.width ||
        rect_i.y > rect_j.y + rect_j.height || rect_j.y > rect_i.y + rect_i.height) {
        continue;  // No overlap, skip IoU calculation
      }

      // Calculate IoU and suppress if higher than threshold
      float iou = calculate_iou(rect_i, rect_j);
      if (iou > iou_threshold) {
        is_suppressed[j] = true;  // Mark using j instead of idx_j
      }
    }
  }

  return indices;
}

void Utils::encode_bounding_box_to_poses(
  geometry_msgs::msg::PoseArray & pose_array, const cv::Rect & bbox, const std::string & class_name,
  const int class_id, const float confidence)
{
  float x1 = static_cast<float>(bbox.x);
  float y1 = static_cast<float>(bbox.y);
  float x2 = static_cast<float>(bbox.x + bbox.width);
  float y2 = static_cast<float>(bbox.y + bbox.height);
  float z1 = 0.0f;  // Front plane
  float z2 = 0.0f;  // Back plane (same as front for 2D bbox)

  // Bottom face (z=0)
  std::vector<std::array<float, 3>> corners = {
    {x1, y1, z1},  // 0: bottom-left-front
    {x2, y1, z1},  // 1: bottom-right-front
    {x2, y2, z1},  // 2: bottom-right-back
    {x1, y2, z1},  // 3: bottom-left-back

    // Top face (z=0 for 2D bbox, would be z2 for 3D)
    {x1, y1, z2},  // 4: top-left-front
    {x2, y1, z2},  // 5: top-right-front
    {x2, y2, z2},  // 6: top-right-back
    {x1, y2, z2}   // 7: top-left-back
  };

  // Add each corner as a pose
  for (size_t i = 0; i < corners.size(); i++) {
    const auto & corner = corners[i];
    geometry_msgs::msg::Pose pose;
    pose.position.x = corner[0];
    pose.position.y = corner[1];
    pose.position.z = corner[2];

    // Store metadata in pose orientation components
    // Default quaternion values
    pose.orientation.w = 1.0;
    pose.orientation.x = 0.0;
    pose.orientation.y = 0.0;
    pose.orientation.z = 0.0;

    // Store different parts of metadata in different points' orientations
    switch (i) {
      case 0:  // First point: class_id and confidence
        pose.orientation.x = static_cast<double>(class_id);
        pose.orientation.y = confidence;
        break;

      case 1:  // Second point: class_name characters 0-3
        if (class_name.length() > 0) {
          pose.orientation.x = class_name.length() >= 1 ? static_cast<double>(class_name[0]) : 0.0;
          pose.orientation.y = class_name.length() >= 2 ? static_cast<double>(class_name[1]) : 0.0;
          pose.orientation.z = class_name.length() >= 3 ? static_cast<double>(class_name[2]) : 0.0;
        }
        break;

      case 2:  // Third point: class_name characters 4-7
        if (class_name.length() > 3) {
          pose.orientation.w = class_name.length() >= 4 ? static_cast<double>(class_name[3]) : 1.0;
          pose.orientation.x = class_name.length() >= 5 ? static_cast<double>(class_name[4]) : 0.0;
          pose.orientation.y = class_name.length() >= 6 ? static_cast<double>(class_name[5]) : 0.0;
          pose.orientation.z = class_name.length() >= 7 ? static_cast<double>(class_name[6]) : 0.0;
        }
        break;

      case 3:  // Fourth point: class_name characters 8-11
        if (class_name.length() > 7) {
          pose.orientation.w = class_name.length() >= 8 ? static_cast<double>(class_name[7]) : 1.0;
          pose.orientation.x = class_name.length() >= 9 ? static_cast<double>(class_name[8]) : 0.0;
          pose.orientation.y = class_name.length() >= 10 ? static_cast<double>(class_name[9]) : 0.0;
          pose.orientation.z =
            class_name.length() >= 11 ? static_cast<double>(class_name[10]) : 0.0;
        }
        break;

      case 4:  // Fifth point: class_name characters 12-15
        if (class_name.length() > 11) {
          pose.orientation.w =
            class_name.length() >= 12 ? static_cast<double>(class_name[11]) : 1.0;
          pose.orientation.x =
            class_name.length() >= 13 ? static_cast<double>(class_name[12]) : 0.0;
          pose.orientation.y =
            class_name.length() >= 14 ? static_cast<double>(class_name[13]) : 0.0;
          pose.orientation.z =
            class_name.length() >= 15 ? static_cast<double>(class_name[14]) : 0.0;
        }
        break;

      default:
        // Use default identity quaternion for remaining points
        break;
    }

    pose_array.poses.push_back(pose);
  }
}

void Utils::encode_oriented_bounding_box_to_poses(
  geometry_msgs::msg::PoseArray & pose_array, const cv::RotatedRect & obbox,
  const std::string & class_name, const int class_id, const float confidence)
{
  // Get the 4 corners of the rotated rectangle
  cv::Point2f corners[4];
  obbox.points(corners);

  float z_bottom = 0.0f;
  float z_top = 0.0f;

  std::vector<std::array<float, 3>> corner_points;

  // Add bottom and top face corners
  for (int i = 0; i < 4; i++) {
    corner_points.push_back({corners[i].x, corners[i].y, z_bottom});
  }
  for (int i = 0; i < 4; i++) {
    corner_points.push_back({corners[i].x, corners[i].y, z_top});
  }

  // Add each corner as a pose
  for (size_t i = 0; i < corner_points.size(); i++) {
    const auto & c = corner_points[i];
    geometry_msgs::msg::Pose pose;
    pose.position.x = c[0];
    pose.position.y = c[1];
    pose.position.z = c[2];

    // Store metadata in pose orientation components
    // Default quaternion values
    pose.orientation.w = 1.0;
    pose.orientation.x = 0.0;
    pose.orientation.y = 0.0;
    pose.orientation.z = 0.0;

    // Store different parts of metadata in different points' orientations
    switch (i) {
      case 0: // First point: class_id and confidence
        pose.orientation.x = class_id;
        pose.orientation.y = confidence;
        break;
      case 1: // Second point: class_name characters 0-3
        if (!class_name.empty()) {
          pose.orientation.x = class_name.length() >= 1 ? class_name[0] : 0.0;
          pose.orientation.y = class_name.length() >= 2 ? class_name[1] : 0.0;
          pose.orientation.z = class_name.length() >= 3 ? class_name[2] : 0.0;
        }
        break;
      case 2: // Third point: class_name characters 4-7
        if (class_name.length() > 3) {
          pose.orientation.w = class_name.length() >= 4 ? class_name[3] : 1.0;
          pose.orientation.x = class_name.length() >= 5 ? class_name[4] : 0.0;
          pose.orientation.y = class_name.length() >= 6 ? class_name[5] : 0.0;
          pose.orientation.z = class_name.length() >= 7 ? class_name[6] : 0.0;
        }
        break;
      case 3: // Fourth point: class_name characters 8-11
        if (class_name.length() > 7) {
          pose.orientation.w = class_name.length() >= 8 ? class_name[7] : 1.0;
          pose.orientation.x = class_name.length() >= 9 ? class_name[8] : 0.0;
          pose.orientation.y = class_name.length() >= 10 ? class_name[9] : 0.0;
          pose.orientation.z = class_name.length() >= 11 ? class_name[10] : 0.0;
        }
        break;
      case 4: // Fifth point: class_name characters 12-15
        if (class_name.length() > 11) {
          pose.orientation.w = class_name.length() >= 12 ? class_name[11] : 1.0;
          pose.orientation.x = class_name.length() >= 13 ? class_name[12] : 0.0;
          pose.orientation.y = class_name.length() >= 14 ? class_name[13] : 0.0;
          pose.orientation.z = class_name.length() >= 15 ? class_name[14] : 0.0;
        }
        break;
    }

    pose_array.poses.push_back(pose);
  }
}

std::unique_ptr<diagnostic_msgs::msg::DiagnosticStatus> Utils::encode_inference_timing_diagnostic(
  const std::string & message, const float pre_time, const float infer_time, const float post_time)
{
  auto msg = std::make_unique<diagnostic_msgs::msg::DiagnosticStatus>();

  msg->name = message;
  msg->level = diagnostic_msgs::msg::DiagnosticStatus::OK;
  msg->message = "Inference timing information";

  msg->values.resize(3);

  msg->values[0].key = "Preprocess Time (ms)";
  msg->values[0].value = std::to_string(pre_time);

  msg->values[1].key = "Inference Time (ms)";
  msg->values[1].value = std::to_string(infer_time);

  msg->values[2].key = "Postprocess Time (ms)";
  msg->values[2].value = std::to_string(post_time);

  return msg;
}

}  // namespace rzv_model
