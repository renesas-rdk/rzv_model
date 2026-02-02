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
  // Pad width if odd
  cv::Mat input = bgr_image;
  if (input.cols % 2 != 0) {
    cv::copyMakeBorder(input, input, 0, 0, 0, 1, cv::BORDER_REPLICATE);
  }

  // Convert BGR to YUV (I420/YUV420p)
  cv::Mat yuv;
  cv::cvtColor(input, yuv, cv::COLOR_BGR2YUV);

  // Create YUV422 format image
  cv::Mat yuv422 = cv::Mat(input.rows, input.cols, CV_8UC2);

  for (int i = 0; i < input.rows; i++) {
    for (int j = 0; j < input.cols; j += 2) {
      // For each 2x1 block of pixels
      if (j + 1 < input.cols) {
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
  // Pad width if odd
  cv::Mat input = rgba_image;
  if (input.cols % 2 != 0) {
    cv::copyMakeBorder(input, input, 0, 0, 0, 1, cv::BORDER_REPLICATE);
  }

  // First convert RGBA to RGB by dropping the alpha channel
  cv::Mat rgb_image;
  cv::cvtColor(input, rgb_image, cv::COLOR_RGBA2RGB);

  // Then convert RGB to YUV
  cv::Mat yuv;
  cv::cvtColor(rgb_image, yuv, cv::COLOR_RGB2YUV);

  // Create YUV422 format image
  cv::Mat yuv422 = cv::Mat(input.rows, input.cols, CV_8UC2);

  for (int i = 0; i < input.rows; i++) {
    for (int j = 0; j < input.cols; j += 2) {
      // For each 2x1 block of pixels
      if (j + 1 < input.cols) {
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

}  // namespace rzv_model
