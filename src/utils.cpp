// ********************************************************************************************************************
// Copyright [2026] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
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

std::vector<int> Utils::non_maximum_suppression_batched(
  const std::vector<cv::Rect2f> & boxes, const std::vector<float> & scores,
  const std::vector<int> & class_ids, float score_threshold, float iou_threshold)
{
  if (boxes.empty()) return {};

  std::vector<int> indices;
  std::vector<cv::Rect2d> cls_boxes;
  std::vector<float> cls_scores;
  std::vector<int> cls_indices;

  // Group indices by class and directly apply NMS for each class
  for (int class_id : std::set<int>(class_ids.begin(), class_ids.end())) {
    cls_boxes.clear();
    cls_scores.clear();
    cls_indices.clear();

    // Collect boxes, scores, and indices for the current class
    for (size_t i = 0; i < boxes.size(); ++i) {
      if (class_ids[i] == class_id && scores[i] >= score_threshold) {
        cls_boxes.emplace_back(boxes[i].x, boxes[i].y, boxes[i].width, boxes[i].height);
        cls_scores.push_back(scores[i]);
        cls_indices.push_back(static_cast<int>(i));
      }
    }

    // Apply NMS for axis-aligned bounding boxes for the current class
    if (!cls_boxes.empty()) {
      std::vector<int> nms_indices;
      cv::dnn::NMSBoxes(cls_boxes, cls_scores, 0.0f, iou_threshold, nms_indices);
      for (int nms_idx : nms_indices) {
        indices.push_back(cls_indices[nms_idx]);
      }
    }
  }

  return indices;
}

std::vector<int> Utils::non_maximum_suppression_batched(
  const std::vector<cv::RotatedRect> & boxes, const std::vector<float> & scores,
  const std::vector<int> & class_ids, float score_threshold, float iou_threshold)
{
  if (boxes.empty()) return {};

  std::vector<int> indices;
  std::vector<cv::RotatedRect> cls_boxes;
  std::vector<float> cls_scores;
  std::vector<int> cls_indices;

  // Group indices by class and directly apply NMS for each class
  for (int class_id : std::set<int>(class_ids.begin(), class_ids.end())) {
    cls_boxes.clear();
    cls_scores.clear();
    cls_indices.clear();

    // Collect boxes, scores, and indices for the current class
    for (size_t i = 0; i < boxes.size(); ++i) {
      if (class_ids[i] == class_id && scores[i] >= score_threshold) {
        cls_boxes.push_back(boxes[i]);
        cls_scores.push_back(scores[i]);
        cls_indices.push_back(static_cast<int>(i));
      }
    }

    // Apply NMS for oriented boxes of the current class
    if (!cls_boxes.empty()) {
      std::vector<int> nms_indices;
      cv::dnn::NMSBoxes(cls_boxes, cls_scores, 0.0f, iou_threshold, nms_indices);
      for (int nms_idx : nms_indices) {
        indices.push_back(cls_indices[nms_idx]);
      }
    }
  }

  return indices;
}

}  // namespace rzv_model
