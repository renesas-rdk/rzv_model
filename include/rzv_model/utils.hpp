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
#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace rzv_model
{
enum class YUV422Format
{
  YUYV,
  UYVY
};

class Utils
{
public:
  // Convert BGR image to YUV422 format (YUYV or UYVY)
  static cv::Mat bgr_to_yuv422(const cv::Mat & bgr_image, YUV422Format format = YUV422Format::YUYV);

  // Convert RGBA image to YUV422 format (YUYV or UYVY)
  static cv::Mat rgba_to_yuv422(
    const cv::Mat & rgba_image, YUV422Format format = YUV422Format::YUYV);

  // Batched Non-Maximum Suppression for axis-aligned bounding boxes
  static std::vector<int> non_maximum_suppression_batched(
    const std::vector<cv::Rect2f> & boxes, const std::vector<float> & scores,
    const std::vector<int> & class_ids, float score_threshold, float iou_threshold);

  // Batched Non-Maximum Suppression for oriented bounding boxes
  static std::vector<int> non_maximum_suppression_batched(
    const std::vector<cv::RotatedRect> & boxes, const std::vector<float> & scores,
    const std::vector<int> & class_ids, float score_threshold, float iou_threshold);
};

}  // namespace rzv_model
