#pragma once

#include <opencv2/opencv.hpp>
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
  static cv::Mat bgr_to_yuv422(const cv::Mat& bgr_image, YUV422Format format = YUV422Format::YUYV);

  // Convert RGBA image to YUV422 format (YUYV or UYVY)
  static cv::Mat rgba_to_yuv422(const cv::Mat& rgba_image, YUV422Format format = YUV422Format::YUYV);

  // Calculate IoU between two rectangles
  static float calculate_iou(const cv::Rect2f& rect1, const cv::Rect2f& rect2);

  // Non-Maximum Suppression for filtering overlapping bounding boxes
  static std::vector<int> non_maximum_suppression(const std::vector<cv::Rect2f>& boxes,
                                                  const std::vector<float>& scores, float score_threshold,
                                                  float iou_threshold);
};

}  // namespace rzv_model
