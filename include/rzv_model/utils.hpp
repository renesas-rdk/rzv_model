#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <geometry_msgs/msg/pose_array.hpp>
#include <string>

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

  // Encode bounding box with metadata into a PoseArray for visualization
  static void encode_bounding_box_to_poses(geometry_msgs::msg::PoseArray& pose_array, const cv::Rect& bbox,
                                           const std::string& class_name = "", const int class_id = 0,
                                           const float confidence = 0.0f);
};

}  // namespace rzv_model
