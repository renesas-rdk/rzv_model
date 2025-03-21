#pragma once

#include <opencv2/opencv.hpp>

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
  static cv::Mat bgr_to_yuv422(const cv::Mat& bgr_image, YUV422Format format = YUV422Format::YUYV);
};

}  // namespace rzv_model
