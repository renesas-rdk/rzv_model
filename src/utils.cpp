#include "rzv_model/utils.hpp"

namespace rzv_model
{

cv::Mat Utils::bgr_to_yuv422(const cv::Mat& bgr_image, YUV422Format format)
{
  // Convert BGR to YUV (I420/YUV420p)
  cv::Mat yuv;
  cv::cvtColor(bgr_image, yuv, cv::COLOR_BGR2YUV);

  // Create YUV422 format image
  cv::Mat yuv422 = cv::Mat(bgr_image.rows, bgr_image.cols, CV_8UC2);

  for (int i = 0; i < bgr_image.rows; i++)
  {
    for (int j = 0; j < bgr_image.cols; j += 2)
    {
      // For each 2x1 block of pixels
      if (j + 1 < bgr_image.cols)
      {
        if (format == YUV422Format::YUYV)
        {
          // YUYV format (Y0, U0, Y1, V0)
          yuv422.at<cv::Vec2b>(i, j)[0] = yuv.at<cv::Vec3b>(i, j)[0];          // Y0
          yuv422.at<cv::Vec2b>(i, j)[1] = yuv.at<cv::Vec3b>(i, j)[1];          // U0
          yuv422.at<cv::Vec2b>(i, j + 1)[0] = yuv.at<cv::Vec3b>(i, j + 1)[0];  // Y1
          yuv422.at<cv::Vec2b>(i, j + 1)[1] = yuv.at<cv::Vec3b>(i, j)[2];      // V0
        }
        else
        {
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

}  // namespace rzv_model
