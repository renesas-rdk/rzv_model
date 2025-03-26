#include "rzv_model/utils.hpp"
#include <algorithm>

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

float Utils::calculate_iou(const cv::Rect& rect1, const cv::Rect& rect2)
{
  int x_left = std::max(rect1.x, rect2.x);
  int y_top = std::max(rect1.y, rect2.y);
  int x_right = std::min(rect1.x + rect1.width, rect2.x + rect2.width);
  int y_bottom = std::min(rect1.y + rect1.height, rect2.y + rect2.height);

  if (x_right < x_left || y_bottom < y_top)
    return 0.0f;  // No intersection

  float intersection_area = static_cast<float>((x_right - x_left) * (y_bottom - y_top));
  float area1 = static_cast<float>(rect1.width * rect1.height);
  float area2 = static_cast<float>(rect2.width * rect2.height);

  return intersection_area / (area1 + area2 - intersection_area);
}

std::vector<int> Utils::non_maximum_suppression(const std::vector<cv::Rect>& boxes, const std::vector<float>& scores,
                                                float score_threshold, float iou_threshold)
{
  // Resulting indices of kept boxes
  std::vector<int> indices;

  // Return empty result if no boxes
  if (boxes.empty())
    return indices;

  // Sort scores and get sorted indices
  std::vector<std::pair<float, int>> score_index_pairs;
  for (size_t i = 0; i < scores.size(); ++i)
  {
    if (scores[i] >= score_threshold)
    {
      score_index_pairs.push_back({ scores[i], static_cast<int>(i) });
    }
  }

  // Sort by score in descending order
  std::sort(score_index_pairs.begin(), score_index_pairs.end(),
            [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });

  // Apply NMS
  std::vector<bool> is_suppressed(boxes.size(), false);
  for (size_t i = 0; i < score_index_pairs.size(); ++i)
  {
    int idx_i = score_index_pairs[i].second;

    // Skip if already suppressed
    if (is_suppressed[idx_i])
      continue;

    // Keep this box
    indices.push_back(idx_i);

    // Suppress boxes with lower scores that have high IoU with this box
    for (size_t j = i + 1; j < score_index_pairs.size(); ++j)
    {
      int idx_j = score_index_pairs[j].second;

      // Skip if already suppressed
      if (is_suppressed[idx_j])
        continue;

      // Calculate IoU and suppress if higher than threshold
      float iou = calculate_iou(boxes[idx_i], boxes[idx_j]);
      if (iou > iou_threshold)
      {
        is_suppressed[idx_j] = true;
      }
    }
  }

  return indices;
}

}  // namespace rzv_model
