#include "rzv_model/yolox_model.hpp"
#include <ament_index_cpp/get_package_prefix.hpp>
#include <cmath>
#include <algorithm>

namespace rzv_model
{

class YOLOXModel::Impl
{
public:
  int input_height = 640;
  int input_width = 640;
  int num_classes = 20;  // Default to Pascal VOC classes
  float conf_threshold = 0.25f;
  float iou_threshold = 0.45f;
  std::vector<std::string> class_names;

  // Scale factors and padding for input preprocessing
  cv::Rect current_roi;
  float scale_factor = 1.0f;
  cv::Rect padding;
};

YOLOXModel::YOLOXModel() : BaseModel(), pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(get_logger(), "YOLOX model instance created with default settings");

  // Default Pascal VOC class names (can be overridden with set_class_names)
  pimpl_->class_names = { "aeroplane", "bicycle",     "bird",  "boat",        "bottle", "bus",      "car",
                          "cat",       "chair",       "cow",   "diningtable", "dog",    "horse",    "motorbike",
                          "person",    "pottedplant", "sheep", "sofa",        "train",  "tvmonitor" };
}

YOLOXModel::~YOLOXModel() = default;

void YOLOXModel::set_class_names(const std::vector<std::string>& class_names)
{
  pimpl_->class_names = class_names;
  pimpl_->num_classes = static_cast<int>(class_names.size());
  RCLCPP_INFO(get_logger(), "Set %d class names for YOLOX model", pimpl_->num_classes);
}

void YOLOXModel::set_confidence_threshold(float threshold)
{
  if (threshold >= 0.0f && threshold <= 1.0f)
  {
    pimpl_->conf_threshold = threshold;
    RCLCPP_INFO(get_logger(), "Set confidence threshold to %.2f", threshold);
  }
  else
  {
    RCLCPP_WARN(get_logger(), "Invalid confidence threshold: %.2f (must be between 0.0 and 1.0)", threshold);
  }
}

void YOLOXModel::set_iou_threshold(float threshold)
{
  if (threshold >= 0.0f && threshold <= 1.0f)
  {
    pimpl_->iou_threshold = threshold;
    RCLCPP_INFO(get_logger(), "Set IoU threshold to %.2f", threshold);
  }
  else
  {
    RCLCPP_WARN(get_logger(), "Invalid IoU threshold: %.2f (must be between 0.0 and 1.0)", threshold);
  }
}

std::string YOLOXModel::get_default_model_path() const
{
  // Try to find model using package paths
  try
  {
    std::string install_dir = ament_index_cpp::get_package_prefix("rzv_model");
    std::string model_path = install_dir + "/lib/rzv_model/config/models/yolox";
    return model_path;
  }
  catch (const std::exception& e)
  {
    return "";
  }

  // Fallback to empty string if method fails
  return "";
}

void YOLOXModel::extract_model_specific_shapes(const ModelShapeInfo& shape_info)
{
  if (!shape_info.input_shape.empty())
  {
    pimpl_->input_height = shape_info.input_height();
    pimpl_->input_width = shape_info.input_width();
  }
}

cv::Mat YOLOXModel::preprocess(const ModelInput& input)
{
  // Store ROI for postprocessing
  pimpl_->current_roi = input.roi;

  // Validate ROI bounds
  cv::Rect safe_roi = input.roi & cv::Rect(0, 0, input.original_image.cols, input.original_image.rows);
  if (safe_roi.area() <= 0)
  {
    RCLCPP_WARN(get_logger(), "Invalid ROI, using full image instead");
    safe_roi = cv::Rect(0, 0, input.original_image.cols, input.original_image.rows);
    pimpl_->current_roi = safe_roi;
  }

  // Choose processing path
  if (is_preprocess_loaded())
  {
    // Hardware preprocessing path
    RCLCPP_DEBUG(get_logger(), "Using hardware preprocessing");
    return BaseModel::preprocess(input);
  }

  // Software preprocessing path
  RCLCPP_DEBUG(get_logger(), "Using software preprocessing, target size: %dx%d", pimpl_->input_width,
               pimpl_->input_height);

  return software_preprocess(input);
}

cv::Mat YOLOXModel::software_preprocess(const ModelInput& input)
{
  // Extract the ROI
  cv::Mat img = input.original_image(input.roi).clone();
  cv::Size target_size(pimpl_->input_width, pimpl_->input_height);

  // Convert from YUV422 (YUYV) to RGB if needed
  cv::Mat rgb_img;
  if (img.type() == CV_8UC2)  // YUV422 format has 2 channels
  {
    cv::Mat bgr_img;
    cv::cvtColor(img, bgr_img, cv::COLOR_YUV2BGR_YUYV);
    cv::cvtColor(bgr_img, rgb_img, cv::COLOR_BGR2RGB);
  }
  else if (img.type() == CV_8UC3)
  {
    cv::cvtColor(img, rgb_img, cv::COLOR_BGR2RGB);
  }
  else
  {
    RCLCPP_ERROR(get_logger(), "Unsupported image format: type=%d", img.type());
    return cv::Mat();
  }

  // Use letterbox to resize and pad the image
  float ratio;
  cv::Rect padding;
  cv::Mat img_resized;
  std::tie(img_resized, ratio, padding) = letterbox(rgb_img, target_size);

  // Store scale factor and padding for postprocessing
  pimpl_->scale_factor = ratio;
  pimpl_->padding = padding;

  // Convert to float and normalize to 0-1
  cv::Mat img_norm;
  img_resized.convertTo(img_norm, CV_32F, 1.0 / 255.0);

  // Transpose from HWC to CHW format
  std::vector<cv::Mat> channels(3);
  cv::split(img_norm, channels);

  // Create the final preprocessed image
  cv::Mat preprocessed(1, 3 * target_size.height * target_size.width, CV_32F);
  float* preprocessed_ptr = preprocessed.ptr<float>();

  // Copy channel data in CHW format
  for (int c = 0; c < 3; c++)
  {
    memcpy(preprocessed_ptr + c * target_size.height * target_size.width, channels[c].data,
           target_size.height * target_size.width * sizeof(float));
  }

  return preprocessed;
}

// Helper function for calculating IoU between two rectangles
static float calculate_iou(const cv::Rect& rect1, const cv::Rect& rect2)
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

// Helper function for Non-Maximum Suppression
static std::vector<int> non_maximum_suppression(const std::vector<cv::Rect>& boxes, const std::vector<float>& scores,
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

// First, define a struct to store the original detection data before conversion
struct RawDetection
{
  float cx;      // x center
  float cy;      // y center
  float width;   // width
  float height;  // height
  int class_id;
  float confidence;
  std::string class_name;
};

std::unique_ptr<ModelResult> YOLOXModel::postprocess(const std::vector<cv::Mat>& output_tensors)
{
  auto result = std::make_unique<YOLOXDetectionResult>();

  // YOLOX output should have 3 tensors for different scales (large, medium, small objects)
  if (output_tensors.empty())
  {
    RCLCPP_ERROR(get_logger(), "Empty output from YOLOX model");
    return result;
  }

  // Verify we have the expected number of output tensors (typically 3 for FPN outputs)
  RCLCPP_DEBUG(get_logger(), "Processing %zu output tensors", output_tensors.size());

  // Process all tensors and collect raw detections
  std::vector<RawDetection> raw_detections;
  int input_w = pimpl_->input_width;
  int num_classes = pimpl_->num_classes;

  // Process each of the output tensors (from different FPN levels)
  for (size_t tensor_idx = 0; tensor_idx < output_tensors.size(); ++tensor_idx)
  {
    const cv::Mat& tensor = output_tensors[tensor_idx];

    if (tensor.empty())
    {
      RCLCPP_WARN(get_logger(), "Empty tensor at index %zu", tensor_idx);
      continue;
    }

    // For the YOLOX FPN outputs with shape [1, 25, H, W]
    if (tensor.dims == 4 && tensor.size[0] == 1)
    {
      int channels = tensor.size[1];  // Should be num_classes + 5 (4 for bbox, 1 for obj conf)
      int height = tensor.size[2];
      int width = tensor.size[3];

      RCLCPP_DEBUG(get_logger(), "Processing tensor %zu with shape [%d, %d, %d, %d]", tensor_idx, tensor.size[0],
                   channels, height, width);

      // Each grid cell predicts one object
      float stride = (float)input_w / width;  // Assuming square input

      // We need to properly address the 4D tensor
      // Create a properly structured Mat view for each channel
      std::vector<cv::Mat> channel_mats(channels);
      for (int c = 0; c < channels; ++c)
      {
        // Create a simple 2D matrix with proper shape for this channel
        // Cast to size_t to avoid void* arithmetic warning
        size_t channel_offset = static_cast<size_t>(c) * static_cast<size_t>(height) * static_cast<size_t>(width);
        channel_mats[c] = cv::Mat(height, width, CV_32F, const_cast<float*>(tensor.ptr<float>()) + channel_offset);
      }

      // For each grid cell
      for (int h = 0; h < height; ++h)
      {
        for (int w = 0; w < width; ++w)
        {
          // Access objectness confidence from channel 4
          float obj_conf = channel_mats[4].at<float>(h, w);
          if (obj_conf < pimpl_->conf_threshold)
          {
            continue;
          }

          // Find the class with maximum confidence
          float max_class_conf = 0.0f;
          int max_class_id = -1;

          for (int c = 0; c < num_classes; ++c)
          {
            float class_conf = channel_mats[5 + c].at<float>(h, w);
            if (class_conf > max_class_conf)
            {
              max_class_conf = class_conf;
              max_class_id = c;
            }
          }

          // Skip if no class is confident enough
          if (max_class_id == -1 || max_class_conf < pimpl_->conf_threshold)
          {
            continue;
          }

          // Combine confidences: obj_conf * class_conf
          float confidence = obj_conf * max_class_conf;
          if (confidence < pimpl_->conf_threshold)
          {
            continue;
          }

          // Extract bounding box coordinates
          float cx = (channel_mats[0].at<float>(h, w) + w) * stride;              // x center
          float cy = (channel_mats[1].at<float>(h, w) + h) * stride;              // y center
          float width_val = std::exp(channel_mats[2].at<float>(h, w)) * stride;   // width
          float height_val = std::exp(channel_mats[3].at<float>(h, w)) * stride;  // height

          // Store raw detection (without conversion to original image space yet)
          RawDetection raw_detection;
          raw_detection.cx = cx;
          raw_detection.cy = cy;
          raw_detection.width = width_val;
          raw_detection.height = height_val;
          raw_detection.class_id = max_class_id;
          raw_detection.confidence = confidence;

          // Add class name if available
          if (max_class_id >= 0 && max_class_id < static_cast<int>(pimpl_->class_names.size()))
          {
            raw_detection.class_name = pimpl_->class_names[max_class_id];
          }
          else
          {
            raw_detection.class_name = "class_" + std::to_string(max_class_id);
          }

          raw_detections.push_back(raw_detection);
        }
      }
    }
    else
    {
      RCLCPP_WARN(get_logger(), "Unexpected tensor format at index %zu. Dims: %d", tensor_idx, tensor.dims);
    }
  }

  // Extract bboxes and confidences for NMS
  // For NMS, we'll use the standard [x, y, width, height] format
  std::vector<cv::Rect> bboxes;
  std::vector<float> confidences;

  for (const auto& raw_det : raw_detections)
  {
    // Convert from center format to corner format for NMS
    float x = raw_det.cx - raw_det.width / 2.0f;
    float y = raw_det.cy - raw_det.height / 2.0f;
    bboxes.push_back(cv::Rect(static_cast<int>(std::round(x)), static_cast<int>(std::round(y)),
                              static_cast<int>(std::round(raw_det.width)),
                              static_cast<int>(std::round(raw_det.height))));
    confidences.push_back(raw_det.confidence);
  }

  // Debug the bounding boxes before NMS
  for (size_t i = 0; i < bboxes.size(); i++)
  {
    RCLCPP_DEBUG(get_logger(), "Before NMS: box %zu: [%d, %d, %d, %d] with score %0.2f", i, bboxes[i].x, bboxes[i].y,
                 bboxes[i].width, bboxes[i].height, confidences[i]);
  }

  // Apply Non-Maximum Suppression
  std::vector<int> indices =
      non_maximum_suppression(bboxes, confidences, pimpl_->conf_threshold, pimpl_->iou_threshold);

  // Debug indices from NMS
  RCLCPP_DEBUG(get_logger(), "NMS returned %zu indices", indices.size());

  // Now convert the kept raw detections to the final YOLOXDetection format
  if (!indices.empty())
  {
    for (int idx : indices)
    {
      const auto& raw_det = raw_detections[idx];

      // Convert [cx, cy, width, height] to [x1, y1, x2, y2]
      float x1 = raw_det.cx - raw_det.width / 2.0f;
      float y1 = raw_det.cy - raw_det.height / 2.0f;
      float x2 = raw_det.cx + raw_det.width / 2.0f;
      float y2 = raw_det.cy + raw_det.height / 2.0f;

      // Map coordinates back to original image space
      cv::Point2f top_left = map_coordinates_to_original(cv::Point2f(x1, y1));
      cv::Point2f bottom_right = map_coordinates_to_original(cv::Point2f(x2, y2));

      x1 = top_left.x;
      y1 = top_left.y;
      x2 = bottom_right.x;
      y2 = bottom_right.y;

      // Clip boxes to image bounds
      x1 = std::max(0.0f, x1);
      y1 = std::max(0.0f, y1);
      x2 = std::min(static_cast<float>(pimpl_->current_roi.width), x2);
      y2 = std::min(static_cast<float>(pimpl_->current_roi.height), y2);

      // Calculate box width and height
      float box_w = x2 - x1;
      float box_h = y2 - y1;

      // Filter out small boxes
      if (box_w < 5.0f || box_h < 5.0f)
      {
        continue;
      }

      // Create final detection
      YOLOXDetection detection;
      detection.bbox = cv::Rect(static_cast<int>(std::round(x1)), static_cast<int>(std::round(y1)),
                                static_cast<int>(std::round(box_w)), static_cast<int>(std::round(box_h)));
      detection.class_id = raw_det.class_id;
      detection.confidence = raw_det.confidence;
      detection.class_name = raw_det.class_name;
      detection.is_valid = true;

      result->detections.push_back(detection);

      RCLCPP_DEBUG(get_logger(), "Final detection: %s at: %d, %d, %d, %d with score %0.2f",
                   detection.class_name.c_str(), detection.bbox.x, detection.bbox.y, detection.bbox.width,
                   detection.bbox.height, detection.confidence);
    }

    // Set highest confidence as overall score
    float best_score = 0.0f;
    for (const auto& det : result->detections)
    {
      best_score = std::max(best_score, det.confidence);
    }
    result->score = best_score;
  }
  else
  {
    // No detections passed NMS
    result->score = 0.0f;
    RCLCPP_DEBUG(get_logger(), "No detections passed NMS");
  }

  return result;
}

}  // namespace rzv_model
