#include "rzv_model/yolo_hand_model.hpp"
#include <ament_index_cpp/get_package_prefix.hpp>
#include <cmath>
#include <algorithm>

namespace rzv_model
{

class YOLOHandModel::Impl
{
public:
  int input_height = 640;
  int input_width = 640;
  int num_classes = 1;  // Just hands
  int max_detections = 100;
  float conf_threshold = 0.25f;
  float iou_threshold = 0.45f;

  // Scale factors for input preprocessing
  cv::Rect current_roi;
  float scale_x;
  float scale_y;
  cv::Point2f offset;

  // YOLO-specific parameters
  int num_anchors = 3;                                  // Default for YOLOv5/v8
  std::vector<float> strides = { 8.0f, 16.0f, 32.0f };  // Common strides in YOLO models
};

YOLOHandModel::YOLOHandModel() : BaseModel(), pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(get_logger(), "YOLO Hand model instance created with default settings");
}

YOLOHandModel::~YOLOHandModel() = default;

std::string YOLOHandModel::get_default_model_path() const
{
  // Try to find model using package paths
  try
  {
    std::string install_dir = ament_index_cpp::get_package_prefix("rzv_model");
    std::string model_path = install_dir + "/lib/rzv_model/config/models/yolo_hand";
    return model_path;
  }
  catch (const std::exception& e)
  {
    return "";
  }

  // Fallback to empty string if method fails
  return "";
}

void YOLOHandModel::extract_model_specific_shapes(const ModelShapeInfo& shape_info)
{
  if (!shape_info.input_shape.empty())
  {
    pimpl_->input_height = shape_info.input_height();
    pimpl_->input_width = shape_info.input_width();
  }
}

cv::Mat YOLOHandModel::preprocess(const ModelInput& input)
{
  // Validate input
  if (input.original_image.empty())
  {
    RCLCPP_ERROR(get_logger(), "Empty input image for preprocessing");
    return cv::Mat();
  }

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

  // Common preprocessing calculations for both hardware and software paths
  // Calculate letterboxing ratio
  float ratio = std::min((float)pimpl_->input_width / safe_roi.width, (float)pimpl_->input_height / safe_roi.height);

  // Calculate new dimensions preserving aspect ratio
  int new_unpad_width = static_cast<int>(std::round(safe_roi.width * ratio));
  int new_unpad_height = static_cast<int>(std::round(safe_roi.height * ratio));

  // Calculate padding
  float dw = (pimpl_->input_width - new_unpad_width) / 2.0f;
  float dh = (pimpl_->input_height - new_unpad_height) / 2.0f;

  // Store offset and scale for postprocessing in both paths
  pimpl_->offset = cv::Point2f(dw, dh);
  pimpl_->scale_x = ratio;
  pimpl_->scale_y = ratio;

  // Choose processing path
  if (is_preprocess_loaded())
  {
    // Hardware preprocessing path
    RCLCPP_DEBUG(get_logger(), "Using hardware preprocessing with letterboxing (r=%.3f, offset=%.1f,%.1f)", ratio, dw,
                 dh);

    // Note: BaseModel::preprocess doesn't inherently support letterboxing
    // So we need to inform the hardware path about our scaling parameters
    // This is implementation-dependent and may require additional configuration

    return BaseModel::preprocess(input);
  }

  // Software preprocessing path - continue with the existing implementation
  RCLCPP_DEBUG(get_logger(), "Using software preprocessing, target size: %dx%d", pimpl_->input_width,
               pimpl_->input_height);

  // Extract the ROI from the original image
  cv::Mat roi = input.original_image(safe_roi);

  // 1. Convert from YUV422 (YUY2) to RGB if needed
  cv::Mat rgb_image;
  if (roi.type() == CV_8UC2)
  {  // YUY2 format has 2 channels
    cv::cvtColor(roi, rgb_image, cv::COLOR_YUV2RGB_YUY2);
  }
  else if (roi.channels() == 3)
  {
    cv::cvtColor(roi, rgb_image, cv::COLOR_BGR2RGB);  // Assume BGR if 3 channels
  }
  else
  {
    RCLCPP_ERROR(get_logger(), "Unsupported image format with %d channels", roi.channels());
    return cv::Mat();
  }

  // 2. Resize image while preserving aspect ratio
  cv::Mat resized;
  cv::resize(rgb_image, resized, cv::Size(new_unpad_width, new_unpad_height), 0, 0, cv::INTER_LINEAR);

  // 3. Add padding to get to target dimensions
  int top = static_cast<int>(std::round(dh - 0.1f));
  int bottom = static_cast<int>(std::round(dh + 0.1f));
  int left = static_cast<int>(std::round(dw - 0.1f));
  int right = static_cast<int>(std::round(dw + 0.1f));

  // Use copyMakeBorder to create padded image with border
  cv::Mat padded;
  cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

  // 4. Convert to float32 and normalize to [0,1]
  cv::Mat float_img;
  padded.convertTo(float_img, CV_32F, 1.0 / 255.0);

  // 5. Convert from HWC to CHW format for the neural network
  std::vector<cv::Mat> channels;
  cv::split(float_img, channels);

  // Create output matrix with correct layout
  cv::Mat tensor(1, 3 * pimpl_->input_height * pimpl_->input_width, CV_32F);
  float* tensor_data = tensor.ptr<float>();

  // Copy channel by channel (CHW format)
  for (int c = 0; c < 3; c++)
  {
    int offset = c * pimpl_->input_height * pimpl_->input_width;
    const float* channel_data = channels[c].ptr<float>();
    memcpy(tensor_data + offset, channel_data, sizeof(float) * pimpl_->input_height * pimpl_->input_width);
  }

  // Reshape to expected input shape [1, 3, pimpl_->input_height, pimpl_->input_width]
  return tensor.reshape(1, { 1, 3, pimpl_->input_height, pimpl_->input_width });
}

float calculate_iou(const cv::Rect& rect1, const cv::Rect& rect2)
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

std::vector<int> non_maximum_suppression(const std::vector<cv::Rect>& boxes, const std::vector<float>& scores,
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

std::unique_ptr<ModelResult> YOLOHandModel::postprocess(const std::vector<cv::Mat>& output_tensors)
{
  auto result = std::make_unique<DetectionResult>();

  // YOLO output shape: [batch, num_boxes, (x, y, w, h, conf, class1, class2, ...)]
  if (output_tensors.empty())
  {
    RCLCPP_ERROR(get_logger(), "Empty output from YOLO model");
    return result;
  }

  // Get the first output tensor
  const cv::Mat& tensor = output_tensors[0];

  if (tensor.empty())
  {
    RCLCPP_ERROR(get_logger(), "Empty first output tensor from YOLO model");
    return result;
  }

  // Check tensor dimensions and process accordingly
  std::vector<Detection> detections;
  int class_offset = 5;  // Default offset to class scores (after x,y,w,h,conf)

  // Handle different tensor formats
  if (tensor.dims == 3 && tensor.size[0] == 1)
  {
    // Format: [batch=1, num_boxes, features]
    RCLCPP_DEBUG(get_logger(), "Processing 3D tensor with shape [%d, %d, %d]", tensor.size[0], tensor.size[1],
                 tensor.size[2]);

    // Process each detection in the output
    for (int i = 0; i < tensor.size[1]; ++i)
    {
      const float* box_data = tensor.ptr<float>(0, i);

      // First filter by objectness confidence
      float obj_conf = box_data[4];
      if (obj_conf < pimpl_->conf_threshold)
      {
        continue;
      }

      // Then filter by class confidence
      float class_conf = box_data[class_offset];  // Hand class (index 0)
      if (class_conf < pimpl_->conf_threshold)
      {
        continue;
      }

      // Combine confidences: obj_conf * class_conf
      float confidence = obj_conf * class_conf;
      if (confidence < pimpl_->conf_threshold)
      {
        continue;
      }

      // Extract bounding box coordinates in YOLO format (center_x, center_y, width, height)
      float cx = box_data[0];
      float cy = box_data[1];
      float w = box_data[2];
      float h = box_data[3];

      // Convert from [cx, cy, w, h] to [x1, y1, x2, y2] format
      float x1 = cx - w / 2.0f;
      float y1 = cy - h / 2.0f;
      float x2 = cx + w / 2.0f;
      float y2 = cy + h / 2.0f;

      // Remove letterboxing effects
      // Subtract padding offset and adjust for scale
      float dw = pimpl_->offset.x;
      float dh = pimpl_->offset.y;

      x1 = (x1 - dw) / pimpl_->scale_x;
      y1 = (y1 - dh) / pimpl_->scale_y;
      x2 = (x2 - dw) / pimpl_->scale_x;
      y2 = (y2 - dh) / pimpl_->scale_y;

      // Adjust to original ROI coordinates
      x1 += pimpl_->current_roi.x;
      y1 += pimpl_->current_roi.y;
      x2 += pimpl_->current_roi.x;
      y2 += pimpl_->current_roi.y;

      // Clip boxes to image bounds
      x1 = std::max(0.0f, x1);
      y1 = std::max(0.0f, y1);
      x2 = std::min(static_cast<float>(pimpl_->current_roi.x + pimpl_->current_roi.width), x2);
      y2 = std::min(static_cast<float>(pimpl_->current_roi.y + pimpl_->current_roi.height), y2);

      // Filter out small boxes
      float box_w = x2 - x1;
      float box_h = y2 - y1;
      if (box_w < 5.0f || box_h < 5.0f)
      {
        continue;
      }

      // Create detection and add to list
      Detection detection;
      detection.bbox = cv::Rect(static_cast<int>(std::round(x1)), static_cast<int>(std::round(y1)),
                                static_cast<int>(std::round(box_w)), static_cast<int>(std::round(box_h)));
      detection.class_id = 0;  // Hand class
      detection.confidence = confidence;
      detection.is_valid = true;

      detections.push_back(detection);
    }
  }
  else
  {
    RCLCPP_ERROR(get_logger(), "Unsupported tensor format. Dims: %d", tensor.dims);
    return result;
  }

  // Extract bboxes and confidences from detections for NMS
  std::vector<cv::Rect> bboxes;
  std::vector<float> confidences;

  for (const auto& detection : detections)
  {
    bboxes.push_back(detection.bbox);
    confidences.push_back(detection.confidence);
  }

  // Apply Non-Maximum Suppression
  std::vector<int> indices =
      non_maximum_suppression(bboxes, confidences, pimpl_->conf_threshold, pimpl_->iou_threshold);

  // Add NMS-filtered detections to result
  for (int idx : indices)
  {
    result->detections.push_back(detections[idx]);
  }

  // Calculate overall score as the highest confidence among all detections
  result->score = 0.0f;
  for (const auto& detection : result->detections)
  {
    result->score = std::max(result->score, detection.confidence);
  }

  return result;
}

}  // namespace rzv_model
