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
#include "rzv_model/yolov8_model.hpp"

#include <algorithm>
#include <cmath>

#include "rzv_model/utils.hpp"

namespace rzv_model
{

class Yolov8Model::Impl
{
public:
  Impl() : logger_(rclcpp::get_logger("Model")) {}
  int num_classes = 80;  // Default to COCO classes
  float prob_threshold = 0.5f;
  float nms_threshold = 0.5f;
  // Output feature map sizes (width/height) for YOLOv8: 80×80, 40×40, 20×20
  size_t num_grids[3] = {80, 40, 20};
  size_t num_80_out = num_grids[0] * num_grids[0];  // 80×80 grid
  size_t num_40_out = num_grids[1] * num_grids[1];  // 40×40 grid
  size_t num_20_out = num_grids[2] * num_grids[2];  // 20×20 grid
  size_t num_grid_points =
    num_grids[0] * num_grids[0] + num_grids[1] * num_grids[1] + num_grids[2] * num_grids[2];
  size_t num_inf_out = (num_classes + 4) * num_80_out + (num_classes + 4) * num_40_out +
                       (num_classes + 4) * num_20_out;
  std::vector<std::string> class_names;

  // Split the output tensor into separate parts
  void split_output_tensors(
    const std::vector<cv::Mat> & output_tensors, std::vector<cv::Mat> & prediction_tensors,
    std::vector<cv::Mat> & dfl_tensors)
  {
    for (size_t i = 0; i < output_tensors.size(); ++i) {
      if (output_tensors[i].empty()) {
        // RCLCPP_WARN(logger_, "Empty output tensor at index %zu", i);
        continue;
      }
      if (i % 2 == 0) {
        // Even index: prediction tensor
        prediction_tensors.push_back(output_tensors[i]);
      } else {
        // Odd index: DFL tensor
        dfl_tensors.push_back(output_tensors[i]);
      }
    }
  }

  // Post-process DFL predictions
  void postprocess_dfl_predictions(
    std::vector<cv::Mat> & prediction_tensors, std::vector<cv::Mat> & dfl_tensors,
    float * output_buf, int num_classes)
  {
    int32_t dfl_c = 4;
    size_t num_class80_out = num_classes * num_80_out;
    size_t num_class40_out = num_classes * num_40_out;
    size_t num_class20_out = num_classes * num_20_out;
    size_t num_dfl80_out = 64 * num_80_out;
    size_t num_dfl40_out = 64 * num_40_out;
    size_t num_dfl20_out = 64 * num_20_out;

    // DFL and Sigmoid operation
    float * dfl_out_80 = new float[num_dfl80_out / 16];
    float * sigmoid_out_80 = new float[num_class80_out];
    float * dfl_out_40 = new float[num_dfl40_out / 16];
    float * sigmoid_out_40 = new float[num_class40_out];
    float * dfl_out_20 = new float[num_dfl20_out / 16];
    float * sigmoid_out_20 = new float[num_class20_out];

    //  Process each of the dfl_tensors
    for (size_t tensor_idx = 0; tensor_idx < dfl_tensors.size(); ++tensor_idx) {
      const cv::Mat & tensor = dfl_tensors[tensor_idx];
      if (tensor.empty()) {
        continue;
      }
      // For the Yolov8 dfl tensors outputs with shape [1, C, H, W]
      if (tensor.dims == 4 && tensor.size[0] == 1) {
        // RCLCPP_DEBUG(
        //   logger_, "Processing dfl_tensors %zu with shape [%d, %d, %d, %d]", tensor_idx,
        //   tensor.size[0], tensor.size[1], tensor.size[2], tensor.size[3]);

        if (tensor.empty()) {
          RCLCPP_WARN(logger_, "Empty tensor at index %zu", tensor_idx);
          continue;
        }
        if (tensor.size[3] == 80) {
          dfl_process(tensor, dfl_out_80);
        } else if (tensor.size[3] == 40) {
          dfl_process(tensor, dfl_out_40);
        } else if (tensor.size[3] == 20) {
          dfl_process(tensor, dfl_out_20);
        }
      } else {
        // RCLCPP_WARN(
        //   logger_, "Unexpected tensor format at index %zu. Dims: %d", tensor_idx, tensor.dims);
      }
    }

    // Process each of the prediction_tensors
    for (size_t tensor_idx = 0; tensor_idx < prediction_tensors.size(); ++tensor_idx) {
      const cv::Mat & tensor = prediction_tensors[tensor_idx];
      if (tensor.empty()) {
        continue;
      }
      // For the Yolov8 prediction tensors outputs with shape [1, C, H, W]
      if (tensor.dims == 4 && tensor.size[0] == 1) {
        RCLCPP_DEBUG(
          logger_, "Processing prediction_tensors %zu with shape [%d, %d, %d, %d]", tensor_idx,
          tensor.size[0], tensor.size[1], tensor.size[2], tensor.size[3]);

        if (tensor.size[3] == 80) {
          sigmoid_process(tensor, sigmoid_out_80);
        } else if (tensor.size[3] == 40) {
          sigmoid_process(tensor, sigmoid_out_40);
        } else if (tensor.size[3] == 20) {
          sigmoid_process(tensor, sigmoid_out_20);
        }
      } else {
        RCLCPP_WARN(
          logger_, "Unexpected tensor format at index %zu. Dims: %d", tensor_idx, tensor.dims);
      }
    }

    //  Reshape DFL and Sigmoid outputs
    float * dfl_all_out = new float[dfl_c * num_grid_points];
    for (int c = 0; c < dfl_c; c++) {
      int32_t idx = 0;

      // dfl_out_80
      for (int i = 0; i < 80; i++) {
        for (int j = 0; j < 80; j++) {
          dfl_all_out[c * num_grid_points + idx] = dfl_out_80[c * 80 * 80 + i * 80 + j];
          idx++;
        }
      }
      // dfl_out_40
      for (int i = 0; i < 40; i++) {
        for (int j = 0; j < 40; j++) {
          dfl_all_out[c * num_grid_points + idx] = dfl_out_40[c * 40 * 40 + i * 40 + j];
          idx++;
        }
      }
      // dfl_out_20
      for (int i = 0; i < 20; i++) {
        for (int j = 0; j < 20; j++) {
          dfl_all_out[c * num_grid_points + idx] = dfl_out_20[c * 20 * 20 + i * 20 + j];
          idx++;
        }
      }
    }
    delete[] dfl_out_80;
    delete[] dfl_out_40;
    delete[] dfl_out_20;

    // Reshape sigmoid output to (num_classes, num_grid_points)
    // Default shape: (80, 8400)
    float * sigmoid_all_out = new float[num_classes * num_grid_points];
    for (int c = 0; c < num_classes; c++) {
      int32_t idx = 0;

      // sigmoid_out_80
      for (int i = 0; i < 80; i++) {
        for (int j = 0; j < 80; j++) {
          sigmoid_all_out[c * num_grid_points + idx] = sigmoid_out_80[c * 80 * 80 + i * 80 + j];
          idx++;
        }
      }
      // sigmoid_out_40
      for (int i = 0; i < 40; i++) {
        for (int j = 0; j < 40; j++) {
          sigmoid_all_out[c * num_grid_points + idx] = sigmoid_out_40[c * 40 * 40 + i * 40 + j];
          idx++;
        }
      }
      // sigmoid_out_20
      for (int i = 0; i < 20; i++) {
        for (int j = 0; j < 20; j++) {
          sigmoid_all_out[c * num_grid_points + idx] = sigmoid_out_20[c * 20 * 20 + i * 20 + j];
          idx++;
        }
      }
    }
    delete[] sigmoid_out_80;
    delete[] sigmoid_out_40;
    delete[] sigmoid_out_20;

    // Concat (numsizes+4, 8400)
    // dfl_all_out
    for (int i = 0; i < dfl_c; i++) {
      for (size_t j = 0; j < num_grid_points; j++) {
        output_buf[i * num_grid_points + j] = dfl_all_out[i * num_grid_points + j];
      }
    }
    // sigmoid_all_out
    for (int i = 0; i < num_classes; i++) {
      for (size_t j = 0; j < num_grid_points; j++) {
        output_buf[(dfl_c + i) * num_grid_points + j] = sigmoid_all_out[i * num_grid_points + j];
      }
    }
    delete[] dfl_all_out;
    delete[] sigmoid_all_out;
    return;
  }

  // Sigmoid function
  double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

  // Overlap and Intersection
  float overlap(float x1, float w1, float x2, float w2)
  {
    float l1 = x1 - w1 / 2;
    float l2 = x2 - w2 / 2;
    float left = l1 > l2 ? l1 : l2;
    float r1 = x1 + w1 / 2;
    float r2 = x2 + w2 / 2;
    float right = r1 < r2 ? r1 : r2;
    return right - left;
  }

  float box_intersection(cv::Rect2f a, cv::Rect2f b)
  {
    float w = overlap(a.x, a.width, b.x, b.width);
    float h = overlap(a.y, a.height, b.y, b.height);
    if (w < 0 || h < 0) {
      return 0;
    }
    float area = w * h;
    return area;
  }

  float box_union(cv::Rect2f a, cv::Rect2f b)
  {
    float i = box_intersection(a, b);
    float u = a.width * a.height + b.width * b.height - i;
    return u;
  }

  float box_iou(cv::Rect2f a, cv::Rect2f b) { return box_intersection(a, b) / box_union(a, b); }

  void filter_boxes_nms(std::vector<YOLOv8Detection> & det, int32_t size, float th_nms)
  {
    int32_t count = size;
    int32_t i = 0;
    int32_t j = 0;
    cv::Rect2f a;
    cv::Rect2f b;
    float b_intersection = 0;
    for (i = 0; i < count; i++) {
      a = det[i].bbox;
      for (j = 0; j < count; j++) {
        if (i == j) {
          continue;
        }
        if (det[i].class_id != det[j].class_id) {
          continue;
        }
        b = det[j].bbox;
        b_intersection = box_intersection(a, b);
        if (
          (box_iou(a, b) > th_nms) || (b_intersection >= a.height * a.width - 1) ||
          (b_intersection >= b.height * b.width - 1)) {
          if (det[i].confidence > det[j].confidence) {
            det[j].confidence = 0;
          } else {
            det[i].confidence = 0;
          }
        }
      }
    }
    return;
  }

private:
  rclcpp::Logger logger_;
  // DFL process helper function
  void dfl_process(const cv::Mat dfl_tensors, float * dfl_all_out)
  {
    // For the Yolov8 dfl outputs with shape [1, 64, H, W]
    if (dfl_tensors.dims != 4 && dfl_tensors.size[0] != 1) {
      RCLCPP_ERROR(logger_, "Invalid DFL tensor shape");
      return;
    }

    int c = dfl_tensors.size[1];  // Expected to be 64 = reg_max(16) * 4 coordinates (l,t,r,b)
    int h = dfl_tensors.size[2];
    int w = dfl_tensors.size[3];
    int dfl_size = c * h * w;
    int32_t ch_unit = REG_MAX;
    int32_t c_div = c / ch_unit;

    // Flatten data to 1D
    const float * dfl_arr = dfl_tensors.ptr<float>();

    float * dfl_arr_t = new float[h * w * c];
    // Transpose (CHW to HWC)
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        for (int _c = 0; _c < c; _c++) {
          dfl_arr_t[_h * w * c + _w * c + _c] = dfl_arr[_c * h * w + _h * w + _w];
        }
      }
    }

    // Softmax operation
    float * intm_1 = new float[h * w * c];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        for (int _c = 0; _c < c_div; _c++) {
          int idx = _c * ch_unit;
          const float * input_ptr = dfl_arr_t + (_h * w * c + _w * c + idx);
          float * output_ptr = intm_1 + (_h * w * c + _w * c + idx);
          softmax(input_ptr, ch_unit, output_ptr);
        }
      }
    }

    delete[] dfl_arr_t;

    // Stage conv
    float * intm_2 = new float[h * w * c_div];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        for (int _c = 0; _c < c_div; _c++) {
          int idx = _c * ch_unit;
          const float * input_ptr = intm_1 + (_h * w * c + _w * c + idx);
          float _sc_out = stage_conv(input_ptr, ch_unit);
          intm_2[_h * w * c_div + _w * c_div + _c] = _sc_out;
        }
      }
    }
    delete[] intm_1;

    // Split data
    float * intm_2_0 = new float[h * w];
    float * intm_2_1 = new float[h * w];
    float * intm_2_2 = new float[h * w];
    float * intm_2_3 = new float[h * w];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        intm_2_0[_h * w + _w] = intm_2[_h * w * c_div + _w * c_div + 0];
        intm_2_1[_h * w + _w] = intm_2[_h * w * c_div + _w * c_div + 1];
        intm_2_2[_h * w + _w] = intm_2[_h * w * c_div + _w * c_div + 2];
        intm_2_3[_h * w + _w] = intm_2[_h * w * c_div + _w * c_div + 3];
      }
    }
    delete[] intm_2;

    // Add & Sub by fixed parameter
    float * intm_3_sub_0 = stage_sub_0(intm_2_0, h, w);
    float * intm_3_sub_1 = stage_sub_1(intm_2_1, h, w);
    float * intm_3_add_0 = stage_add_0(intm_2_2, h, w);
    float * intm_3_add_1 = stage_add_1(intm_2_3, h, w);
    delete[] intm_2_0;
    delete[] intm_2_1;
    delete[] intm_2_2;
    delete[] intm_2_3;

    // Add & Sub
    float * intm_4_add_out_0 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_4_add_out_0[i] = intm_3_sub_0[i] + intm_3_add_0[i];
    }
    float * intm_4_add_out_1 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_4_add_out_1[i] = intm_3_sub_1[i] + intm_3_add_1[i];
    }
    float * intm_4_sub_out_0 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_4_sub_out_0[i] = intm_3_add_0[i] - intm_3_sub_0[i];
    }
    float * intm_4_sub_out_1 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_4_sub_out_1[i] = intm_3_add_1[i] - intm_3_sub_1[i];
    }
    delete[] intm_3_sub_0;
    delete[] intm_3_sub_1;
    delete[] intm_3_add_0;
    delete[] intm_3_add_1;

    // Div & Mul
    int32_t div_val = 2;
    int32_t mul_val = 0;
    if (w == 20) {
      mul_val = 32;
    } else if (w == 40) {
      mul_val = 16;
    } else if (w == 80) {
      mul_val = 8;
    }

    float * intm_5_add_0 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_5_add_0[i] = (intm_4_add_out_0[i] / div_val) * mul_val;
    }
    float * intm_5_add_1 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_5_add_1[i] = (intm_4_add_out_1[i] / div_val) * mul_val;
    }
    float * intm_5_sub_0 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_5_sub_0[i] = (intm_4_sub_out_0[i] / 1) * mul_val;
    }
    float * intm_5_sub_1 = new float[h * w];
    for (int i = 0; i < h * w; i++) {
      intm_5_sub_1[i] = (intm_4_sub_out_1[i] / 1) * mul_val;
    }
    delete[] intm_4_add_out_0;
    delete[] intm_4_add_out_1;
    delete[] intm_4_sub_out_0;
    delete[] intm_4_sub_out_1;

    // Concat
    int32_t final_channel = 4;
    float * out = new float[h * w * final_channel];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; ++_w) {
        int idx = _h * w + _w;
        out[idx * final_channel + 0] = intm_5_add_0[idx];
        out[idx * final_channel + 1] = intm_5_add_1[idx];
        out[idx * final_channel + 2] = intm_5_sub_0[idx];
        out[idx * final_channel + 3] = intm_5_sub_1[idx];
      }
    }
    delete[] intm_5_add_0;
    delete[] intm_5_add_1;
    delete[] intm_5_sub_0;
    delete[] intm_5_sub_1;

    // HWC to CHW
    float * final_output = new float[final_channel * h * w];
    for (int c = 0; c < final_channel; c++) {
      for (int _h = 0; _h < h; _h++) {
        for (int _w = 0; _w < w; ++_w) {
          final_output[c * h * w + _h * w + _w] =
            out[_h * w * final_channel + _w * final_channel + c];
        }
      }
    }
    delete[] out;

    std::copy(final_output, final_output + dfl_size / REG_MAX, dfl_all_out);
    return;
  }

  void sigmoid_process(const cv::Mat prediction_tensors, float * sigmoid_all_out)
  {
    // For the Yolov8 dfl outputs with shape [1, number of classes, H, W]
    if (prediction_tensors.dims != 4 && prediction_tensors.size[0] != 1) {
      RCLCPP_ERROR(logger_, "Invalid prediction tensor shape");
      return;
    }
    int c = prediction_tensors.size[1];  // number of classes
    int h = prediction_tensors.size[2];
    int w = prediction_tensors.size[3];
    int prediction_size = c * h * w;
    // Flatten data to 1D
    const float * cls = prediction_tensors.ptr<float>();
#if (1) <= CPU_DFL_SIGMOID_SKIP
    std::copy(cls, cls + prediction_size, sigmoid_all_out);
#else
    for (int i = 0; i < prediction_size; i++) {
      sigmoid_out[i] = sigmoid(cls[i]);
    }
#endif
    return;
  }

  void softmax(const float * input, int size, float * output)
  {
    float max_val = *std::max_element(input, input + size);
    float sum = 0.0;

    for (int i = 0; i < size; i++) {
      output[i] = exp(input[i] - max_val);
      sum += output[i];
    }

    for (int i = 0; i < size; i++) {
      output[i] /= sum;
    }
  }

  float stage_conv(const float * input, int size)
  {
    float weight[16];
    for (int i = 0; i < 16; i++) {
      weight[i] = i;
    }

    float result = 0.0;
    for (int i = 0; i < size; i++) {
      result += input[i] * weight[i];
    }

    return result;
  }

  float * stage_add_0(float * arr, int32_t h, int32_t w)
  {
    float * param = new float[w];
    for (int i = 0; i < w; i++) {
      param[i] = i + 0.5;  // [0.5, 1.5, ... , ]
    }

    float * result = new float[h * w];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        result[_h * w + _w] = arr[_h * w + _w] + param[_w];
      }
    }
    delete[] param;
    return result;
  }

  float * stage_add_1(float * arr, int32_t h, int32_t w)
  {
    float param = 0.5;
    float * result = new float[h * w];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        result[_h * w + _w] = arr[_h * w + _w] + param;
      }
      param += 1;
    }
    return result;
  }

  float * stage_sub_0(float * arr, int32_t h, int32_t w)
  {
    float * param = new float[w];
    for (int i = 0; i < w; i++) {
      param[i] = i + 0.5;  // [0.5, 1.5, ... , ]
    }

    float * result = new float[h * w];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        result[_h * w + _w] = param[_w] - arr[_h * w + _w];
      }
    }
    delete[] param;
    return result;
  }

  float * stage_sub_1(float * arr, int32_t h, int32_t w)
  {
    float param = 0.5;
    float * result = new float[h * w];
    for (int _h = 0; _h < h; _h++) {
      for (int _w = 0; _w < w; _w++) {
        result[_h * w + _w] = param - arr[_h * w + _w];
      }
      param += 1;
    }
    return result;
  }
};

Yolov8Model::Yolov8Model() : BaseModel(), pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(get_logger(), "Yolov8 model instance created with default settings");

  // Default class names (can be overridden with set_class_names)
  pimpl_->class_names = {"empty"};
}

Yolov8Model::~Yolov8Model() = default;

void Yolov8Model::set_class_names(const std::vector<std::string> & class_names)
{
  pimpl_->class_names = class_names;
  pimpl_->num_classes = static_cast<int>(class_names.size());
  RCLCPP_INFO(get_logger(), "Set %d class names for Yolov8 model", pimpl_->num_classes);
}

void Yolov8Model::set_confidence_threshold(float threshold)
{
  if (threshold >= 0.0f && threshold <= 1.0f) {
    pimpl_->prob_threshold = threshold;
    RCLCPP_INFO(get_logger(), "Set confidence threshold to %.2f", threshold);
  } else {
    RCLCPP_WARN(
      get_logger(), "Invalid confidence threshold: %.2f (must be between 0.0 and 1.0)", threshold);
  }
}

void Yolov8Model::set_nms_threshold(float threshold)
{
  if (threshold >= 0.0f && threshold <= 1.0f) {
    pimpl_->nms_threshold = threshold;
    RCLCPP_INFO(get_logger(), "Set MMS threshold to %.2f", threshold);
  } else {
    RCLCPP_WARN(
      get_logger(), "Invalid MMS threshold: %.2f (must be between 0.0 and 1.0)", threshold);
  }
}

float Yolov8Model::get_confidence_threshold() const { return pimpl_->prob_threshold; }

float Yolov8Model::get_nms_threshold() const { return pimpl_->nms_threshold; }

const std::vector<std::string> & Yolov8Model::get_class_names() const
{
  return pimpl_->class_names;
}

cv::Mat Yolov8Model::preprocess(const ModelInput & input) { return BaseModel::preprocess(input); }

cv::Mat Yolov8Model::fallback_preprocess(const ModelInput & input)
{
  return BaseModel::software_preprocess(input, false);
}

std::unique_ptr<ModelResult> Yolov8Model::postprocess(const std::vector<cv::Mat> & output_tensors)
{
  // Yolov8 output explanation:
  // - Format: Multi-scale Feature Maps (FPN) with shape [1, 84, H, W]
  // - Each tensor represents detections at a different scale (typically 80×80, 40×40, and 20×20)
  //   allowing detection of objects at various sizes
  // - The 84 channels contain:
  //   Channels 0-3: Four bounding box parameters (x, y, width, height)
  //   Channel 4: Object confidence score
  //   Channels 5-83: Class probabilities for 80 object classes

  auto result = std::make_unique<YOLOv8DetectionResult>();

  if (output_tensors.empty()) {
    RCLCPP_ERROR(get_logger(), "Empty output from Yolov8 model");
    return result;
  }

  RCLCPP_DEBUG(get_logger(), "Processing %zu output tensors", output_tensors.size());

  // Preparation for Post-Processing
  int num_classes = pimpl_->num_classes;             // numclass = input call
  size_t num_grid_points = pimpl_->num_grid_points;  // Total grid points across all scales
  size_t num_inf_out = pimpl_->num_inf_out;

  std::vector<cv::Mat> prediction_tensors;
  std::vector<cv::Mat> dfl_tensors;
  std::vector<float> drpai_output_buf(num_inf_out);

  // Split output_tensors
  pimpl_->split_output_tensors(output_tensors, prediction_tensors, dfl_tensors);

  RCLCPP_DEBUG(get_logger(), "prediction_tensors size: %zu ", prediction_tensors.size());
  RCLCPP_DEBUG(get_logger(), "dfl_tensors size: %zu ", dfl_tensors.size());

  // Post-Processing For YOLOv8
  // CPU Post-Processing For YOLOv8
  pimpl_->postprocess_dfl_predictions(
    prediction_tensors, dfl_tensors, drpai_output_buf.data(), num_classes);

  // Create Mat in channel-first format (C × N) from output buffer, then convert it to grid-first format (N × C) via transpose
  // drpai_output_buf is a flat buffer containing all predictions with shape (num_classes + 4, num_grid_points)
  cv::Mat mat_cf(num_classes + 4, num_grid_points, CV_32F, drpai_output_buf.data());
  cv::Mat predictions;
  cv::transpose(mat_cf, predictions);

  // Apply post-processing steps on predictions such as decoding bounding boxes and class scores
  std::vector<YOLOv8Detection> det_buff;
  float probability = 0;
  int pred_class = -1;

#if (2) <= CPU_DFL_SIGMOID_SKIP
  // Threshold for non-sigmoid value
  float th_prob = 0;
  if (pimpl_->prob_threshold <= 0) {
    th_prob = -FLT_MAX;
  } else if (pimpl_->prob_threshold >= 1) {
    th_prob = FLT_MAX;
  } else {
    th_prob = logf(pimpl_->prob_threshold / (1.0f - pimpl_->prob_threshold));
  }
  RCLCPP_DEBUG(get_logger(), "Threshold for non-sigmoid value: %.2f", th_prob);
#else
  // Threshold for sigmoid value
  float th_prob = pimpl_->prob_threshold;  // TH_PROB
#endif

  for (size_t i = 0; i < num_grid_points; i++) {
#if (1) <= CPU_DFL_SIGMOID_SKIP
    float max_pred = -FLT_MAX;
#else
    float max_pred = 0;
#endif
    for (int j = 0; j < num_classes; j++) {
      // Rows 0-3 contain bounding box data; class scores start from row 4 onward
      float score = predictions.at<float>(i, j + 4);
      if (score > max_pred) {
        pred_class = j;
        max_pred = score;
      }
    }
    // Store the result into the list if the probability is more than the threshold
    probability = max_pred;
#if (1) == CPU_DFL_SIGMOID_SKIP
    probability = pimpl_->sigmoid(probability);
#endif
    if (probability > pimpl_->prob_threshold) {
      float center_x = predictions.at<float>(i, 0);
      float center_y = predictions.at<float>(i, 1);
      float box_w = predictions.at<float>(i, 2);
      float box_h = predictions.at<float>(i, 3);
      RCLCPP_DEBUG(get_logger(), "probability: %.2f", probability);
#if (2) <= CPU_DFL_SIGMOID_SKIP
      probability = pimpl_->sigmoid(probability);
#endif

      // Get class name
      std::string class_name;
      if (pred_class >= 0 && pred_class < static_cast<int>(pimpl_->class_names.size())) {
        class_name = pimpl_->class_names[pred_class];
      } else {
        class_name = "class_" + std::to_string(pred_class);
      }
      det_buff.push_back(
        YOLOv8Detection{
          cv::Rect2f(center_x, center_y, box_w, box_h), pred_class, probability, true, class_name});
    }
  }

  // Non-Maximum Suppression filter
  pimpl_->filter_boxes_nms(det_buff, det_buff.size(), pimpl_->nms_threshold);
  float best_score = 0.0f;

  // Log Output
  int iBoxCount = 0;
  for (size_t i = 0; i < det_buff.size(); i++) {
    // Skip the overlapped bounding boxes
    if (det_buff[i].confidence == 0) continue;
    float x1 = det_buff[i].bbox.x - det_buff[i].bbox.width / 2.0f;   // top-left X
    float y1 = det_buff[i].bbox.y - det_buff[i].bbox.height / 2.0f;  // top-left Y
    float x2 = x1 + det_buff[i].bbox.width;                          // bottom-right X
    float y2 = y1 + det_buff[i].bbox.height;                         // bottom-right Y

    // Map coordinates back to original image space
    cv::Point2f top_left = map_coordinates_to_original(cv::Point2f(x1, y1));
    cv::Point2f bottom_right = map_coordinates_to_original(cv::Point2f(x2, y2));

    // Calculate box width and height
    float box_w = bottom_right.x - top_left.x;
    float box_h = bottom_right.y - top_left.y;

    // Ensure box width and height are non-negative
    YOLOv8Detection detection;
    iBoxCount++;

    // Fill detection data
    detection.bbox = cv::Rect(
      static_cast<int>(std::round(top_left.x)), static_cast<int>(std::round(top_left.y)),
      static_cast<int>(std::round(box_w)), static_cast<int>(std::round(box_h)));
    detection.class_id = det_buff[i].class_id;
    detection.confidence = det_buff[i].confidence;
    detection.is_valid = true;
    detection.class_name = det_buff[i].class_name;

    result->detections.push_back(detection);
    best_score = std::max(best_score, detection.confidence);
    RCLCPP_DEBUG(
      get_logger(), "Final detection: %s at: %2f, %2f, %2f, %2f with score %0.2f with id %d",
      detection.class_name.c_str(), detection.bbox.x, detection.bbox.y, detection.bbox.width,
      detection.bbox.height, detection.confidence, detection.class_id);
  }
  return result;
}

}  // namespace rzv_model

