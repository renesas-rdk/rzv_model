#pragma once

#include "rzv_model/base_model.hpp"

namespace rzv_model
{
struct KeyPoint
{
  float x;
  float y;
  float confidence;
  int class_id;
  bool is_valid{ true };
};

struct KeyPointResult : public ModelResult
{
  std::vector<KeyPoint> keypoints;
};

class HRNetModel : public BaseModel
{
public:
  explicit HRNetModel(const std::string& model_path = "");
  ~HRNetModel() override;

protected:
  cv::Mat preprocess(const ModelInput& input) override;
  std::unique_ptr<ModelResult> postprocess(const cv::Mat& raw_output) override;

  void extract_model_specific_shapes(const ModelShapeInfo& shape_info) override;

private:
  // Default values used if model inspection fails
  int input_height_ = 256;
  int input_width_ = 192;
  int num_joints_ = 17;
  int output_height_ = 64;
  int output_width_ = 48;
  float confidence_threshold_ = 0.3f;

  cv::Rect current_roi_;
  cv::Size input_size_;
  float scale_factor_;
  cv::Point2f offset_;

  std::string default_model_path();
};

}  // namespace rzv_model