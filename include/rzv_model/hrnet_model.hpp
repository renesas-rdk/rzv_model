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
};

struct KeyPointResult : public ModelResult
{
  std::vector<KeyPoint> keypoints;
};

class HRNetModel : public BaseModel
{
public:
  explicit HRNetModel();
  ~HRNetModel() override;

protected:
  cv::Mat preprocess(const cv::Mat& input_image) override;
  cv::Mat inference(const cv::Mat& processed) override;
  std::unique_ptr<ModelResult> postprocess(const cv::Mat& raw_output) override;

private:
  const int input_height_ = 256;
  const int input_width_ = 192;
  const int num_joints_ = 17;
  const float confidence_threshold_ = 0.3f;

  cv::Size input_size_;
  float scale_factor_;
  cv::Point2f offset_;
};

}  // namespace rzv_model