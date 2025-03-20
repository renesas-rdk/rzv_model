#pragma once

#include "rzv_model/base_model.hpp"
#include <memory>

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
  explicit HRNetModel();
  ~HRNetModel() override;
  HRNetModel(const HRNetModel&) = delete;
  HRNetModel& operator=(const HRNetModel&) = delete;

protected:
  std::string get_default_model_path() const override;
  void extract_model_specific_shapes(const ModelShapeInfo& shape_info) override;

  cv::Mat preprocess(const ModelInput& input) override;
  cv::Mat software_preprocess(const ModelInput& input) override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat>& output_tensors) override;

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};

}  // namespace rzv_model