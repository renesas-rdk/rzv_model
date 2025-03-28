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

class HRNetV2Model : public BaseModel
{
public:
  explicit HRNetV2Model();
  ~HRNetV2Model() override;
  HRNetV2Model(const HRNetV2Model&) = delete;
  HRNetV2Model& operator=(const HRNetV2Model&) = delete;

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