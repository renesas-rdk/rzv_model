#pragma once

#include "rzv_model/base_model.hpp"
#include <memory>

namespace rzv_model
{

class HRNetV2Model : public BaseModel
{
public:
  HRNetV2Model();
  virtual ~HRNetV2Model();

  std::unique_ptr<KeyPointResult> run(const ModelInput& input)
  {
    auto result = BaseModel::run(input);
    return std::unique_ptr<KeyPointResult>(static_cast<KeyPointResult*>(result.release()));
  }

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