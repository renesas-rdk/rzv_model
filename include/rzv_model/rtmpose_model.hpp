#pragma once

#include "rzv_model/base_model.hpp"
#include <memory>

namespace rzv_model
{

class RTMPoseModel : public BaseModel
{
public:
  RTMPoseModel();
  virtual ~RTMPoseModel();

  // Usage examples for running the model:
  // 1. Using the templated run method (recommended):
  //    auto result = model->run<rzv_model::KeyPointResult>(input);
  //
  // 2. Alternatively, if you're working with the base class:
  //    auto base_result = model->run(input);
  //    auto typed_result = dynamic_cast<rzv_model::KeyPointResult*>(base_result.get());

protected:
  std::string get_default_model_path() const override;
  void extract_model_specific_shapes(const ModelShapeInfo& shape_info) override;
  cv::Mat preprocess(const ModelInput& input) override;
  cv::Mat fallback_preprocess(const ModelInput& input) override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat>& output_tensors) override;

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};

}  // namespace rzv_model
