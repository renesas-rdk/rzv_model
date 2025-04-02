#pragma once

#include "rzv_model/base_model.hpp"
#include <memory>
#include <vector>
#include <opencv2/opencv.hpp>

namespace rzv_model
{

struct YOLOXDetection
{
  cv::Rect bbox;
  int class_id;
  float confidence;
  bool is_valid = false;
  std::string class_name;
};

struct YOLOXDetectionResult : public ModelResult
{
  std::vector<YOLOXDetection> detections;
};

class YoloxModel : public BaseModel
{
public:
  YoloxModel();
  virtual ~YoloxModel();

  void set_class_names(const std::vector<std::string>& class_names);
  void set_confidence_threshold(float threshold);
  void set_iou_threshold(float threshold);

  float get_confidence_threshold() const;
  float get_iou_threshold() const;
  const std::vector<std::string>& get_class_names() const;

  // Usage examples for running the model:
  // 1. Using the templated run method (recommended):
  //    auto result = model->run<rzv_model::YOLOXDetectionResult>(input);
  //
  // 2. Alternatively, if you're working with the base class:
  //    auto base_result = model->run(input);
  //    auto typed_result = dynamic_cast<rzv_model::YOLOXDetectionResult*>(base_result.get());

protected:
  cv::Mat preprocess(const ModelInput& input) override;
  cv::Mat fallback_preprocess(const ModelInput& input) override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat>& output_tensors) override;

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};

}  // namespace rzv_model
