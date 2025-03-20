#pragma once

#include "rzv_model/base_model.hpp"
#include <memory>
#include <vector>
#include <opencv2/opencv.hpp>

namespace rzv_model
{

struct Detection
{
  cv::Rect bbox;
  int class_id;
  float confidence;
  bool is_valid = false;
};

struct DetectionResult : public ModelResult
{
  std::vector<Detection> detections;
};

class YOLOHandModel : public BaseModel
{
public:
  YOLOHandModel();
  virtual ~YOLOHandModel();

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
