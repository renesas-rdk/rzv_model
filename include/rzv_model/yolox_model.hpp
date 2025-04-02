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

  std::unique_ptr<YOLOXDetectionResult> run(const ModelInput& input)
  {
    auto result = BaseModel::run(input);
    return std::unique_ptr<YOLOXDetectionResult>(static_cast<YOLOXDetectionResult*>(result.release()));
  }

protected:
  std::string get_default_model_path() const override;
  cv::Mat preprocess(const ModelInput& input) override;
  cv::Mat software_preprocess(const ModelInput& input) override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat>& output_tensors) override;

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};

}  // namespace rzv_model
