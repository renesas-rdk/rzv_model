#pragma once

#include "rzv_model/yolox_model.hpp"

namespace rzv_model
{

class GoldYoloxHandModel : public YoloxModel
{
public:
  GoldYoloxHandModel();
  virtual ~GoldYoloxHandModel();

protected:
  std::string get_default_model_path() const override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat>& output_tensors) override;
};

}  // namespace rzv_model
