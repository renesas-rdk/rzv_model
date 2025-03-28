#pragma once

#include "rzv_model/hrnetv2_model.hpp"

namespace rzv_model
{

class HRNetV2HandLandmarkModel : public HRNetV2Model
{
public:
  HRNetV2HandLandmarkModel();
  virtual ~HRNetV2HandLandmarkModel();

protected:
  std::string get_default_model_path() const override;
};

}  // namespace rzv_model