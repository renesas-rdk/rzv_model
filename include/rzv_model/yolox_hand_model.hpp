#pragma once

#include "rzv_model/yolox_model.hpp"

namespace rzv_model
{

class YoloxHandModel : public YoloxModel
{
public:
  YoloxHandModel();
  virtual ~YoloxHandModel();

protected:
  std::string get_default_model_path() const override;
};

}  // namespace rzv_model
