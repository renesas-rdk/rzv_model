#pragma once

#include "rzv_model/rtmpose_model.hpp"

namespace rzv_model
{

class RTMPoseHandModel : public RTMPoseModel
{
public:
  RTMPoseHandModel();
  virtual ~RTMPoseHandModel();

protected:
  std::string get_default_model_path() const override;
};

}  // namespace rzv_model