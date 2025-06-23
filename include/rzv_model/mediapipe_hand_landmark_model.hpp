// ********************************************************************************************************************
// Copyright [2025] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
// ********************************************************************************************************************
#pragma once

#include <memory>

#include "rzv_model/base_model.hpp"

namespace rzv_model
{

struct HandLandmarkResult : public KeyPointResult
{
  float handedness;  // Value representing left (0) or right (1) hand
};

class MediaPipeHandLandmarkModel : public BaseModel
{
public:
  MediaPipeHandLandmarkModel();
  virtual ~MediaPipeHandLandmarkModel();

  // Usage examples:
  // 1. Using the templated run method (recommended):
  //    auto result = model->run<rzv_model::HandLandmarkResult>(input);
  //
  // 2. Alternatively, if you're working with the base class:
  //    auto base_result = model->run(input);
  //    auto typed_result = dynamic_cast<rzv_model::HandLandmarkResult*>(base_result.get());

protected:
  std::string get_default_model_path() const override;
  void extract_model_specific_shapes(const ModelShapeInfo & shape_info) override;
  cv::Mat preprocess(const ModelInput & input) override;
  cv::Mat fallback_preprocess(const ModelInput & input) override;
  std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat> & output_tensors) override;

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};

}  // namespace rzv_model
