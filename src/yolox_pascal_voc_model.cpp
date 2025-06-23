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
#include "rzv_model/yolox_pascal_voc_model.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>

namespace rzv_model
{

YoloxPascalVocModel::YoloxPascalVocModel() : YoloxModel()
{
  RCLCPP_INFO(get_logger(), "YOLOX PASCAL VOC model instance created");

  set_class_names({"aeroplane",   "bicycle", "bird",  "boat",      "bottle",
                   "bus",         "car",     "cat",   "chair",     "cow",
                   "diningtable", "dog",     "horse", "motorbike", "person",
                   "pottedplant", "sheep",   "sofa",  "train",     "tvmonitor"});
}

YoloxPascalVocModel::~YoloxPascalVocModel() = default;

std::string YoloxPascalVocModel::get_default_model_path() const
{
  // Try to find model using package paths
  try {
    std::string install_dir = ament_index_cpp::get_package_share_directory("rzv_model");
    std::string model_path = install_dir + "/config/models/yolox_pascal_voc";
    return model_path;
  } catch (const std::exception & e) {
    return "";
  }
}

}  // namespace rzv_model
