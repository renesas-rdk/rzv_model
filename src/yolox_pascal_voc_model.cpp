#include "rzv_model/yolox_pascal_voc_model.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>

namespace rzv_model
{

YoloxPascalVocModel::YoloxPascalVocModel() : YoloxModel()
{
  RCLCPP_INFO(get_logger(), "YOLOX PASCAL VOC model instance created");

  set_class_names({ "aeroplane", "bicycle",     "bird",  "boat",        "bottle", "bus",      "car",
                    "cat",       "chair",       "cow",   "diningtable", "dog",    "horse",    "motorbike",
                    "person",    "pottedplant", "sheep", "sofa",        "train",  "tvmonitor" });
}

YoloxPascalVocModel::~YoloxPascalVocModel() = default;

std::string YoloxPascalVocModel::get_default_model_path() const
{
  // Try to find model using package paths
  try
  {
    std::string install_dir = ament_index_cpp::get_package_share_directory("rzv_model");
    std::string model_path = install_dir + "/config/models/yolox_pascal_voc";
    return model_path;
  }
  catch (const std::exception& e)
  {
    return "";
  }
}

}  // namespace rzv_model
