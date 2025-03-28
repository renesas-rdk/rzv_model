#include "rzv_model/yolox_hand_model.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>

namespace rzv_model
{

YoloxHandModel::YoloxHandModel() : YoloxModel()
{
  RCLCPP_INFO(get_logger(), "YOLOX Hand model instance created");

  set_class_names({ "hand" });
}

YoloxHandModel::~YoloxHandModel() = default;

std::string YoloxHandModel::get_default_model_path() const
{
  // Try to find model using package paths
  try
  {
    std::string install_dir = ament_index_cpp::get_package_share_directory("rzv_model");
    std::string model_path = install_dir + "/config/models/yolox_hand";
    return model_path;
  }
  catch (const std::exception& e)
  {
    return "";
  }
}

}  // namespace rzv_model
