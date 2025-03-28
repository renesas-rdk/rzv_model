#include "rzv_model/hrnetv2_hand_landmark_model.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>

namespace rzv_model
{

HRNetV2HandLandmarkModel::HRNetV2HandLandmarkModel() : HRNetV2Model()
{
  RCLCPP_INFO(get_logger(), "HRNetV2 hand landmark model instance created");
}

HRNetV2HandLandmarkModel::~HRNetV2HandLandmarkModel() = default;

std::string HRNetV2HandLandmarkModel::get_default_model_path() const
{
  // Try to find model using package paths
  try
  {
    std::string install_dir = ament_index_cpp::get_package_share_directory("rzv_model");
    std::string model_path = install_dir + "/config/models/hrnetv2_hand_landmark";
    return model_path;
  }
  catch (const std::exception& e)
  {
    return "";
  }
}

}  // namespace rzv_model
