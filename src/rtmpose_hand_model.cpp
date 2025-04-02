#include "rzv_model/rtmpose_hand_model.hpp"
#include <ament_index_cpp/get_package_share_directory.hpp>

namespace rzv_model
{

RTMPoseHandModel::RTMPoseHandModel() : RTMPoseModel()
{
  RCLCPP_INFO(get_logger(), "RTMPose hand model instance created");
}

RTMPoseHandModel::~RTMPoseHandModel() = default;

std::string RTMPoseHandModel::get_default_model_path() const
{
  // Try to find model using package paths
  try
  {
    std::string install_dir = ament_index_cpp::get_package_share_directory("rzv_model");
    std::string model_path = install_dir + "/config/models/rtmpose_hand";
    return model_path;
  }
  catch (const std::exception& e)
  {
    return "";
  }
}

}  // namespace rzv_model
