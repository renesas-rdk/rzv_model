cmake_minimum_required(VERSION 3.24)
set(CMAKE_CXX_STANDARD 17)
project(rzv_model)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)

add_definitions(-DMERA_DRP_RUNTIME)

# create target
add_library(${PROJECT_NAME} SHARED
  src/platform/MeraDrpRuntimeWrapper.cpp
  src/platform/PreRuntimeV2H.cpp
  src/base_model.cpp
  src/hrnetv2_hand_landmark_model.cpp
  src/hrnetv2_model.cpp
  src/mediapipe_hand_landmark_model.cpp
  src/rtmpose_model.cpp
  src/rtmpose_hand_model.cpp
  src/utils.cpp
)

# suppress warnings for wrapper files
set_source_files_properties(src/platform/MeraDrpRuntimeWrapper.cpp PROPERTIES COMPILE_OPTIONS -w)
set_source_files_properties(src/platform/PreRuntimeV2H.cpp PROPERTIES COMPILE_OPTIONS -w)

# include directories
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/platform>
  $<BUILD_INTERFACE:/usr/include/renesas>
  $<BUILD_INTERFACE:/usr/include/renesas/opencv4>
  $<BUILD_INTERFACE:$ENV{TVM_HOME}/include>
  $<BUILD_INTERFACE:$ENV{TVM_HOME}/3rdparty/dlpack/include>
  $<BUILD_INTERFACE:$ENV{TVM_HOME}/3rdparty/dmlc-core/include>
  $<BUILD_INTERFACE:$ENV{TVM_HOME}/3rdparty/compiler-rt>
  $<BUILD_INTERFACE:$ENV{TVM_ROOT}/3rdparty/asio/asio/include>
  $<BUILD_INTERFACE:$ENV{TVM_ROOT}/3rdparty/spdlog/include>
  $<BUILD_INTERFACE:$ENV{TVM_ROOT}/apps/include>
)

# ROS2 dependencies
ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  ament_index_cpp
  geometry_msgs
  diagnostic_msgs
)

# Non-ROS2 dependencies
if(NOT DEFINED RENESAS_LIB_PATH) # Allow overriding via cross compilation
  set(RENESAS_LIB_PATH "/usr/lib/aarch64-linux-gnu/renesas")
endif()

target_link_libraries(${PROJECT_NAME}
  ${RENESAS_LIB_PATH}/libopencv_core.so
  ${RENESAS_LIB_PATH}/libopencv_imgproc.so
  mmngr
  mmngrbuf
  mera2_runtime
  mera2_plan_io
  drp_tvm_rt
)

# Enable DRP-AI accelerated inference mode for Renesas RZ/V series
target_compile_definitions(${PROJECT_NAME} PUBLIC KDLDRPAI)

# Optimize for ARM Cortex-A55 architecture
target_compile_options(${PROJECT_NAME} PRIVATE -mtune=cortex-a55)

install(
  TARGETS ${PROJECT_NAME} EXPORT ${PROJECT_NAME}
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY include/
  DESTINATION include/
)

install(
  DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config/
)

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_targets(${PROJECT_NAME})
ament_export_dependencies(
  rclcpp
  ament_index_cpp
  geometry_msgs
  diagnostic_msgs
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
