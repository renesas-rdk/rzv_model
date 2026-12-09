cmake_minimum_required(VERSION 3.24)
set(CMAKE_CXX_STANDARD 17)
project(rzv_model)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn)
find_package(spdlog REQUIRED)
find_package(fmt REQUIRED)

# create target
add_library(${PROJECT_NAME} SHARED
  src/platform/DrpAiRuntimeWrapper.cpp
  src/platform/PreRuntimeV2H.cpp
  src/base_model.cpp
  src/drp_scheduler.cpp
  src/utils.cpp
)

# Vendor (Renesas) platform sources: suppress warnings. These files are
# copied from RUHMI MPU DRP-AI3 ($REPO_ROOT/apps).
#
# PreRuntimeV2H.cpp contains a latent UB that manifests when compiled at
# optimization levels below -O3. Force -O3 on the vendor file 
# so Debug / RelWithDebInfo builds still produce correct output.
set_source_files_properties(
  src/platform/DrpAiRuntimeWrapper.cpp
  PROPERTIES
    COMPILE_OPTIONS "-w"
)
set_source_files_properties(
  src/platform/PreRuntimeV2H.cpp
  PROPERTIES
    COMPILE_OPTIONS "-w;-O3;-DNDEBUG"
)

# include directories
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/platform>
)

target_link_libraries(${PROJECT_NAME}
  ${OpenCV_LIBRARIES}
  mmngr
  mmngrbuf
  pthread
  spdlog
  fmt
)

# RUHMI MPU DRP-AI3 runtime and pre-processing runtime for RZ/V2H
target_compile_definitions(${PROJECT_NAME} PRIVATE V2H)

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

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_targets(${PROJECT_NAME})
ament_export_dependencies(spdlog fmt OpenCV)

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
