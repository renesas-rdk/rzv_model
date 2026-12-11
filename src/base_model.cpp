// ********************************************************************************************************************
// Copyright [2026] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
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
#include "rzv_model/base_model.hpp"

#include <fcntl.h>   // for O_RDWR
#include <unistd.h>  // for open/close

#include <chrono>
#include <filesystem>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>

#include "rzv_model/drp_scheduler.hpp"

// Renesas specific
#include <linux/drpai.h>
#ifdef __cplusplus
extern "C" {
#endif
#include <mmngr_buf_user_public.h>
#include <mmngr_user_public.h>
#ifdef __cplusplus
}
#endif

// Suppress warnings from DRPAI headers
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "platform/DrpAiRuntimeWrapper.h"
#include "platform/Fp16Utils.h"
#include "platform/PreRuntime.h"
#pragma GCC diagnostic pop

// Parse the model metadata files
#include <fstream>
#include <regex>
#include <sstream>

namespace rzv_model
{

struct DmaBuffer
{
  uint32_t index;
  uint32_t buffer_fd;
  uint32_t size;
  uint32_t physical_address;
  void * memory;
};

class BaseModel::Impl
{
public:
  PreRuntime * pre_runtime_;
  DrpAiRuntimeWrapper * drp_runtime_;

  Impl()
  {
    // Try to retrieve an existing logger named "Model"
    logger_ = spdlog::get("Model");
    if (!logger_) {
      // The logger was not registered, so need do it.
      logger_ = spdlog::stdout_color_mt("Model");

      // Set default to info
      logger_->set_level(spdlog::level::info);
    }

    // Load levels from environment first
    spdlog::cfg::load_env_levels();

    // Set log message format
    logger_->set_pattern("[Model] [%^%l%$] %v");

    // Initialize the runtime objects
    pre_runtime_ = new PreRuntime();
    drp_runtime_ = new DrpAiRuntimeWrapper();

    // Use the singleton instance
    if (!Drpai::get_instance().initialize()) {
      logger_->error("Failed to initialize DRPAI device");
    } else {
      logger_->debug("DRPAI device initialized successfully");
    }

    if (drpai_buffer_ == nullptr) {
      logger_->error("Failed to allocate DMA buffer");
    }

    // Initialize last parameter values
    last_width_ = 0;
    last_height_ = 0;
    last_crop_width_ = 0;
    last_crop_height_ = 0;
    last_crop_x_ = 0;
    last_crop_y_ = 0;

    // Default padding color is black
    padding_color_ = cv::Scalar(0, 0, 0);
  }
  ~Impl()
  {
    free_dma_buffer(drpai_buffer_);

    // Clean up the runtime objects
    if (pre_runtime_) {
      delete pre_runtime_;
      pre_runtime_ = nullptr;
    }

    if (drp_runtime_) {
      delete drp_runtime_;
      drp_runtime_ = nullptr;
    }
  }

  class Drpai
  {
  public:
    static constexpr uint32_t DRPAI_MAX_FREQ = 2;
    static constexpr const char * DRPAI_DEVICE = "/dev/drpai0";

    // Get the singleton instance
    static Drpai & get_instance()
    {
      static Drpai instance;
      return instance;
    }

    // Delete copy and move constructors/assignments
    Drpai(const Drpai &) = delete;
    Drpai & operator=(const Drpai &) = delete;
    Drpai(Drpai &&) = delete;
    Drpai & operator=(Drpai &&) = delete;

    ~Drpai() { close(); }

    uint64_t get_start_addr(uint64_t model_size)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (fd_ < 0) return 0;

      uint64_t return_addr = current_start_addr_;
      if (model_size > 0 && (current_start_addr_ + model_size <= max_start_addr_))
        current_start_addr_ += model_size;
      else
        return UINT64_MAX;  // Indicate buffer overflow

      return return_addr;
    }

    bool read_block(uint64_t start_64byte_algined_addr, void * data, uint32_t size)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (fd_ < 0) return false;

      drpai_data_t drpai_data;
      drpai_data.address = start_64byte_algined_addr;
      drpai_data.size = size;
      if (ioctl(fd_, DRPAI_ASSIGN, &drpai_data) == -1) return false;

      if (::read(fd_, data, size) == -1) return false;

      return true;
    }

    bool write_block(uint64_t start_64byte_algined_addr, const void * data, uint32_t size)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (fd_ < 0) return false;

      drpai_data_t drpai_data;
      drpai_data.address = start_64byte_algined_addr;
      drpai_data.size = size;
      if (ioctl(fd_, DRPAI_ASSIGN, &drpai_data) == -1) return false;

      if (::write(fd_, data, size) == -1) return false;

      return true;
    }

    bool initialize()
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (fd_ >= 0) return true;  // Already initialized

      if (!open()) return false;

      if (!set_freq()) {
        close();
        return false;
      }

      drpai_data_t drpai_data;
      if (ioctl(fd_, DRPAI_GET_DRPAI_AREA, &drpai_data) == -1) {
        close();
        return false;
      }
      current_start_addr_ = drpai_data.address;
      max_start_addr_ = drpai_data.address + drpai_data.size;

      return true;
    }

  private:
    // Private constructor for singleton
    Drpai() { fd_ = -1; }

    bool open(const std::string & device = DRPAI_DEVICE)
    {
      if (fd_ >= 0) return true;  // Already open

      fd_ = ::open(device.c_str(), O_RDWR);
      if (fd_ < 0) return false;

      return true;
    }

    void close()
    {
      if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
      }
    }

    bool set_freq()
    {
      if (fd_ < 0) return false;

      uint32_t freq = DRPAI_MAX_FREQ;

      if (ioctl(fd_, DRPAI_SET_DRP_MAX_FREQ, &freq) == -1) return false;

      if (ioctl(fd_, DRPAI_SET_DRPAI_FREQ, &freq) == -1) return false;

      return true;
    }

    int fd_;
    uint64_t current_start_addr_;
    uint64_t max_start_addr_;
    std::mutex mutex_;  // Protect access to the DRPAI device
  };

  static constexpr uint32_t DRPAI_BUFFER_SIZE = 1920 * 1920 * 4;  // Max size supported

  std::shared_ptr<spdlog::logger> logger_;
  std::unique_ptr<DmaBuffer> drpai_buffer_ = allocate_dma_buffer(DRPAI_BUFFER_SIZE);
  std::vector<cv::Mat> output_tensors_;

  // Output names of the model (with the "_post" suffix of the DRP-AI runtime), in the
  // order of the ONNX model outputs
  std::vector<std::string> output_names_;
  // output_order_[i] = DRP-AI runtime output index of the i-th model output
  std::vector<int32_t> output_order_;
  // Input data type of the DRP-AI model (FP32 or FP16)
  InOutDataType input_type_ = InOutDataType::FLOAT32;
  std::vector<uint16_t> input_fp16_;
  bool drpai_preprocess_loaded_ = false;
  bool drpai_model_loaded_ = false;
  ModelShapeInfo shape_info_;
  uint64_t preprocess_drp_param_addr_ = 0;

  // Cache for DRP parameters to avoid unnecessary updates
  uint32_t last_width_ = 0;
  uint32_t last_height_ = 0;
  uint32_t last_crop_width_ = 0;
  uint32_t last_crop_height_ = 0;
  uint32_t last_crop_x_ = 0;
  uint32_t last_crop_y_ = 0;

  // Padding color for letterboxing
  cv::Scalar padding_color_;

  // Whether the network expects BGR (true) or RGB (false) channel order.
  bool bgr_input_ = false;

  // Structure to record transformation parameters for coordinate recovery
  struct TransformationParams
  {
    // Original image properties
    cv::Size original_size;
    cv::Rect original_roi;
    float original_scale;

    // Preprocessed image properties
    cv::Rect preprocessed_roi;
    float preprocessed_roi_scale;
    cv::Rect preprocessed_roi_padding;

    bool sw_crop;
    bool processed;
    bool sw_preprocess;

    TransformationParams()
    : original_size(0, 0),
      original_roi(0, 0, 0, 0),
      original_scale(1.0f),
      preprocessed_roi(0, 0, 0, 0),
      preprocessed_roi_scale(1.0f),
      preprocessed_roi_padding(0, 0, 0, 0),
      sw_crop(false),
      processed(false),
      sw_preprocess(false)
    {
    }
  };

  // Store the latest transformation parameters
  TransformationParams transform_params_;

  std::unique_ptr<DmaBuffer> allocate_dma_buffer(const uint32_t size)
  {
    auto dma_buffer = std::make_unique<DmaBuffer>();
    if (!dma_buffer) {
      logger_->error("Failed to allocate DMA buffer");
      return nullptr;
    }

    MMNGR_ID memory_id;
    uint32_t physical_addr;
    void * virtual_addr;
    int dma_fd;

    dma_buffer->size = size;
    mmngr_alloc_in_user_ext(
      &memory_id, dma_buffer->size, &physical_addr, &virtual_addr, MMNGR_VA_SUPPORT_CACHED, NULL);
    if (!virtual_addr) {
      logger_->error("Failed to map virtual memory");
      return nullptr;
    }

    memset(virtual_addr, 0, dma_buffer->size);
    dma_buffer->index = memory_id;
    dma_buffer->memory = virtual_addr;
    dma_buffer->physical_address = physical_addr;
    mmngr_export_start_in_user_ext(&memory_id, dma_buffer->size, physical_addr, &dma_fd, NULL);
    dma_buffer->buffer_fd = dma_fd;

    return dma_buffer;
  }

  void free_dma_buffer(std::unique_ptr<DmaBuffer> & dma_buffer)
  {
    if (!dma_buffer) {
      logger_->debug("Attempted to free null DMA buffer");
      return;
    }
    mmngr_free_in_user_ext(dma_buffer->index);
    dma_buffer.reset();
  }

  void flush_dma_buffer(std::unique_ptr<DmaBuffer> & dma_buffer)
  {
    if (!dma_buffer) {
      logger_->debug("Attempted to flush null DMA buffer");
      return;
    }
    mmngr_flush(dma_buffer->index, 0, dma_buffer->size);
  }

  bool load_preprocess(const std::string & model_path)
  {
    drpai_preprocess_loaded_ = false;

    std::filesystem::path preprocess_path = std::filesystem::path(model_path) / "preprocess";
    if (!std::filesystem::is_directory(preprocess_path)) {
      logger_->info("No preprocess found in {}", model_path.c_str());
      return false;
    }

    uint64_t model_size = inspect_model_memory_size(preprocess_path.string());
    uint64_t start_addr = Drpai::get_instance().get_start_addr(model_size);
    if (start_addr == 0) {
      logger_->error("Failed to get DRPAI start address");
      return false;
    } else if (start_addr == UINT64_MAX) {
      logger_->error("DRPAI memory buffer overflow when allocating for preprocess");
      logger_->error("Please update the DRPAI memory settings in the device tree");
      return false;
    }
    logger_->info("DRPAI preprocess start address: 0x{}", start_addr);

    if (pre_runtime_->Load(preprocess_path.string(), start_addr) != 0) {
      logger_->error("Failed to load preprocess");
      return false;
    }

    drpai_preprocess_loaded_ = true;

    preprocess_drp_param_addr_ = inspect_drp_param_offset(preprocess_path.string()) + start_addr;
    logger_->info("Preprocess drp_param offset: 0x{}", preprocess_drp_param_addr_);

    return inspect_preprocess_params(preprocess_path.string());
  }

  void update_preprocess_drp_param()
  {
    if (!drpai_preprocess_loaded_ || preprocess_drp_param_addr_ == 0) {
      logger_->debug("Preprocess not loaded or parameters address not available");
      return;
    }

    // Determine input dimensions and crop parameters based on transformation mode
    uint32_t width, height, crop_width, crop_height, crop_x, crop_y;

    if (transform_params_.sw_crop) {
      // Feed software cropped image and bypass hardware crop
      width = transform_params_.preprocessed_roi.width;
      height = transform_params_.preprocessed_roi.height;
      crop_width = width;
      crop_height = height;
      crop_x = 0;
      crop_y = 0;
    } else {
      // Feed original image and use hardware crop
      width = static_cast<uint32_t>(
        transform_params_.original_size.width * transform_params_.original_scale);
      height = static_cast<uint32_t>(
        transform_params_.original_size.height * transform_params_.original_scale);
      crop_width = transform_params_.preprocessed_roi.width;
      crop_height = transform_params_.preprocessed_roi.height;
      crop_x = transform_params_.preprocessed_roi.x;
      crop_y = transform_params_.preprocessed_roi.y;
    }

    // Check if parameters match the last set values, skip update if identical
    bool params_changed =
      (width != last_width_ || height != last_height_ || crop_width != last_crop_width_ ||
       crop_height != last_crop_height_ || crop_x != last_crop_x_ || crop_y != last_crop_y_);

    if (!params_changed) {
      logger_->debug("Skipping DRP parameter update - values unchanged");
      return;
    }

    // Cache the current parameters for future comparison
    last_width_ = width;
    last_height_ = height;
    last_crop_width_ = crop_width;
    last_crop_height_ = crop_height;
    last_crop_x_ = crop_x;
    last_crop_y_ = crop_y;

    logger_->debug("-------- Update preprocess DRP parameters --------");
    logger_->debug("Preprocess input dimensions: {}x{}", width, height);
    logger_->debug("Preprocess crop dimensions: {}x{}", crop_width, crop_height);
    logger_->debug("Preprocess crop position: ({}, {})", crop_x, crop_y);
    logger_->debug("--------------------------------------------------");

    // DRPAI parameter address aligned to 64 bytes
    uint8_t para_data[128];
    if (!Drpai::get_instance().read_block(
          preprocess_drp_param_addr_, para_data, sizeof(para_data))) {
      logger_->error("Failed to read preprocess parameters");
      return;
    }

    // Helper function to update operator parameters
    auto update_param = [&para_data, this](
                          uint32_t operator_offset, uint32_t param_offset, uint32_t value,
                          size_t size, const char * op_name, const char * param_name) {
      uint32_t addr = operator_offset + param_offset;
      if (addr + size > sizeof(para_data))  // More precise bounds check
      {
        logger_->error(
          "Parameter address out of bounds: {}:{} at offset {}", op_name, param_name, addr);
        return;
      }

      if (size == 2) {
        *reinterpret_cast<uint16_t *>(para_data + addr) = static_cast<uint16_t>(value);
      } else if (size == 4) {
        *reinterpret_cast<uint32_t *>(para_data + addr) = value;
      } else {
        logger_->error("Unsupported parameter size: {} for {}:{}", size, op_name, param_name);
      }
    };

    // Update the input dimensions for relevant operators
    // conv_yuv2rgb operator
    update_param(0, 8, width, 2, "conv_yuv2rgb", "IMG_IWIDHT");
    update_param(0, 10, height, 2, "conv_yuv2rgb", "IMG_IHEIGHT");
    update_param(0, 16, width, 2, "conv_yuv2rgb", "IMG_OWIDTH");
    update_param(0, 18, height, 2, "conv_yuv2rgb", "IMG_OHEIGHT");

    // crop operator
    update_param(56, 8, width, 2, "crop", "IMG_IWIDHT");
    update_param(56, 10, height, 2, "crop", "IMG_IHEIGHT");
    update_param(56, 16, crop_width, 2, "crop", "IMG_OWIDTH");
    update_param(56, 18, crop_height, 2, "crop", "IMG_OHEIGHT");
    update_param(56, 48, crop_x, 2, "crop", "CROP_POS_X");
    update_param(56, 50, crop_y, 2, "crop", "CROP_POS_Y");

    // resize_hwc operator
    update_param(112, 8, crop_width, 2, "resize_hwc", "IMG_IWIDHT");
    update_param(112, 10, crop_height, 2, "resize_hwc", "IMG_IHEIGHT");

    // Write the updated parameters back to DRPAI
    if (!Drpai::get_instance().write_block(
          preprocess_drp_param_addr_, para_data, sizeof(para_data))) {
      logger_->error("Failed to write preprocess parameters");
    }
  }

  uint32_t inspect_drp_param_offset(const std::string & preprocess_path)
  {
    std::string addr_map_path = preprocess_path + "/addr_map.txt";
    std::ifstream addr_map_file(addr_map_path);

    if (!addr_map_file.is_open()) {
      logger_->warn("Could not open addr_map.txt file: {}", addr_map_path.c_str());
      return 0;
    }

    std::string line;
    uint32_t drp_param_addr = 0;

    // Read through the file line by line
    while (std::getline(addr_map_file, line)) {
      std::istringstream iss(line);
      std::string section_name;
      uint32_t addr = 0;
      uint32_t size = 0;

      // Parse the line format: "section_name addr size"
      iss >> section_name >> std::hex >> addr >> size;

      // Check if this is the drp_param section
      if (section_name == "drp_param") {
        drp_param_addr = addr;
        break;
      }
    }

    if (drp_param_addr == 0) {
      logger_->warn("drp_param section not found in addr_map.txt");
    }

    return drp_param_addr;
  }

  bool inspect_preprocess_params(const std::string & preprocess_path)
  {
    std::string param_file_path = preprocess_path + "/drp_param_info.txt";
    std::ifstream param_file(param_file_path);
    if (!param_file.is_open()) {
      logger_->warn("Could not open preprocess param file: {}", param_file_path.c_str());
      return false;
    }

    logger_->debug("Reading preprocess params from {}", param_file_path.c_str());
    std::string line;
    int64_t input_width = 0;
    int64_t input_height = 0;
    bool width_found = false;
    bool height_found = false;

    while (std::getline(param_file, line)) {
      // Check for IMG_IWIDHT parameter (note the spelling in the file)
      if (line.find("Param:IMG_IWIDHT") != std::string::npos) {
        size_t value_pos = line.find("Value:");
        if (value_pos != std::string::npos) {
          size_t comma_pos = line.find(",", value_pos);
          if (comma_pos != std::string::npos) {
            std::string value_str = line.substr(value_pos + 6, comma_pos - (value_pos + 6));
            try {
              input_width = std::stoll(value_str);
              width_found = true;
            } catch (const std::exception & e) {
              logger_->error("Failed to parse input width: {}", e.what());
            }
          }
        }
      }
      // Check for IMG_IHEIGHT parameter
      else if (line.find("Param:IMG_IHEIGHT") != std::string::npos) {
        size_t value_pos = line.find("Value:");
        if (value_pos != std::string::npos) {
          size_t comma_pos = line.find(",", value_pos);
          if (comma_pos != std::string::npos) {
            std::string value_str = line.substr(value_pos + 6, comma_pos - (value_pos + 6));
            try {
              input_height = std::stoll(value_str);
              height_found = true;
            } catch (const std::exception & e) {
              logger_->error("Failed to parse input height: {}", e.what());
            }
          }
        }
      }

      // If we found both parameters, we can stop reading the file
      if (width_found && height_found) {
        break;
      }
    }

    // Store the parameters in the implementation if found
    if (width_found && height_found) {
      logger_->info("Preprocess expects max input dimensions: {}x{}", input_width, input_height);
      return true;
    } else {
      logger_->error("Could not find preprocess input dimensions in {}", param_file_path.c_str());
      return false;
    }
  }

  bool load_inference(const std::string & model_path)
  {
    drpai_model_loaded_ = false;

    uint64_t model_size = inspect_model_memory_size(model_path);
    uint64_t start_addr = Drpai::get_instance().get_start_addr(model_size);
    if (start_addr == 0) {
      logger_->error("Failed to get DRPAI start address");
      return false;
    } else if (start_addr == UINT64_MAX) {
      logger_->error("DRPAI memory buffer overflow when allocating for preprocess");
      logger_->error("Please update the DRPAI memory settings in the device tree");
      return false;
    }
    logger_->info("DRPAI inference start address: 0x{}", start_addr);

    if (!drp_runtime_->LoadModel(model_path, start_addr)) {
      logger_->error("Failed to load model");
      return false;
    }

    auto input_info = drp_runtime_->GetInputInfo();
    if (!input_info.empty()) {
      input_type_ = std::get<2>(input_info[0]);
    }
    resolve_output_order();

    drpai_model_loaded_ = true;
    return true;
  }

  // The DRP-AI runtime may list the outputs in another order than the ONNX model.
  // Map them by name so that output_tensors_ keeps the ONNX output order.
  void resolve_output_order()
  {
    auto output_info = drp_runtime_->GetOutputInfo();
    const int32_t num_output = static_cast<int32_t>(output_info.size());

    output_order_.clear();
    if (output_names_.size() == output_info.size()) {
      for (const auto & name : output_names_) {
        int32_t index = -1;
        for (int32_t i = 0; i < num_output; i++) {
          if (std::get<0>(output_info[i]) == name) {
            index = i;
            break;
          }
        }
        if (index < 0) {
          logger_->warn("Output {} not found in the DRP-AI runtime outputs", name);
          output_order_.clear();
          break;
        }
        output_order_.push_back(index);
      }
    } else if (!output_names_.empty()) {
      logger_->warn(
        "The model metadata lists {} outputs, the DRP-AI runtime {}", output_names_.size(),
        output_info.size());
    }

    if (output_order_.empty()) {
      logger_->warn("Using the output order of the DRP-AI runtime");
      for (int32_t i = 0; i < num_output; i++) {
        output_order_.push_back(i);
      }
    }
    for (size_t i = 0; i < output_order_.size(); i++) {
      logger_->debug(
        "Model output {} = runtime output {} ({})", i, output_order_[i],
        std::get<0>(output_info[output_order_[i]]));
    }
  }

  void set_input(const cv::Mat & processed)
  {
    if (input_type_ == InOutDataType::FLOAT16) {
      const float * src = processed.ptr<float>();
      const size_t count = processed.total() * processed.channels();
      input_fp16_.resize(count);
      for (size_t i = 0; i < count; i++) {
        input_fp16_[i] = fp16_utils::from_float(src[i]);
      }
      drp_runtime_->SetInput(0, input_fp16_.data());
    } else {
      drp_runtime_->SetInput(0, processed.ptr<float>());
    }
  }

  bool load_model(const std::string & model_path)
  {
    logger_->info("Loading model from path: {}", model_path.c_str());

    // Check if model path exists and is a directory
    if (!std::filesystem::exists(model_path) || !std::filesystem::is_directory(model_path)) {
      logger_->error("Model path does not exist or is not a directory: {}", model_path.c_str());
      return false;
    }

    // First parse the model metadata files to extract shape information
    if (!inspect_model_shapes(model_path)) {
      logger_->warn("Failed to parse model shapes from the model metadata, using defaults");
      // Continue loading even if shape inspection fails
    }

    // Load preprocessing if available
    bool preprocess_success = load_preprocess(model_path);
    if (!preprocess_success) {
      logger_->warn("Failed to load preprocessing module, software preprocessing will be used");
      // Continue without preprocessing
    }

    // Load the inference model (this is required)
    if (!load_inference(model_path)) {
      logger_->error("Failed to load inference model");
      return false;
    }

    logger_->info("Model loaded successfully from: {}", model_path.c_str());
    return true;
  }

  uint64_t inspect_model_memory_size(const std::string & model_path)
  {
    std::string addr_map_path = model_path + "/addr_map.txt";
    std::ifstream addr_map_file(addr_map_path);

    if (!addr_map_file.is_open()) {
      logger_->warn("Could not open addr_map.txt file: {}", addr_map_path.c_str());
      uint64_t default_size = 0x2000000;
      logger_->warn("Using default memory size: 0x{:x}", default_size);
      return default_size;
    }

    std::string line;
    std::string last_line;

    // Read the entire file to get the last line
    while (std::getline(addr_map_file, line)) {
      if (!line.empty()) {
        last_line = line;
      }
    }

    // Parse the last line to get address and size
    std::istringstream iss(last_line);
    std::string section_name;
    uint64_t address = 0;
    uint64_t size = 0;

    iss >> section_name >> std::hex >> address >> size;

    logger_->debug(
      "Last section: {}, address: 0x{:x}, size: 0x{:x}", section_name.c_str(), address, size);

    // Calculate total memory size
    uint64_t total_size = address + size;

    // Align with 0x1000000 (16MB)
    const uint64_t alignment = 0x1000000;
    uint64_t aligned_size = ((total_size + alignment - 1) / alignment) * alignment;

    logger_->info("Model memory size: 0x{:x} (aligned: 0x{:x})", total_size, aligned_size);

    return aligned_size;
  }

  float convert_float16_to_float32(uint16_t a) { return fp16_utils::to_float(a); }

  void get_result()
  {
    std::tuple<InOutDataType, void *, int64_t> output;
    InOutDataType output_type;
    void * output_data;
    int64_t output_cnt;

    std::vector<cv::Mat> output_tensors;

    int32_t num_output = static_cast<int32_t>(output_order_.size());
    for (int32_t i = 0; i < num_output; i++) {
      output = drp_runtime_->GetOutput(output_order_[i]);
      output_type = std::get<0>(output);
      output_data = std::get<1>(output);
      output_cnt = std::get<2>(output);

      cv::Mat output_tensor;

      if (output_type == InOutDataType::FLOAT32) {
        output_tensor = cv::Mat(1, output_cnt, CV_32F, output_data).clone();
      } else if (output_type == InOutDataType::FLOAT16) {
        output_tensor = cv::Mat(1, output_cnt, CV_32F);
        float * out_ptr = output_tensor.ptr<float>();
        uint16_t * in_ptr = static_cast<uint16_t *>(output_data);
        for (int j = 0; j < output_cnt; j++) {
          out_ptr[j] = convert_float16_to_float32(in_ptr[j]);
        }
      } else {
        logger_->error("Unsupported output tensor data type");
        continue;
      }

      // Reshape the tensor if shape information is available
      if (
        i < static_cast<int32_t>(shape_info_.output_shapes.size()) &&
        !shape_info_.output_shapes[i].empty()) {
        std::vector<int> dims;
        for (auto dim : shape_info_.output_shapes[i]) {
          dims.push_back(static_cast<int>(dim));
        }
        // Reverse dimensions for OpenCV (which uses row-major order)
        // std::reverse(dims.begin(), dims.end());

        try {
          output_tensor = output_tensor.reshape(1, dims);
          logger_->debug(
            "Reshaped output tensor {} to dimensions: {}", i,
            [&dims]() {
              std::string shape = "";
              for (size_t i = 0; i < dims.size(); ++i) {
                shape += std::to_string(dims[i]);
                if (i < dims.size() - 1) shape += "x";
              }
              return shape;
            }()
              .c_str());
        } catch (const cv::Exception & e) {
          logger_->warn("Failed to reshape tensor: {}", e.what());
        }
      }

      output_tensors.push_back(output_tensor);
    }

    if (output_tensors.empty()) {
      logger_->warn("No output tensors produced");
      return;
    }

    output_tensors_ = output_tensors;
    logger_->debug("Generated {} output tensors", output_tensors_.size());
  }

  static std::string shape_to_string(const std::vector<int64_t> & shape)
  {
    std::string str;
    for (size_t i = 0; i < shape.size(); i++) {
      str += std::to_string(shape[i]);
      if (i + 1 < shape.size()) str += ",";
    }
    return str;
  }

  // Parse a data_in_list.txt / data_out_list.txt file of the DRP-AI Translator:
  //   Output_node_name: <name>
  //            Address: <hex>
  //            Channel: <C>
  //            Width  : <W>
  //            Height : <H>
  // Returns (name, [1, C, H, W]) for each node, in file order.
  std::vector<std::pair<std::string, std::vector<int64_t>>> parse_data_list(
    const std::string & path)
  {
    std::vector<std::pair<std::string, std::vector<int64_t>>> nodes;
    std::ifstream file(path);
    if (!file.is_open()) {
      return nodes;
    }
    static const std::regex name_re(R"re(^\s*(Input|Output)_node_name\s*:\s*(\S+))re");
    static const std::regex value_re(R"re(^\s*(Channel|Width|Height)\s*:\s*(\d+))re");
    std::string line;
    int64_t c = 0, w = 0, h = 0;
    std::string name;
    auto flush = [&]() {
      if (!name.empty()) {
        nodes.push_back({name, {1, c, h, w}});
      }
      name.clear();
      c = w = h = 0;
    };
    std::smatch m;
    while (std::getline(file, line)) {
      if (std::regex_search(line, m, name_re)) {
        flush();
        name = m[2];
      } else if (std::regex_search(line, m, value_re)) {
        int64_t value = std::stoll(m[2]);
        if (m[1] == "Channel") {
          c = value;
        } else if (m[1] == "Width") {
          w = value;
        } else {
          h = value;
        }
      }
    }
    flush();
    return nodes;
  }

  // Parse the output_from_post section of prepost_auto.yaml (ONNX output order, with the
  // "_post" names of the DRP-AI runtime and the shape without the batch dimension).
  std::vector<std::pair<std::string, std::vector<int64_t>>> parse_prepost_outputs(
    const std::string & path)
  {
    std::vector<std::pair<std::string, std::vector<int64_t>>> nodes;
    std::ifstream file(path);
    if (!file.is_open()) {
      return nodes;
    }
    static const std::regex section_re(R"re(^([A-Za-z_]+)\s*:)re");
    static const std::regex name_re(R"re(^\s*name\s*:\s*"([^"]+)")re");
    static const std::regex shape_re(R"re(^\s*shape\s*:\s*\[([^\]]*)\])re");
    bool in_section = false;
    std::string line;
    std::smatch m;
    while (std::getline(file, line)) {
      if (std::regex_search(line, m, section_re)) {
        in_section = (m[1] == "output_from_post");
        continue;
      }
      if (!in_section) {
        continue;
      }
      if (std::regex_search(line, m, name_re)) {
        nodes.push_back({m[1], {}});
      } else if (std::regex_search(line, m, shape_re) && !nodes.empty()) {
        std::vector<int64_t> shape = {1};
        std::stringstream ss(m[1]);
        std::string dim;
        while (std::getline(ss, dim, ',')) {
          shape.push_back(std::stoll(dim));
        }
        nodes.back().second = shape;
      }
    }
    return nodes;
  }

  bool inspect_model_shapes(const std::string & model_path)
  {
    shape_info_ = ModelShapeInfo();
    output_names_.clear();

    try {
      // Input: data_in_list.txt ([1, C, H, W])
      auto inputs = parse_data_list(model_path + "/data_in_list.txt");
      if (inputs.empty()) {
        logger_->warn("Could not read the model input from {}/data_in_list.txt", model_path);
      } else {
        shape_info_.input_shape = inputs[0].second;
        shape_info_.input_dtype = "float32";
        logger_->info("Model input shape: {}", shape_to_string(shape_info_.input_shape));
      }

      // Outputs: prepost_auto.yaml keeps the ONNX output order; data_out_list.txt lists the
      // outputs in the order of the DRP-AI runtime, which can differ.
      auto outputs = parse_prepost_outputs(model_path + "/prepost_auto.yaml");
      if (outputs.empty()) {
        logger_->warn(
          "Could not read the model outputs from {}/prepost_auto.yaml, using data_out_list.txt",
          model_path);
        outputs = parse_data_list(model_path + "/data_out_list.txt");
      }
      for (const auto & output : outputs) {
        output_names_.push_back(output.first);
        shape_info_.output_shapes.push_back(output.second);
        shape_info_.output_dtypes.push_back("float32");
        logger_->info(
          "Model output {} shape: {} ({})", shape_info_.output_shapes.size() - 1,
          shape_to_string(output.second), output.first);
      }

      return !shape_info_.input_shape.empty() && !shape_info_.output_shapes.empty();
    } catch (const std::exception & e) {
      logger_->error("Error parsing the model metadata: {}", e.what());
      return false;
    }
  }

  std::tuple<cv::Mat, float, cv::Rect, float, bool> adjust_roi(
    const cv::Mat & im, const cv::Rect & roi, float target_aspect_ratio, bool center_align = true)
  {
    // Check if input is valid
    if (im.empty() || roi.width <= 0 || roi.height <= 0 || target_aspect_ratio <= 0) {
      logger_->error("Invalid input parameters for ROI aspect ratio adjustment");
      return std::make_tuple(cv::Mat(), 1.0f, cv::Rect(0, 0, 0, 0), 1.0f, false);
    }

    cv::Mat working_image = im;
    float original_image_scale = 1.0f;

    // Step 1: If original image is larger than 1920x1920, resize it
    const int MAX_SIZE = 1920;
    cv::Rect scaled_roi = roi;

    if (im.cols > MAX_SIZE || im.rows > MAX_SIZE) {
      float resize_scale = std::min(
        static_cast<float>(MAX_SIZE) / static_cast<float>(im.cols),
        static_cast<float>(MAX_SIZE) / static_cast<float>(im.rows));

      int new_width = static_cast<int>(std::round(im.cols * resize_scale));
      int new_height = static_cast<int>(std::round(im.rows * resize_scale));

      cv::resize(im, working_image, cv::Size(new_width, new_height), 0, 0, cv::INTER_LINEAR);

      // Adjust ROI according to the scale
      scaled_roi.x = static_cast<int>(roi.x * resize_scale);
      scaled_roi.y = static_cast<int>(roi.y * resize_scale);
      scaled_roi.width = static_cast<int>(roi.width * resize_scale);
      scaled_roi.height = static_cast<int>(roi.height * resize_scale);

      original_image_scale = resize_scale;
      logger_->debug(
        "Resized original image from {}x{} to {}x{} with scale {:.3f}", im.cols, im.rows,
        working_image.cols, working_image.rows, original_image_scale);
    }

    // Step 2: Adjust ROI to maintain the target aspect ratio
    float current_aspect_ratio = static_cast<float>(scaled_roi.width) / scaled_roi.height;
    cv::Rect adjusted_roi = scaled_roi;
    if (std::abs(current_aspect_ratio - target_aspect_ratio) > 0.01f) {
      if (current_aspect_ratio > target_aspect_ratio) {
        // Current ROI is too wide, need to add height padding
        int new_height = static_cast<int>(std::round(scaled_roi.width / target_aspect_ratio));
        int height_diff = new_height - scaled_roi.height;
        adjusted_roi.y -= center_align ? height_diff / 2 : 0;
        adjusted_roi.height = new_height;
      } else {
        // Current ROI is too tall, need to add width padding
        int new_width = static_cast<int>(std::round(scaled_roi.height * target_aspect_ratio));
        int width_diff = new_width - scaled_roi.width;
        adjusted_roi.x -= center_align ? width_diff / 2 : 0;
        adjusted_roi.width = new_width;
      }

      logger_->debug(
        "Adjusted ROI from {}x{} (AR: {:.3f}) to {}x{} (AR: {:.3f})", scaled_roi.width,
        scaled_roi.height, current_aspect_ratio, adjusted_roi.width, adjusted_roi.height,
        static_cast<float>(adjusted_roi.width) / adjusted_roi.height);
      logger_->debug(
        "Adjusted ROI: x={}, y={}, width={}, height={}", adjusted_roi.x, adjusted_roi.y,
        adjusted_roi.width, adjusted_roi.height);
    }

    // Step 3: Check if adjusted_roi is fully inside the image bounds
    bool sw_crop = false;
    cv::Rect image_bounds(0, 0, working_image.cols, working_image.rows);
    if ((adjusted_roi & image_bounds) != adjusted_roi) {
      sw_crop = true;
      logger_->debug("Adjusted ROI is outside image bounds, S/W cropping needed");
    }

    // If the adjusted ROI is outside the image bounds, we need to s/w crop it
    // otherwise we can use the original image with further h/w crop
    cv::Mat result;
    if (sw_crop) {
      // Create a result image with the same size as adjusted_roi
      result =
        cv::Mat(adjusted_roi.height, adjusted_roi.width, working_image.type(), padding_color_);

      // Calculate the intersection between adjusted_roi and the image bounds
      cv::Rect intersection = adjusted_roi & image_bounds;

      if (intersection.area() > 0) {
        // Extract the overlapping part from the original image
        cv::Mat overlap_content = working_image(intersection).clone();

        // Calculate where to place the overlapped content in the result
        // This maintains the same relative position as in adjusted_roi
        int dest_x = intersection.x - adjusted_roi.x;
        int dest_y = intersection.y - adjusted_roi.y;

        // Copy the overlapped content to the corresponding position in result
        cv::Mat roi_in_result(
          result, cv::Rect(dest_x, dest_y, intersection.width, intersection.height));
        overlap_content.copyTo(roi_in_result);
      }
    } else {
      // No padding needed, use the working image
      result = working_image;
    }

    float roi_adjustment_scale = static_cast<float>(shape_info_.input_width()) / adjusted_roi.width;
    return std::make_tuple(
      result, original_image_scale, adjusted_roi, roi_adjustment_scale, sw_crop);
  }
};

BaseModel::BaseModel() : pimpl_(std::make_unique<Impl>()) {}

BaseModel::~BaseModel() = default;

bool BaseModel::load(const std::string & model_path)
{
  std::string path_to_use = model_path;
  if (path_to_use.empty()) {
    path_to_use = get_default_model_path();
    if (path_to_use.empty()) {
      MODEL_ERROR("No model path provided and no default path available");
      return false;
    }
  }

  auto drp_lock = DrpScheduler::get_instance().acquire_exclusive_access();
  bool load_success = pimpl_->load_model(path_to_use);
  drp_lock.unlock();

  if (load_success && !pimpl_->shape_info_.input_shape.empty()) {
    extract_model_specific_shapes(pimpl_->shape_info_);
  }

  return load_success;
}

bool BaseModel::is_loaded() const { return pimpl_->drpai_model_loaded_; }

const ModelShapeInfo & BaseModel::get_shape_info() const { return pimpl_->shape_info_; }

std::unique_ptr<ModelResult> BaseModel::predict(const ModelInput & input)
{
  if (!pimpl_->drpai_model_loaded_) {
    MODEL_ERROR("Model not loaded");
    return nullptr;
  }

  // Validate input
  if (input.original_image.empty()) {
    MODEL_ERROR("Empty input image");
    return nullptr;
  }

  // Validate ROI bounds
  cv::Rect safe_roi =
    input.roi & cv::Rect(0, 0, input.original_image.cols, input.original_image.rows);
  if (safe_roi.area() <= 0) {
    MODEL_ERROR(
      "Invalid ROI: [x={}, y={}, width={}, height={}]", input.roi.x, input.roi.y, input.roi.width,
      input.roi.height);
    return nullptr;
  }

  // Submit preprocess + inference to the DRP scheduler (serialized hardware access).
  // This blocks until the worker thread completes DRP work.
  auto drp_result = DrpScheduler::get_instance().submit_drp_work(this, input);

  float preprocess_time_ms = drp_result.preprocess_ms;
  float inference_time_ms = drp_result.inference_ms;

  if (!drp_result.success) {
    MODEL_ERROR("DRP preprocessing or inference failed");
    return nullptr;
  }

  // Output transformation parameters
  MODEL_DEBUG("-------- Transformation parameters --------");
  MODEL_DEBUG(
    "Original size: {}x{}", pimpl_->transform_params_.original_size.width,
    pimpl_->transform_params_.original_size.height);
  MODEL_DEBUG(
    "Original ROI: x={}, y={}, w={}, h={} ", pimpl_->transform_params_.original_roi.x,
    pimpl_->transform_params_.original_roi.y, pimpl_->transform_params_.original_roi.width,
    pimpl_->transform_params_.original_roi.height);
  MODEL_DEBUG("Original scale: {}", pimpl_->transform_params_.original_scale);
  MODEL_DEBUG(
    "Preprocessed ROI: x={}, y={}, w={}, h={} ", pimpl_->transform_params_.preprocessed_roi.x,
    pimpl_->transform_params_.preprocessed_roi.y, pimpl_->transform_params_.preprocessed_roi.width,
    pimpl_->transform_params_.preprocessed_roi.height);
  MODEL_DEBUG("Preprocessed ROI scale: {}", pimpl_->transform_params_.preprocessed_roi_scale);
  MODEL_DEBUG(
    "Preprocessed ROI padding: x={}, y={}, w={}, h={}",
    pimpl_->transform_params_.preprocessed_roi_padding.x,
    pimpl_->transform_params_.preprocessed_roi_padding.y,
    pimpl_->transform_params_.preprocessed_roi_padding.width,
    pimpl_->transform_params_.preprocessed_roi_padding.height);
  MODEL_DEBUG("Software crop: {}", pimpl_->transform_params_.sw_crop ? "true" : "false");
  MODEL_DEBUG(
    "Software preprocessing: {}", pimpl_->transform_params_.sw_preprocess ? "true" : "false");
  MODEL_DEBUG("------------------------------------------");

  auto & output_tensors = drp_result.output_tensors;

  // Output first 64 input tensor values
  MODEL_DEBUG("Input tensor values: {}", [&drp_result]() {
    std::string values = "";
    const int max_values = 64;
    const cv::Mat & processed = drp_result.preprocessed;
    const float * tensor_data = processed.ptr<float>();
    const size_t n = std::min(static_cast<size_t>(max_values), processed.total());
    for (size_t i = 0; i < n; i++) {
      values += std::to_string(tensor_data[i]);
      if (i + 1 < n) values += ", ";
    }
    return values;
  }());

  // Output first 64 output tensor values
  for (size_t i = 0; i < output_tensors.size(); i++) {
    MODEL_DEBUG("Output tensor {} values: {}", i, [&output_tensors, i]() {
      std::string values = "";
      const int max_values = 64;
      const float * tensor_data = output_tensors[i].ptr<float>();
      for (size_t j = 0; j < std::min(static_cast<size_t>(max_values), output_tensors[i].total());
           j++) {
        values += std::to_string(tensor_data[j]);
        if (j < std::min(static_cast<size_t>(max_values), output_tensors[i].total()) - 1)
          values += ", ";
      }
      return values;
    }());
  }

  // Postprocess runs on the caller's thread (CPU-only) — pipelined with next DRP job
  auto postprocess_start = std::chrono::high_resolution_clock::now();

  std::unique_ptr<ModelResult> output_result = this->postprocess(output_tensors);

  auto postprocess_end = std::chrono::high_resolution_clock::now();
  float postprocess_time_ms =
    std::chrono::duration<float, std::milli>(postprocess_end - postprocess_start).count();

  // Store timing information
  if (output_result) {
    output_result->preprocess_ms = preprocess_time_ms;
    output_result->inference_ms = inference_time_ms;
    output_result->postprocess_ms = postprocess_time_ms;
  }

  return output_result;
}

std::string BaseModel::get_default_model_path() const
{
  // Base implementation returns an empty string
  // Derived classes should override this to provide a default path
  return "";
}

void BaseModel::extract_model_specific_shapes(const ModelShapeInfo & /* shape_info */)
{
  // Empty implementation
  // Parameter is intentionally unused in the base class
  // Derived classes may override this method to use the shape information
}

void BaseModel::set_padding_color(const cv::Scalar & color)
{
  // Each model can have its own padding color when performing letterbox resizing
  // Derived classes can call this method as needed to customize padding color
  // Default padding color is black (0,0,0)
  BaseModel::pimpl_->padding_color_ = color;
}

void BaseModel::set_bgr_input(bool bgr) { BaseModel::pimpl_->bgr_input_ = bgr; }

bool BaseModel::get_bgr_input() const { return BaseModel::pimpl_->bgr_input_; }

cv::Mat BaseModel::preprocess(const ModelInput & input)
{
  cv::Mat preprocessed;

  if (pimpl_->drpai_preprocess_loaded_) {
    // Adjust the input image to match the expected dimensions
    auto [adjusted_img, original_img_scale, adjusted_roi, roi_scale, sw_crop] = pimpl_->adjust_roi(
      input.original_image, input.roi,
      static_cast<float>(pimpl_->shape_info_.input_width()) / pimpl_->shape_info_.input_height(),
      get_letterbox_center_align());
    preprocessed = adjusted_img;

    // Store the transformation parameters
    pimpl_->transform_params_ = Impl::TransformationParams();
    pimpl_->transform_params_.original_size =
      cv::Size(input.original_image.cols, input.original_image.rows);
    pimpl_->transform_params_.original_roi = input.roi;
    pimpl_->transform_params_.original_scale = original_img_scale;
    pimpl_->transform_params_.preprocessed_roi = adjusted_roi;
    pimpl_->transform_params_.preprocessed_roi_scale = roi_scale;
    pimpl_->transform_params_.sw_crop = sw_crop;
    pimpl_->transform_params_.processed = true;

    // Copy the input image for DRPAI preprocessing to DMA buffer
    auto & dma_buffer = pimpl_->drpai_buffer_;
    memcpy(dma_buffer->memory, preprocessed.ptr(), preprocessed.total() * preprocessed.elemSize());
    pimpl_->flush_dma_buffer(dma_buffer);

    // Update ROI parameters to DRPAI preprocess
    pimpl_->update_preprocess_drp_param();

    // Hardware-accelerated preprocessing using DRPAI
    void * output_data;
    uint32_t output_size;
    s_preproc_param_t in_param;
    in_param.pre_in_addr = dma_buffer->physical_address;
    in_param.input_copy_enabled = false;
    if (pimpl_->pre_runtime_->Pre(&in_param, &output_data, &output_size) > 0) {
      MODEL_WARN(
        "Hardware preprocessing failed, falling back to model-specific software preprocessing");
      preprocessed = fallback_preprocess(input);
      // transform_params_ is set by software_preprocess; only clear it if fallback left it unset
      if (!pimpl_->transform_params_.processed) {
        pimpl_->transform_params_ = Impl::TransformationParams();
      }
    } else {
      preprocessed = cv::Mat(1, output_size / sizeof(float), CV_32F, output_data);
    }
  } else {
    // Fallback to model-specific software preprocessing
    MODEL_DEBUG("No hardware preprocessing available, using software preprocessing");
    preprocessed = fallback_preprocess(input);
    // transform_params_ is set by software_preprocess; only clear it if fallback left it unset
    if (!pimpl_->transform_params_.processed) {
      pimpl_->transform_params_ = Impl::TransformationParams();
    }
  }

  return preprocessed;
}

cv::Mat BaseModel::fallback_preprocess(const ModelInput & input)
{
  return software_preprocess(input);
}

cv::Mat BaseModel::software_preprocess(
  const ModelInput & input, bool imagenet_preprocess, std::vector<float> mean,
  std::vector<float> std)
{
  cv::Size target_size(get_shape_info().input_width(), get_shape_info().input_height());

  // Adjust ROI for YUV422 format (x and width must be even)
  cv::Rect safe_roi = input.roi;
  if (input.original_image.type() == CV_8UC2) {
    // YUV422: 2 pixels share U,V, so x must be even
    if (safe_roi.x % 2 != 0) {
      safe_roi.x += 1;
      safe_roi.width -= 1;
    }
    // Width should also be even
    if (safe_roi.width % 2 != 0) {
      safe_roi.width -= 1;
    }
  }

  // Extract the ROI
  cv::Mat img = input.original_image(safe_roi).clone();

  // Convert to the channel order expected by the network
  // RGB by default, BGR when bgr_input_ is set via set_bgr_input()
  const bool want_bgr = pimpl_->bgr_input_;
  cv::Mat network_img;
  if (img.type() == CV_8UC2)  // YUV422 format has 2 channels
  {
    cv::cvtColor(img, network_img, want_bgr ? cv::COLOR_YUV2BGR_YUYV : cv::COLOR_YUV2RGB_YUYV);
  } else if (img.type() == CV_8UC3) {
    // Input is assumed to be BGR (OpenCV default). Pass through when the
    // network wants BGR, otherwise swap channels to RGB.
    if (want_bgr) {
      network_img = img;
    } else {
      cv::cvtColor(img, network_img, cv::COLOR_BGR2RGB);
    }
  } else {
    MODEL_ERROR("Unsupported image format: type={}", img.type());
    return cv::Mat();
  }

  // Resize and pad the image
  float ratio;
  cv::Rect padding;
  cv::Mat img_resized;
  std::tie(img_resized, ratio, padding) =
    letterbox(network_img, target_size, pimpl_->padding_color_, get_letterbox_center_align());

  // Save the transformation parameters for postprocessing
  pimpl_->transform_params_ = Impl::TransformationParams();
  pimpl_->transform_params_.original_size =
    cv::Size(input.original_image.cols, input.original_image.rows);
  pimpl_->transform_params_.original_roi = safe_roi;
  pimpl_->transform_params_.preprocessed_roi_scale = ratio;
  pimpl_->transform_params_.preprocessed_roi_padding = padding;
  pimpl_->transform_params_.processed = true;
  pimpl_->transform_params_.sw_preprocess = true;

  // Normalize image
  if (imagenet_preprocess) {
    img_resized.convertTo(img_resized, CV_32F, 1.0 / 255.0);
  } else {
    img_resized.convertTo(img_resized, CV_32F);
  }
  std::vector<cv::Mat> channels(3);
  cv::split(img_resized, channels);
  if (imagenet_preprocess) {
    channels[0] = (channels[0] - mean[0]) / std[0];  // R
    channels[1] = (channels[1] - mean[1]) / std[1];  // G
    channels[2] = (channels[2] - mean[2]) / std[2];  // B
  }

  // Create and fill output tensor (HWC to CHW format)
  cv::Mat preprocessed(1, 3 * target_size.height * target_size.width, CV_32F);
  float * preprocessed_ptr = preprocessed.ptr<float>();
  for (int c = 0; c < 3; c++) {
    memcpy(
      preprocessed_ptr + c * target_size.height * target_size.width, channels[c].data,
      target_size.height * target_size.width * sizeof(float));
  }

  return preprocessed;
}

std::vector<cv::Mat> BaseModel::inference(const cv::Mat & processed)
{
  pimpl_->set_input(processed);
  pimpl_->drp_runtime_->Run();

  pimpl_->get_result();

  return pimpl_->output_tensors_;
}

bool BaseModel::is_preprocess_loaded() const { return pimpl_->drpai_preprocess_loaded_; }

std::shared_ptr<spdlog::logger> & BaseModel::logger() const { return pimpl_->logger_; }

// Add the letterbox implementation here, outside of the Impl class
std::tuple<cv::Mat, float, cv::Rect> BaseModel::letterbox(
  const cv::Mat & im, const cv::Size & new_shape, const cv::Scalar & color, bool center_align,
  bool do_resize)
{
  // Current shape [height, width]
  cv::Size shape(im.cols, im.rows);

  // Calculate scale ratio (new / old)
  float r = std::min(
    static_cast<float>(new_shape.width) / static_cast<float>(shape.width),
    static_cast<float>(new_shape.height) / static_cast<float>(shape.height));

  // Calculate new size while preserving aspect ratio
  int new_unpad_width = static_cast<int>(std::round(shape.width * r));
  int new_unpad_height = static_cast<int>(std::round(shape.height * r));

  // Calculate padding
  int top, bottom, left, right;

  if (center_align) {
    // Center align - distribute padding equally on both sides
    float dw = static_cast<float>(new_shape.width - new_unpad_width) / 2.0f;
    float dh = static_cast<float>(new_shape.height - new_unpad_height) / 2.0f;

    // Compute precise padding values
    top = static_cast<int>(std::round(dh - 0.1f));
    bottom = static_cast<int>(std::round(dh + 0.1f));
    left = static_cast<int>(std::round(dw - 0.1f));
    right = static_cast<int>(std::round(dw + 0.1f));
  } else {
    // Top-left align - all padding goes to the bottom and right
    top = 0;
    left = 0;
    bottom = new_shape.height - new_unpad_height;
    right = new_shape.width - new_unpad_width;
  }

  cv::Mat resized;
  cv::Mat result;

  // Only perform resize and padding if do_resize is true
  if (do_resize) {
    bool is_yuv422 = (im.type() == CV_8UC2);  // YUV422 is 2 bytes per pixel

    if (is_yuv422) {
      // For YUV422, we need to ensure width is divisible by 2
      // since one YUV422 macropixel covers two RGB pixels horizontally
      if (new_unpad_width % 2 != 0) {
        new_unpad_width += 1;  // Make sure width is even
      }

      // Resize the YUV422 image directly
      // This works because OpenCV resize treats it as a 2-channel image
      if (shape.width != new_unpad_width || shape.height != new_unpad_height) {
        cv::resize(
          im, resized, cv::Size(new_unpad_width, new_unpad_height), 0, 0, cv::INTER_LINEAR);
      } else {
        resized = im;
      }

      // Special handling for padding in YUV422
      // Make sure padding dimensions are even for YUV422
      if (left % 2 != 0) left += 1;
      if (right % 2 != 0) right += 1;

      // Create an appropriately sized YUV422 result image with proper padding
      result = cv::Mat(new_shape.height, new_shape.width, CV_8UC2);

      // Fill the entire result with appropriate YUV422 padding color
      // For YUV422_YUY2 format: [Y0, U0, Y1, V0]
      cv::Vec2b yuv_color;

      // Convert RGB color to YUV (approximate)
      if (color[0] == color[1] && color[1] == color[2]) {
        // For grayscale colors (same R=G=B values), Y equals that value, U and V are 128
        yuv_color[0] = static_cast<uchar>(color[0]);  // Y component
        yuv_color[1] = 128;                           // U component (for grayscale)
      } else {
        // Rough approximation for color conversion - better than nothing
        // This is a simplified RGB to YUV conversion
        yuv_color[0] =
          static_cast<uchar>(0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]);  // Y
        yuv_color[1] = 128;  // U/V at middle value
      }

      result.setTo(yuv_color);

      // Copy the resized image into the correctly positioned region of the result
      cv::Mat roi(result, cv::Rect(left, top, resized.cols, resized.rows));
      resized.copyTo(roi);
    } else {
      // Normal processing for other formats
      // Resize only if necessary
      if (shape.width != new_unpad_width || shape.height != new_unpad_height) {
        cv::resize(
          im, resized, cv::Size(new_unpad_width, new_unpad_height), 0, 0, cv::INTER_LINEAR);
      } else {
        // Just use a reference to avoid copy
        resized = im;
      }

      // Add border padding
      cv::copyMakeBorder(resized, result, top, bottom, left, right, cv::BORDER_CONSTANT, color);
    }
  } else {
    // If we're not resizing, just return an empty matrix
    result = cv::Mat();
  }

  // Return padded image (or empty image if do_resize is false), scale ratio, and padding coordinates
  return std::make_tuple(result, r, cv::Rect(left, top, right, bottom));
}

cv::Point2f BaseModel::map_coordinates_to_original(const cv::Point2f & point)
{
  const auto & params = pimpl_->transform_params_;

  if (!params.processed) {
    MODEL_WARN("Transformation parameters not initialized, coordinates may be incorrect");
    return point;
  }

  cv::Point2f mapped_point = point;

  if (params.sw_preprocess) {
    // Step 1: Remove padding applied during inference
    mapped_point.x -= params.preprocessed_roi_padding.x;
    mapped_point.y -= params.preprocessed_roi_padding.y;

    // Step 2: Scale back to preprocessed ROI image coordinates
    mapped_point.x /= params.preprocessed_roi_scale;
    mapped_point.y /= params.preprocessed_roi_scale;

    // Step 3: Map back to original image coordinates considering ROI
    mapped_point.x += params.original_roi.x;
    mapped_point.y += params.original_roi.y;
  } else {
    // Step 1: Scale back to preprocessed ROI image coordinates
    mapped_point.x /= params.preprocessed_roi_scale;
    mapped_point.y /= params.preprocessed_roi_scale;

    // Step 2: Map back to preprocessed image coordinates considering ROI
    mapped_point.x += params.preprocessed_roi.x;
    mapped_point.y += params.preprocessed_roi.y;

    // Step 3: Scale back to original image coordinates
    mapped_point.x /= params.original_scale;
    mapped_point.y /= params.original_scale;
  }

  // Ensure the coordinates are within the original image bounds
  if (mapped_point.x < 0) {
    mapped_point.x = 0;
  }
  if (mapped_point.y < 0) {
    mapped_point.y = 0;
  }
  if (mapped_point.x >= params.original_size.width) {
    mapped_point.x = params.original_size.width - 1;
  }
  if (mapped_point.y >= params.original_size.height) {
    mapped_point.y = params.original_size.height - 1;
  }

  return mapped_point;
}

cv::Size2f BaseModel::map_size_to_original(const cv::Size2f & size)
{
  const auto & params = pimpl_->transform_params_;

  if (!params.processed) {
    MODEL_WARN("Transformation parameters not initialized, size may be incorrect");
    return size;
  }

  cv::Size2f mapped_size = size;

  if (params.sw_preprocess) {
    // Only need to remove resize scaling (padding does not affect size)
    mapped_size.width /= params.preprocessed_roi_scale;
    mapped_size.height /= params.preprocessed_roi_scale;
  } else {
    // Step 1: Undo resize after padding
    mapped_size.width /= params.preprocessed_roi_scale;
    mapped_size.height /= params.preprocessed_roi_scale;

    // Step 2: Undo resize from original image
    mapped_size.width /= params.original_scale;
    mapped_size.height /= params.original_scale;
  }

  return mapped_size;
}

}  // namespace rzv_model
