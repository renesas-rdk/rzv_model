#include <opencv2/opencv.hpp>
#include <string>
#include <unistd.h>  // for open/close
#include <fcntl.h>   // for O_RDWR
#include "rzv_model/base_model.hpp"
#include <rcpputils/filesystem_helper.hpp>

// Renesas specific
#include <linux/drpai.h>
#ifdef __cplusplus
extern "C" {
#endif
#include <mmngr_user_public.h>
#include <mmngr_buf_user_public.h>
#ifdef __cplusplus
}
#endif

// Suppress warnings from DRPAI headers
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "platform/PreRuntime.h"
#include "platform/MeraDrpRuntimeWrapper.h"
#pragma GCC diagnostic pop

namespace rzv_model
{

namespace
{
static PreRuntime* g_pre_runtime = new PreRuntime();
static MeraDrpRuntimeWrapper* g_drp_runtime = new MeraDrpRuntimeWrapper();
}  // namespace

// define a DMA buffer type
struct DmaBuffer
{
  uint32_t index;
  uint32_t buffer_fd;
  uint32_t size;
  uint32_t physical_address;
  void* memory;
};

class BaseModel::Impl
{
public:
  Impl() : logger_(rclcpp::get_logger("Model"))
  {
    if (!drpai_.initialize())
    {
      RCLCPP_ERROR(logger_, "Failed to initialize DRPAI device");
    }
    else
    {
      RCLCPP_INFO(logger_, "DRPAI device initialized successfully");
    }

    if (drpai_buffer_ == nullptr)
    {
      RCLCPP_ERROR(logger_, "Failed to allocate DMA buffer");
    }
  }
  ~Impl()
  {
    free_dma_buffer(drpai_buffer_);
  }

  class Drpai
  {
  public:
    static constexpr uint32_t DRPAI_MAX_FREQ = 2;
    static constexpr const char* DRPAI_DEVICE = "/dev/drpai0";

    Drpai()
    {
      fd_ = -1;
    }

    ~Drpai()
    {
      close();
    }

    bool open(const std::string& device = DRPAI_DEVICE)
    {
      fd_ = ::open(device.c_str(), O_RDWR);
      if (fd_ < 0)
      {
        return false;
      }
      return true;
    }

    void close()
    {
      if (fd_ >= 0)
      {
        ::close(fd_);
        fd_ = -1;
      }
    }

    bool set_freq()
    {
      if (fd_ < 0)
      {
        return false;
      }

      uint32_t freq = DRPAI_MAX_FREQ;

      if (ioctl(fd_, DRPAI_SET_DRP_MAX_FREQ, &freq) == -1)
      {
        return false;
      }

      if (ioctl(fd_, DRPAI_SET_DRPAI_FREQ, &freq) == -1)
      {
        return false;
      }

      return true;
    }

    uint64_t get_start_addr()
    {
      if (fd_ < 0)
      {
        return 0;
      }

      drpai_data_t drpai_data;
      if (ioctl(fd_, DRPAI_GET_DRPAI_AREA, &drpai_data) == -1)
      {
        return 0;
      }

      return drpai_data.address;
    }

    bool initialize()
    {
      if (fd_ >= 0)
      {
        return true;  // Already initialized
      }

      if (!open())
      {
        return false;
      }

      if (!set_freq())
      {
        close();
        return false;
      }

      return true;
    }

  private:
    int fd_;
  };

  static constexpr uint32_t DRPAI_BUFFER_SIZE = 1920 * 1920 * 4;

  rclcpp::Logger logger_;
  Drpai drpai_;
  std::unique_ptr<DmaBuffer> drpai_buffer_ = allocate_dma_buffer(DRPAI_BUFFER_SIZE);
  cv::Mat output_tensors_;
  bool drpai_preprocess_loaded_ = false;
  bool drpai_model_loaded_ = false;

  std::unique_ptr<DmaBuffer> allocate_dma_buffer(const uint32_t size)
  {
    auto dma_buffer = std::make_unique<DmaBuffer>();
    if (!dma_buffer)
    {
      RCLCPP_ERROR(logger_, "Failed to allocate DMA buffer");
      return nullptr;
    }

    MMNGR_ID memory_id;
    uint32_t physical_addr;
    void* virtual_addr;
    int dma_fd;

    dma_buffer->size = size;
    mmngr_alloc_in_user_ext(&memory_id, dma_buffer->size, &physical_addr, &virtual_addr, MMNGR_VA_SUPPORT_CACHED, NULL);
    if (!virtual_addr)
    {
      RCLCPP_ERROR(logger_, "Failed to map virtual memory");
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

  void free_dma_buffer(std::unique_ptr<DmaBuffer>& dma_buffer)
  {
    if (!dma_buffer)
    {
      RCLCPP_DEBUG(logger_, "Attempted to free null DMA buffer");
      return;
    }
    mmngr_free_in_user_ext(dma_buffer->index);
    dma_buffer.reset();
  }

  void flush_dma_buffer(std::unique_ptr<DmaBuffer>& dma_buffer)
  {
    if (!dma_buffer)
    {
      RCLCPP_DEBUG(logger_, "Attempted to flush null DMA buffer");
      return;
    }
    mmngr_flush(dma_buffer->index, 0, dma_buffer->size);
  }

  bool load_preprocess(const std::string& model_path)
  {
    drpai_preprocess_loaded_ = false;

    rcpputils::fs::path preprocess_path = rcpputils::fs::path(model_path) / "preprocess";
    if (!rcpputils::fs::is_directory(preprocess_path))
    {
      RCLCPP_INFO(logger_, "No preprocess found in %s", model_path.c_str());
      return true;
    }

    if (g_pre_runtime->Load(preprocess_path.string()) != 0)
    {
      RCLCPP_ERROR(logger_, "Failed to load preprocess");
      return false;
    }

    drpai_preprocess_loaded_ = true;
    RCLCPP_INFO(logger_, "Preprocess loaded: %s", model_path.c_str());
    return true;
  }

  bool load_inference(const std::string& model_path)
  {
    drpai_model_loaded_ = false;

    rcpputils::fs::path deploy_path = rcpputils::fs::path(model_path) / "deploy.so";
    if (!rcpputils::fs::exists(deploy_path))
    {
      RCLCPP_ERROR(logger_, "No model files (deploy.so, etc) found in %s", model_path.c_str());
      return false;
    }

    uint64_t start_addr = drpai_.get_start_addr();
    if (start_addr == 0)
    {
      RCLCPP_ERROR(logger_, "Failed to get DRPAI start address");
      return false;
    }

    if (!g_drp_runtime->LoadModel(model_path, start_addr))
    {
      RCLCPP_ERROR(logger_, "Failed to load model");
      return false;
    }

    drpai_model_loaded_ = true;
    RCLCPP_INFO(logger_, "Model loaded: %s", model_path.c_str());
    return true;
  }

  float convert_float16_to_float32(uint16_t a)
  {
    return __extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>(a);
  }

  void get_result()
  {
    std::tuple<InOutDataType, void*, int64_t> output;
    InOutDataType output_type;
    void* output_data;
    int64_t output_cnt;

    std::vector<cv::Mat> output_tensors;

    int32_t num_output = g_drp_runtime->GetNumOutput();
    for (int32_t i = 0; i < num_output; i++)
    {
      output = g_drp_runtime->GetOutput(i);
      output_type = std::get<0>(output);
      output_data = std::get<1>(output);
      output_cnt = std::get<2>(output);

      if (output_type == InOutDataType::FLOAT32)
      {
        cv::Mat output_tensor(1, output_cnt, CV_32F, output_data);
        output_tensors.push_back(output_tensor);
      }
      else if (output_type == InOutDataType::FLOAT16)
      {
        cv::Mat output_tensor(1, output_cnt, CV_32F);
        float* out_ptr = output_tensor.ptr<float>();
        uint16_t* in_ptr = static_cast<uint16_t*>(output_data);
        for (int i = 0; i < output_cnt; i++)
        {
          out_ptr[i] = convert_float16_to_float32(in_ptr[i]);
        }
        output_tensors.push_back(output_tensor);
      }
      else
      {
        RCLCPP_ERROR(logger_, "Unsupported output tensor data type");
      }
    }

    if (output_tensors.empty())
    {
      RCLCPP_WARN(logger_, "No output tensors to concatenate");
      return;
    }

    cv::hconcat(output_tensors, output_tensors_);
    RCLCPP_DEBUG(logger_, "Output tensor size: %dx%d", output_tensors_.rows, output_tensors_.cols);
  }
};

BaseModel::BaseModel() : pimpl_(std::make_unique<Impl>())
{
  RCLCPP_INFO(pimpl_->logger_, "BaseModel initialized");
}

BaseModel::~BaseModel() = default;

rclcpp::Logger& BaseModel::get_logger()
{
  return pimpl_->logger_;
}

std::unique_ptr<ModelResult> BaseModel::run(const ModelInput& input)
{
  if (!pimpl_->drpai_model_loaded_)
  {
    RCLCPP_ERROR(get_logger(), "Model not loaded");
    return nullptr;
  }
  cv::Mat processed = this->preprocess(input);
  auto raw_output = this->inference(processed);
  return this->postprocess(raw_output);
}

bool BaseModel::load(const std::string& model_path)
{
  return pimpl_->load_preprocess(model_path) && pimpl_->load_inference(model_path);
}

cv::Mat BaseModel::preprocess(const ModelInput& input)
{
  cv::Mat preprocessed;

  if (pimpl_->drpai_preprocess_loaded_)
  {
    // Copy the original image to DMA buffer and drpai will do the ROI cropping
    auto& dma_buffer = pimpl_->drpai_buffer_;
    memcpy(dma_buffer->memory, input.original_image.ptr(),
           input.original_image.total() * input.original_image.elemSize());
    pimpl_->flush_dma_buffer(dma_buffer);

    // TODO: Update ROI parameters to DRPAI preprocess

    void* output_data;
    uint32_t output_size;
    s_preproc_param_t in_param;
    in_param.pre_in_addr = dma_buffer->physical_address;
    if (g_pre_runtime->Pre(&in_param, &output_data, &output_size) > 0)
    {
      RCLCPP_ERROR(get_logger(), "Failed to do DRPAI preprocess");
    }
    else
    {
      preprocessed = cv::Mat(1, output_size / sizeof(float), CV_32F, output_data);
    }
  }
  else
  {
    preprocessed = input.original_image(input.roi);
  }

  return preprocessed;
}

cv::Mat BaseModel::inference(const cv::Mat& processed)
{
  g_drp_runtime->SetInput(0, processed.ptr<float>());
  g_drp_runtime->Run();

  pimpl_->get_result();

  return pimpl_->output_tensors_;
}

bool BaseModel::is_preprocess_loaded() const
{
  return pimpl_->drpai_preprocess_loaded_;
}

}  // namespace rzv_model
