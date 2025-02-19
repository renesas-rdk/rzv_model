#include <opencv2/opencv.hpp>
#include <string>
#include <unistd.h>  // for open/close
#include <fcntl.h>   // for O_RDWR
#include "rzv_model/base_model.hpp"
#include <rcpputils/filesystem_helper.hpp>

#include <linux/drpai.h>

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

  rclcpp::Logger logger_;
  Drpai drpai_;
  cv::Mat output_tensors_;
  bool drpai_preprocess_loaded_ = false;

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

std::unique_ptr<ModelResult> BaseModel::run(const cv::Mat& input_image)
{
  cv::Mat processed = this->preprocess(input_image);
  auto raw_output = this->inference(processed);
  return this->postprocess(raw_output);
}

bool BaseModel::load(const std::string& model_path)
{
  return pimpl_->load_preprocess(model_path) && pimpl_->load_inference(model_path);
}

cv::Mat BaseModel::preprocess(const cv::Mat& input_image)
{
  cv::Mat preporcessed;

  if (pimpl_->drpai_preprocess_loaded_)
  {
    s_preproc_param_t in_param;
    void* out_data;
    uint32_t out_size;

    in_param.pre_in_shape_w = input_image.cols;
    in_param.pre_in_shape_h = input_image.rows;
    in_param.pre_in_addr = input_image.ptr<float>();

    if (g_pre_runtime->Pre(&in_param, &out_data, &out_size) > 0)
    {
      RCLCPP_ERROR(get_logger(), "Failed to do DRPAI preprocess");
      return preporcessed;
    }
    else
    {
      preporcessed = cv::Mat(1, out_size / sizeof(float), CV_32F, out_data);
    }
  }
  else
  {
    preporcessed = input_image;
  }

  return preporcessed;
}

cv::Mat BaseModel::inference(const cv::Mat& processed)
{
  g_drp_runtime->SetInput(0, processed.ptr<float>());
  g_drp_runtime->Run();

  pimpl_->get_result();

  return pimpl_->output_tensors_;
}

}  // namespace rzv_model
