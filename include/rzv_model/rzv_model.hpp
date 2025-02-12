#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>

namespace rzv_model
{

template <typename ResultType>
class Model
{
public:
  std::vector<ResultType> run(const cv::Mat& input_image);

protected:
  virtual cv::Mat preprocess(const cv::Mat& input_image) = 0;
  virtual cv::Mat inference(const cv::Mat& processed) = 0;
  virtual std::vector<ResultType> postprocess(const cv::Mat& raw_output) = 0;
};

}  // namespace rzv_model