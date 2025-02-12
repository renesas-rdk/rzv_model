#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>
#include "rzv_model/rzv_model.hpp"

namespace rzv_model
{

template <typename ResultType>
std::vector<ResultType> Model<ResultType>::run(const cv::Mat& input_image)
{
  cv::Mat processed = this->preprocess(input_image);
  auto raw_output = this->inference(processed);
  return this->postprocess(raw_output);
}

}  // namespace rzv_model
