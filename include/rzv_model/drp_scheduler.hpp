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
#pragma once

#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <queue>
#include <thread>
#include <vector>

namespace rzv_model
{

struct ModelInput;
struct ModelResult;
class BaseModel;

class DrpScheduler
{
public:
  static DrpScheduler & get_instance();

  DrpScheduler(const DrpScheduler &) = delete;
  DrpScheduler & operator=(const DrpScheduler &) = delete;
  DrpScheduler(DrpScheduler &&) = delete;
  DrpScheduler & operator=(DrpScheduler &&) = delete;

  ~DrpScheduler();

  // Submit a predict job. Blocks until preprocess + inference complete on the worker thread.
  // Returns output tensors; caller runs postprocess on its own thread (pipelining).
  struct DrpResult
  {
    std::vector<cv::Mat> output_tensors;
    cv::Mat preprocessed;
    float preprocess_ms = 0.0f;
    float inference_ms = 0.0f;
    bool success = false;
  };

  // Submit preprocess + inference to the DRP worker thread, block caller until done.
  // The caller can then run postprocess() on its own CPU thread concurrently with the
  // next DRP job.
  DrpResult submit_drp_work(BaseModel * model, const ModelInput & input);

  // Acquire exclusive access to DRP-AI runtime operations. Model loading and
  // scheduler-driven preprocess/inference must share this gate because the
  // vendor runtime address-conversion calls are not safe while another DRP-AI
  // operation is active.
  std::unique_lock<std::mutex> acquire_exclusive_access();

private:
  DrpScheduler();

  struct WorkItem
  {
    BaseModel * model;
    const ModelInput * input;
    DrpResult * result;
    std::condition_variable * done_cv;
    bool * done_flag;
  };

  void worker_loop();

  std::queue<WorkItem> queue_;
  std::mutex mutex_;
  std::mutex drp_mutex_;
  std::condition_variable queue_cv_;
  std::thread worker_thread_;
  bool shutdown_ = false;
};

}  // namespace rzv_model
