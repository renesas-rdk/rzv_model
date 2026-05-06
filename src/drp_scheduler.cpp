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
#include "rzv_model/drp_scheduler.hpp"

#include <chrono>

#include "rzv_model/base_model.hpp"
#include "spdlog/spdlog.h"

namespace rzv_model
{

DrpScheduler & DrpScheduler::get_instance()
{
  static DrpScheduler instance;
  return instance;
}

DrpScheduler::DrpScheduler() { worker_thread_ = std::thread(&DrpScheduler::worker_loop, this); }

DrpScheduler::~DrpScheduler()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    shutdown_ = true;
  }
  queue_cv_.notify_all();
  if (worker_thread_.joinable()) {
    worker_thread_.join();
  }
}

DrpScheduler::DrpResult DrpScheduler::submit_drp_work(BaseModel * model, const ModelInput & input)
{
  DrpResult result;
  bool done = false;
  std::condition_variable done_cv;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push(WorkItem{model, &input, &result, &done_cv, &done});
  }
  queue_cv_.notify_one();

  // Block until the worker thread completes our preprocess + inference
  {
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv.wait(lock, [&done] { return done; });
  }

  return result;
}

std::unique_lock<std::mutex> DrpScheduler::acquire_exclusive_access()
{
  return std::unique_lock<std::mutex>(drp_mutex_);
}

void DrpScheduler::worker_loop()
{
  while (true) {
    WorkItem item;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      queue_cv_.wait(lock, [this] { return shutdown_ || !queue_.empty(); });

      if (shutdown_ && queue_.empty()) {
        return;
      }

      item = queue_.front();
      queue_.pop();
    }

    {
      // Execute preprocess + inference on this dedicated worker thread. The
      // same DRP-AI gate is also used by model loading, so address conversion
      // cannot race with an active preprocess/inference operation.
      auto drp_lock = acquire_exclusive_access();

      auto preprocess_start = std::chrono::high_resolution_clock::now();
      item.result->preprocessed = item.model->preprocess(*item.input);
      auto preprocess_end = std::chrono::high_resolution_clock::now();
      item.result->preprocess_ms =
        std::chrono::duration<float, std::milli>(preprocess_end - preprocess_start).count();

      if (item.result->preprocessed.empty()) {
        item.result->success = false;
      } else {
        auto inference_start = std::chrono::high_resolution_clock::now();
        item.result->output_tensors = item.model->inference(item.result->preprocessed);
        auto inference_end = std::chrono::high_resolution_clock::now();
        item.result->inference_ms =
          std::chrono::duration<float, std::milli>(inference_end - inference_start).count();
        item.result->success = true;
      }
    }

    // Signal the caller that DRP work is done — caller can now run postprocess
    // on its own thread while we pick up the next DRP job
    {
      std::lock_guard<std::mutex> lock(mutex_);
      *item.done_flag = true;
      item.done_cv->notify_one();
    }
  }
}

}  // namespace rzv_model
