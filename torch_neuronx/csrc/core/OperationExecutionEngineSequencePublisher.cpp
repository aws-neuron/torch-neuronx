#include <fcntl.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <utility>

#include "OperationExecutionEngine.h"
#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/streams/StreamImpl.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"
#include "torch_neuronx/csrc/core/utils/NeuronExceptions.h"

namespace at::neuron {

namespace {

// Wake the runtime worker, then close the duplicated eventfd. The publish
// thread can outlive the engine, so this must not throw or use engine members.
void NotifyAndClose(int fd) noexcept {
  if (fd < 0) {
    return;
  }
  uint64_t value = 1;
  while (::write(fd, &value, sizeof(value)) == -1 && errno == EINTR) {
  }
  ::close(fd);
}

}  // namespace

void OperationExecutionEngine::PublishSequence(const std::shared_ptr<SequencePublishTask>& task) {
  try {
    // Schedule on the execution stream queue. A flattened collective keeps
    // its caller stream id in stream_id, but runs on the default stream.
    task->scheduled = task->operation->kernel_execution->ScheduleLoadedModel(
        task->model, &task->operation->nrt_status_, &task->sequence_id,
        task->operation->stream->stream_id);
    if (!task->scheduled) {
      task->error = std::make_exception_ptr(torch_neuronx::ExecutionRuntimeException(
          "The collective call did not publish a sequence."));
    }
  } catch (...) {
    task->error = std::current_exception();
  }
  task->worker_done.store(true, std::memory_order_release);
}

bool OperationExecutionEngine::PublishInlineSequence() {
  auto task = std::move(inline_publish_task_);
  auto state = runtime_worker_state_;
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    state->publish_started = std::chrono::steady_clock::now();
    state->active_publish = task;
  }
  PublishSequence(task);

  // A replacement can own or destroy the engine while this call is blocked.
  {
    std::lock_guard<std::mutex> lock(state->mutex);
    if (task->worker_retired) {
      NotifyAndClose(task->completion_fd);
      return false;
    }
    state->active_publish.reset();
  }
  try {
    DrainSequencePublishTasks();
  } catch (const std::exception& error) {
    TORCH_NEURONX_ERROR("The sequence publish drain failed.", "error=", error.what());
  }
  return true;
}

void OperationExecutionEngine::StartSequencePublishTask(OperationContext* operation,
                                                        StreamImpl* stream,
                                                        std::shared_ptr<nrt::ModelHandle> model) {
  EXECUTION_RUNTIME_CHECK(operation != nullptr, "The sequence publish operation is null.");
  EXECUTION_RUNTIME_CHECK(stream != nullptr, "The sequence publish stream is null.");
  EXECUTION_RUNTIME_CHECK(model != nullptr, "The sequence publish model is null.");

  // The task holds its own shared_ptr to the operation, so the detached
  // thread stays safe even if the stream retires the queue.
  std::shared_ptr<OperationContext> operation_owner;
  {
    std::lock_guard<std::mutex> lock(stream->runtime_queue_mutex_);
    auto owner =
        std::find_if(stream->runtime_queue_.begin(), stream->runtime_queue_.end(),
                     [operation](const auto& candidate) { return candidate.get() == operation; });
    EXECUTION_RUNTIME_CHECK(owner != stream->runtime_queue_.end(),
                            "The sequence publish operation is not in the stream queue.");
    operation_owner = *owner;
  }

  const bool inline_path = current_runtime_worker_ == this && !inline_publish_task_;
  int completion_fd = -1;
  if (!inline_path) {
    // The detached publisher can outlive the engine.
    completion_fd = ::fcntl(completion_efd_, F_DUPFD_CLOEXEC, 0);
    EXECUTION_RUNTIME_CHECK(completion_fd >= 0, "The sequence publish event duplicate failed.");
  }

  static std::atomic<uint64_t> next_task_id{1};
  auto task = std::make_shared<SequencePublishTask>();
  task->operation = std::move(operation_owner);
  task->model = std::move(model);
  task->id = next_task_id.fetch_add(1, std::memory_order_relaxed);
  task->completion_fd = completion_fd;
  operation->sequence_publish_pending_.store(true, std::memory_order_release);

  {
    std::lock_guard<std::mutex> lock(sequence_publish_mutex_);
    sequence_publish_tasks_.push_back(task);
  }

  operation->StartExecution();

  if (inline_path) {
    inline_publish_task_ = std::move(task);
    return;
  }

  try {
    std::thread([task]() {
      utils::MarkEnvironmentWorkerThread();
      PublishSequence(task);
      NotifyAndClose(task->completion_fd);
    }).detach();
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(sequence_publish_mutex_);
      sequence_publish_tasks_.remove(task);
    }
    operation->sequence_publish_pending_.store(false, std::memory_order_release);
    ::close(completion_fd);
    throw;
  }
}

bool OperationExecutionEngine::DrainSequencePublishTasks() {
  std::vector<std::shared_ptr<SequencePublishTask>> completed;
  {
    std::lock_guard<std::mutex> lock(sequence_publish_mutex_);
    for (auto it = sequence_publish_tasks_.begin(); it != sequence_publish_tasks_.end();) {
      if (!(*it)->worker_done.load(std::memory_order_acquire)) {
        ++it;
        continue;
      }
      completed.push_back(*it);
      it = sequence_publish_tasks_.erase(it);
    }
  }

  for (const auto& task : completed) {
    auto* operation = task->operation.get();
    auto* stream = operation->stream;
    operation->sequence_publish_pending_.store(false, std::memory_order_release);

    if (task->scheduled) {
      operation->MarkScheduled(task->sequence_id);
      if (!stream->IsFailed()) {
        stream->last_scheduled_info_.kind = LastKind::kDeviceXU;
        stream->last_scheduled_info_.xu =
            static_cast<nrta_xu_t>(GetXUIndex(operation->GetKernelType()));
        stream->last_scheduled_info_.sequence_id = task->sequence_id;
        stream->last_scheduled_info_.host_completion_seq = 0;
        stream->last_scheduled_info_.valid = true;
        stream->AdvanceToNextOperation(operation);
      }
      continue;
    }

    const auto xu_idx = static_cast<size_t>(operation->xu_type);
    EXECUTION_RUNTIME_CHECK(xu_idx < NRTA_XU_TYPE_NUM, "The operation XU type is invalid.");
    EXECUTION_RUNTIME_CHECK(xu_inflight_counts_[stream->device_index][xu_idx] > 0,
                            "The operation XU count is already zero.");
    xu_inflight_counts_[stream->device_index][xu_idx]--;
    if (operation->dispatch_slot >= 0) {
      xu_slot_bitmask_[stream->device_index][xu_idx] &= ~(1u << operation->dispatch_slot);
    }
    pending_async_ops_count_.fetch_sub(1);

    // The failed stream retained this operation while the call was pending.
    if (auto failure = stream->GetFailure()) {
      CompleteRejectedOperation(operation, failure);
      DecrementExecutionQueueDepth(operation);
      stream->RemoveActiveOperation(operation);
      continue;
    }

    // Handle the call error as the dispatch path does.
    EXECUTION_RUNTIME_CHECK(task->error != nullptr, "The failed collective call has no error.");
    try {
      std::rethrow_exception(task->error);
    } catch (const torch_neuronx::ExecutionRuntimeException& e) {
      stream->HandleErrorWithCleanup(operation, e);
    } catch (...) {
      stream->HandleErrorWithExceptionPtr(operation, std::current_exception());
    }
  }
  return !completed.empty();
}

}  // namespace at::neuron
