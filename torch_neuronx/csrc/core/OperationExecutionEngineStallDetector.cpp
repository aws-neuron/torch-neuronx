#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "OperationExecutionEngine.h"
#include "torch_neuronx/csrc/c10/neuron/NeuronStream.h"
#include "torch_neuronx/csrc/core/NeuronDevice.h"
#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/streams/StreamImpl.h"
#include "torch_neuronx/csrc/core/utils/NeuronExceptions.h"

namespace at::neuron {

namespace {

// Upper limit of the stall poll interval, so that a long timeout is still
// checked often.
constexpr std::chrono::minutes kMaxStallPollInterval{2};

bool SameStallOwner(const StallOwner& left, const StallOwner& right) {
  return left.operation == right.operation && left.stream == right.stream &&
         left.phase == right.phase && left.xu == right.xu && left.queue == right.queue &&
         left.sequence_id == right.sequence_id && left.token == right.token;
}

// Integration tests match these exact strings.
const char* StallPhaseName(StallPhase phase) {
  switch (phase) {
    case StallPhase::kPreSequence:
      return "pre_sequence";
    case StallPhase::kDeviceIncomplete:
      return "device_incomplete";
    case StallPhase::kHostRunning:
      return "host_running";
  }
  return "unknown";
}

// Callers wait on each part of a merged operation.
void CompleteBlockedOperation(OperationContext* operation, const std::exception_ptr& failure) {
  CompleteRejectedOperation(operation, failure);
  if (operation->IsConcatenatedOperation()) {
    for (auto* cascading : operation->GetConcatenationState()->GetCascadingOperations()) {
      CompleteRejectedOperation(cascading, failure);
    }
  }
}

}  // namespace

std::chrono::milliseconds OperationExecutionEngine::ReadStallTimeoutFromEnv() {
  const auto default_timeout =
      std::chrono::duration_cast<std::chrono::milliseconds>(kDefaultStallTimeout);
  const char* value = std::getenv("TORCH_NEURONX_STALL_TIMEOUT");
  if (value == nullptr) {
    return default_timeout;
  }

  try {
    size_t parsed = 0;
    const int64_t seconds = std::stoll(value, &parsed);
    const int64_t max_seconds = std::chrono::milliseconds::max().count() / 1000;
    if (parsed != std::strlen(value) || seconds < 0 || seconds > max_seconds) {
      throw std::out_of_range("stall timeout");
    }
    return std::chrono::milliseconds(seconds * 1000);
  } catch (const std::exception&) {
    TORCH_NEURONX_WARN(
        "TORCH_NEURONX_STALL_TIMEOUT is invalid. Use a nonnegative number of seconds.",
        "value=", value);
    return default_timeout;
  }
}

std::chrono::milliseconds OperationExecutionEngine::GetStallPollInterval(
    std::chrono::milliseconds timeout) {
  if (timeout <= std::chrono::milliseconds::zero()) {
    return std::chrono::milliseconds::zero();
  }
  const auto limit = std::chrono::duration_cast<std::chrono::milliseconds>(kMaxStallPollInterval);
  return std::min(timeout / 5, limit);
}

// Read the last completed sequence of each hardware queue. The NRT read takes no
// lock, so a stalled operation cannot block it. A queue that fails to read keeps
// sequence 0, so only its sequence 1 can be the owner. An owner with a later
// sequence is not found until a read succeeds, and its clock starts again then.
// Return false only if no queue was read.
bool OperationExecutionEngine::ReadCompletionState(c10::DeviceIndex device_index,
                                                   XUCompletionState* completed_seqs) const {
  EXECUTION_RUNTIME_CHECK(completed_seqs != nullptr, "The completion state is null.");
  const int vnc_id = c10_neuron::get_vnc_id(device_index);
  bool any_queue_read = false;
  for (size_t xu = 0; xu < NRTA_XU_TYPE_NUM; ++xu) {
    const auto xu_type = static_cast<nrta_xu_t>(xu);
    for (int queue = 0; queue < nrt::GetNumQueuesForXU(xu_type); ++queue) {
      nrt::SequenceId sequence_id = 0;
      if (nrt::GetLastCompletedRequest(vnc_id, xu_type, queue, &sequence_id) != NRT_SUCCESS) {
        TORCH_NEURONX_WARN("Failed to read the completion state for one hardware queue.",
                           "device=", static_cast<int>(device_index), "xu=", xu, "queue=", queue);
        continue;
      }
      completed_seqs->Set(xu_type, queue, sequence_id);
      any_queue_read = true;
    }
  }
  return any_queue_read;
}

// Pick one owner per hardware queue. The owner must have the sequence directly
// after the completion watermark. A sequence gap belongs to a runtime request.
std::vector<StallOwner> OperationExecutionEngine::SelectDeviceOwners(
    c10::DeviceIndex device_index, const std::vector<StreamImpl*>& streams,
    const XUCompletionState& completed_seqs) const {
  std::vector<StallOwner> owners;
  for (auto* stream : streams) {
    if (stream == nullptr || stream->device_index != device_index) {
      continue;
    }

    std::lock_guard<std::mutex> lock(stream->runtime_queue_mutex_);
    auto select = [&](const auto& operations) {
      for (const auto& context : operations) {
        OperationContext* operation = context.get();
        if (operation->HasConcatenatedOperation() && !operation->IsConcatenatedOperation()) {
          operation = operation->GetConcatenatedOperation();
        }
        if (!operation->nrt_async_state_.is_scheduled ||
            !IsDeviceKernelType(operation->GetKernelType())) {
          continue;
        }

        const auto xu = static_cast<nrta_xu_t>(GetXUIndex(operation->GetKernelType()));
        const int queue = nrt::GetHardwareQueue(xu, stream->stream_id);
        const auto sequence_id = operation->nrt_async_state_.sequence_id;
        const auto completed_sequence = NRTA_SEQ_GET_SEQ_NUM(completed_seqs.Get(xu, queue));
        if (NRTA_SEQ_GET_SEQ_NUM(sequence_id) != completed_sequence + 1) {
          continue;
        }

        auto current = std::find_if(owners.begin(), owners.end(), [xu, queue](const auto& owner) {
          return owner.xu == xu && owner.queue == queue;
        });
        StallOwner candidate{operation,   stream, StallPhase::kDeviceIncomplete, xu, queue,
                             sequence_id, 0};
        if (current == owners.end()) {
          owners.push_back(candidate);
        } else if (NRTA_SEQ_GET_SEQ_NUM(sequence_id) < NRTA_SEQ_GET_SEQ_NUM(current->sequence_id)) {
          *current = candidate;
        }
      }
    };
    select(stream->runtime_queue_);
  }
  return owners;
}

std::vector<StallOwner> OperationExecutionEngine::CollectStallOwners(
    const std::vector<c10::DeviceIndex>& devices) const {
  // Build one owner for each watched resource:
  //   1. kDeviceIncomplete: the oldest incomplete sequence per hardware queue.
  //   2. kHostRunning: each closure that runs on the host worker pool.
  //   3. kPreSequence: each pending collective schedule call.
  std::vector<StallOwner> owners;
  for (auto device : devices) {
    std::vector<StreamImpl*> streams;
    bool has_scheduled_device_operation = false;
    ForEachStreamImpl(device, [&streams, &has_scheduled_device_operation](StreamImpl* stream) {
      if (stream == nullptr || stream->IsFailed()) {
        return false;
      }
      streams.push_back(stream);
      std::lock_guard<std::mutex> lock(stream->runtime_queue_mutex_);
      auto has_scheduled = [](const auto& operations) {
        return std::any_of(operations.begin(), operations.end(), [](const auto& context) {
          OperationContext* operation = context.get();
          if (operation->HasConcatenatedOperation() && !operation->IsConcatenatedOperation()) {
            operation = operation->GetConcatenatedOperation();
          }
          return operation->nrt_async_state_.is_scheduled &&
                 IsDeviceKernelType(operation->GetKernelType());
        });
      };
      has_scheduled_device_operation =
          has_scheduled_device_operation || has_scheduled(stream->runtime_queue_);
      return false;
    });
    // Avoid an NRT query when the device has no scheduled operation.
    if (!has_scheduled_device_operation) {
      continue;
    }
    XUCompletionState completed_seqs;
    if (ReadCompletionState(device, &completed_seqs)) {
      auto device_owners = SelectDeviceOwners(device, streams, completed_seqs);
      owners.insert(owners.end(), device_owners.begin(), device_owners.end());
    }
  }

  if (host_worker_pool_) {
    for (auto* operation : host_worker_pool_->GetActiveOperations()) {
      if (operation == nullptr || operation->stream == nullptr || operation->stream->IsFailed()) {
        continue;
      }
      owners.push_back({operation, operation->stream, StallPhase::kHostRunning, NRTA_XU_TYPE_NUM,
                        -1, 0, operation->host_completion_seq_});
    }
  }

  {
    std::lock_guard<std::mutex> lock(sequence_publish_mutex_);
    for (const auto& task : sequence_publish_tasks_) {
      // A failed stream can still hold the shared compute submission lock.
      if (task->worker_done.load(std::memory_order_acquire) || task->stall_failure ||
          task->operation == nullptr || task->operation->stream == nullptr) {
        continue;
      }
      owners.push_back({task->operation.get(), task->operation->stream, StallPhase::kPreSequence,
                        NRTA_XU_TYPE_NUM, -1, 0, task->id});
    }
  }
  return owners;
}

// Read the live state of one expired owner again. Return the owner only if
// it still holds the same resource.
std::optional<StallOwner> OperationExecutionEngine::RecheckStallOwner(
    const StallOwner& owner) const {
  if (owner.stream == nullptr ||
      (owner.phase != StallPhase::kPreSequence && owner.stream->IsFailed())) {
    return std::nullopt;
  }

  if (owner.phase == StallPhase::kDeviceIncomplete) {
    std::vector<StreamImpl*> streams;
    ForEachStreamImpl(owner.stream->device_index, [&streams](StreamImpl* stream) {
      streams.push_back(stream);
      return false;
    });
    XUCompletionState completed_seqs;
    nrt::SequenceId sequence_id = 0;
    const int vnc_id = c10_neuron::get_vnc_id(owner.stream->device_index);
    if (nrt::GetLastCompletedRequest(vnc_id, owner.xu, owner.queue, &sequence_id) != NRT_SUCCESS) {
      TORCH_NEURONX_WARN("Failed to read the completion state for one hardware queue.",
                         "device=", static_cast<int>(owner.stream->device_index),
                         "xu=", static_cast<int>(owner.xu), "queue=", owner.queue);
      return std::nullopt;
    }
    completed_seqs.Set(owner.xu, owner.queue, sequence_id);
    auto owners = SelectDeviceOwners(owner.stream->device_index, streams, completed_seqs);
    auto current = std::find_if(owners.begin(), owners.end(), [&owner](const auto& candidate) {
      return candidate.xu == owner.xu && candidate.queue == owner.queue;
    });
    return current == owners.end() ? std::nullopt : std::optional<StallOwner>(*current);
  }

  if (owner.phase == StallPhase::kHostRunning) {
    if (!host_worker_pool_) {
      return std::nullopt;
    }
    for (auto* operation : host_worker_pool_->GetActiveOperations()) {
      if (operation == owner.operation && operation != nullptr && operation->stream != nullptr &&
          operation->host_completion_seq_ == owner.token) {
        return StallOwner{
            operation, operation->stream, StallPhase::kHostRunning, NRTA_XU_TYPE_NUM, -1,
            0,         owner.token};
      }
    }
    return std::nullopt;
  }

  std::lock_guard<std::mutex> lock(sequence_publish_mutex_);
  for (const auto& task : sequence_publish_tasks_) {
    if (task->id == owner.token && !task->stall_failure &&
        !task->worker_done.load(std::memory_order_acquire)) {
      return StallOwner{task->operation.get(),
                        task->operation->stream,
                        StallPhase::kPreSequence,
                        NRTA_XU_TYPE_NUM,
                        -1,
                        0,
                        task->id};
    }
  }
  return std::nullopt;
}

// Confirm a timeout only if a fresh read identifies the same resource owner.
std::vector<StallOwner> OperationExecutionEngine::ObserveStallOwners(
    const std::vector<StallOwner>& owners, std::chrono::steady_clock::time_point now,
    std::chrono::milliseconds timeout,
    const std::function<std::optional<StallOwner>(const StallOwner&)>& recheck) {
  if (timeout <= std::chrono::milliseconds::zero()) {
    stall_observations_.clear();
    return {};
  }

  std::vector<StallObservation> next;
  std::vector<StallOwner> confirmed;
  next.reserve(owners.size());
  for (const auto& owner : owners) {
    auto old = std::find_if(
        stall_observations_.begin(), stall_observations_.end(),
        [&owner](const auto& observation) { return SameStallOwner(owner, observation.owner); });
    if (old == stall_observations_.end()) {
      next.push_back({owner, now});
      continue;
    }

    if (now - old->first_seen < timeout) {
      next.push_back({owner, old->first_seen});
      continue;
    }

    auto live = recheck(owner);
    if (live && SameStallOwner(owner, *live)) {
      confirmed.push_back(*live);
    }
  }
  stall_observations_ = std::move(next);
  return confirmed;
}

std::vector<StallOwner> OperationExecutionEngine::DetectStalledOwners(
    const std::vector<c10::DeviceIndex>& devices, std::chrono::steady_clock::time_point now) {
  return ObserveStallOwners(CollectStallOwners(devices), now, stall_timeout_,
                            [this](const auto& owner) { return RecheckStallOwner(owner); });
}

// Fail the owner stream before an outer process timeout hides the root error.
void OperationExecutionEngine::HandleConfirmedStall(const StallOwner& owner) {
  if (owner.operation == nullptr || owner.stream == nullptr) {
    return;
  }

  const bool has_peer_dependency =
      owner.operation->GetKernelType() == KernelTypeEnum::kCollective ||
      (owner.operation->RequiresCompilation() &&
       owner.operation->GetCompilableKernel().HasCollectives());
  std::ostringstream error;
  error << "Neuron operation timed out after " << stall_timeout_.count() / 1000
        << "s: op=" << owner.operation->GetOpName() << ", stream=" << owner.stream->stream_id
        << ", phase=" << StallPhaseName(owner.phase) << ", sequence=";
  if (owner.phase == StallPhase::kDeviceIncomplete) {
    error << NRTA_SEQ_GET_SEQ_NUM(owner.sequence_id);
  } else {
    error << "none";
  }
  error << ". ";
  if (has_peer_dependency) {
    error << "A peer mismatch or peer exit can cause this stall.";
  } else {
    error << "No peer dependency is known for this operation.";
  }

  auto failure = std::make_exception_ptr(std::runtime_error(error.str()));
  {
    std::lock_guard<std::mutex> lock(sequence_publish_mutex_);
    for (const auto& task : sequence_publish_tasks_) {
      if (task->operation.get() == owner.operation) {
        task->stall_failure = failure;
      }
    }
  }
  TORCH_NEURONX_ERROR(error.str());
  torch_neuronx::mark_teardown_unsafe();
  owner.stream->Fail(failure);
  FailStreamsBehindOwner(owner, failure);

  // No completion reaches the stalled owner. Complete its result here, because
  // NEURON_LAUNCH_BLOCKING=1 waits on it. The first stream error wins.
  CompleteBlockedOperation(owner.operation, owner.stream->GetFailure());
}

// Fail each stream whose work waits behind the stalled owner on the same resource.
// That work cannot start, so it never becomes an owner with its own stall clock.
// No completion reaches the blocked work, so complete its result here.
void OperationExecutionEngine::FailStreamsBehindOwner(const StallOwner& owner,
                                                      const std::exception_ptr& failure) {
  if (owner.phase == StallPhase::kHostRunning && host_worker_pool_) {
    // A queued job can still start while one worker runs the work of a healthy stream.
    const auto active = host_worker_pool_->GetActiveOperations();
    const bool all_workers_held =
        !active.empty() && std::all_of(active.begin(), active.end(), [](auto* operation) {
          return operation != nullptr && operation->stream != nullptr &&
                 operation->stream->IsFailed();
        });
    if (!all_workers_held) {
      return;
    }
    host_stall_failure_ = failure;
    for (auto* operation : host_worker_pool_->GetQueuedOperations()) {
      if (operation != nullptr && operation->stream != nullptr) {
        operation->stream->Fail(failure);
        CompleteRejectedOperation(operation, operation->stream->GetFailure());
      }
    }
    return;
  }

  if (owner.phase != StallPhase::kDeviceIncomplete) {
    return;
  }
  // The hardware queue runs in sequence order. A later sequence on the same queue
  // cannot complete before the stalled sequence.
  const auto owner_sequence = NRTA_SEQ_GET_SEQ_NUM(owner.sequence_id);
  stalled_queues_.push_back(
      {owner.stream->device_index, static_cast<size_t>(owner.xu), owner.queue, failure});
  // The owner stream is included, because its later work on the queue is also blocked.
  ForEachStreamImpl(owner.stream->device_index, [&](StreamImpl* stream) {
    if (stream == nullptr || nrt::GetHardwareQueue(owner.xu, stream->stream_id) != owner.queue) {
      return false;
    }
    std::vector<OperationContext*> blocked;
    {
      std::lock_guard<std::mutex> lock(stream->runtime_queue_mutex_);
      for (const auto& context : stream->runtime_queue_) {
        OperationContext* operation = context.get();
        if (operation->HasConcatenatedOperation() && !operation->IsConcatenatedOperation()) {
          operation = operation->GetConcatenatedOperation();
        }
        if (operation->nrt_async_state_.is_scheduled &&
            IsDeviceKernelType(operation->GetKernelType()) &&
            GetXUIndex(operation->GetKernelType()) == static_cast<size_t>(owner.xu) &&
            NRTA_SEQ_GET_SEQ_NUM(operation->nrt_async_state_.sequence_id) > owner_sequence &&
            std::find(blocked.begin(), blocked.end(), operation) == blocked.end()) {
          blocked.push_back(operation);
        }
      }
    }
    if (!blocked.empty()) {
      stream->Fail(failure);
    }
    // Complete outside the queue lock. Only this worker removes these operations.
    for (auto* operation : blocked) {
      CompleteBlockedOperation(operation, stream->GetFailure());
    }
    return false;
  });
}

}  // namespace at::neuron
