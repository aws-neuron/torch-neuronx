/* Copyright Amazon Web Services and its Affiliates. All Rights Reserved.
==============================================================================*/
#pragma once

#include <ATen/core/Tensor.h>
#include <rdma/fabric.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace neuron {

// Minimal status type for RDMA operations
struct RdmaStatus {
  std::string error;
  bool ok() const { return error.empty(); }
  static RdmaStatus Ok() { return {}; }
  static RdmaStatus Error(std::string msg) { return {std::move(msg)}; }
};

// RAII wrapper for libfabric fid objects
struct FidDeleter {
  template <typename T>
  void operator()(T* ptr) const {
    if (ptr) fi_close(&ptr->fid);
  }
};
template <typename T>
using FidPtr = std::unique_ptr<T, FidDeleter>;

// Per-send completion context. Hands itself to libfabric via fi_writedata's
// op_context argument; the CQ event returns the same pointer when the write
// completes. Lifetime is owned by RdmaManager::send_contexts_ and persists
// until BatchPending observes ctx->complete and erases the entry.
struct SendContext : fi_context2 {
  void* addr{nullptr};
  bool complete{false};
  bool error{false};
  bool is_mailbox{false};
};

// One entry of a P2P batch. storage_va is resolved to nrt_va inside AdmitBatch
// using NeuronCachingAllocator::findTensor + nrt_tensor_get_va — required
// under lazy allocation, where data_ptr() is an mmap placeholder until the
// kAlloc op binds the slice.
struct P2PEntry {
  enum class Kind { kSend, kRecv };
  Kind kind;
  // Base VA of the tensor's storage
  void* storage_va;
  size_t size;
  int peer;
  int tag;
  // Byte offset of the tensor in that storage: storage_offset * element_size
  size_t offset_bytes = 0;

  // Filled by AdmitBatch / the progress passes:
  void* nrt_va = nullptr;    // resolved VA: storage HBM VA + offset_bytes
  uint32_t transfer_id = 0;  // recv only — matches FI_REMOTE_CQ_DATA imm
  uint32_t recv_seq = 0;     // recv only — channel seq, removed from the window on arrival
  // Set true by BatchPending the first time a recv's transfer_id is found
  // (and consumed) in completed_recv_ids_. Subsequent drain calls skip it.
  // Without this, the engine would re-check an already-consumed recv against
  // the now-empty completed set and report pending=true forever.
  // Asymmetric with send completion (which is ctx-identified) because
  // FI_REMOTE_CQ_DATA carries no per-recv ctx.
  bool recv_consumed = false;
  // Per-send completion context. Set when fi_writedata is posted; consulted by
  // BatchPending to test completion. Multiple
  // in-flight sends may share the same nrt_va (looped/interleaved
  // schedules), so completion is keyed by this pointer rather than by
  // nrt_va. The pointer is owned (via unique_ptr) by RdmaManager's
  // send_contexts_ pool.
  SendContext* send_ctx = nullptr;
};

// Singleton managing RDMA over EFA for P2P send/recv.
// Owns all libfabric state (fabric, domain, endpoint, CQ, AV, MR).
//
// Threading (single-owner-thread invariant — load-bearing):
//   - SetRank / SetStore run once on the main thread during the first
//     dist.send/recv (under NeuronBackend::p2p_mutex_), published via the rank_
//     atomic + setup_mutex_/initialized_ fence.
//   - SubmitBatch and ProgressIdle both run on the one HostWorkerPool worker (the
//     P2P kHost ops' RunHost bodies; see NeuronBackend.cpp). With
//     kHostWorkerThreads == 1 (static_assert'd there), every mutable member below
//     is touched by a single thread and needs no lock.
//   - findTensor (in AdmitBatch) is safe off the engine: the tensor's AllocBind
//     is ordered before this op's enqueue and Submit→WorkerLoop is a
//     release/acquire edge, so the bind happens-before the read; the completion
//     hook keeps the tensor alive until the op retires.
//   - libfabric calls are FI_THREAD_SAFE regardless.
class RdmaManager {
  friend class RdmaManagerTest;

 public:
  static RdmaManager& Instance();

  // NextSeq packs (src, dst, tag) into fields within this bound. A larger value aliases the
  // seq counter of another tuple.
  static constexpr int kMaxSeqField = 1 << 20;

  // --- Main thread: one-time setup ---
  void SetRank(int rank);
  void SetStore(c10::intrusive_ptr<c10d::Store> store);

  // Completion published to the submitter's c10d::Work. Written once by the host
  // worker (error first, then a release store to done); read by any thread that
  // polls the Work. c10d requires isCompleted() to become true without anyone
  // calling wait(), so the Work cannot reach into RdmaManager's unlocked state,
  // it observes this instead.
  struct BatchStatus {
    std::atomic<bool> done{false};
    std::string error;  // meaningful once done; empty on success
  };

  // Batch completion callback. Invoked once, on the host worker, when a batch is finalized,
  // and before BatchStatus is marked as done. Empty string argument means success.
  //
  // Exists so the submitter can do work that must land at a deterministic point in
  // the stream (recording the c10d::Work's completion event) rather than from
  // whichever thread happens to poll first.
  //
  // `tensors` are the batch tensors from SubmitBatch. The callback selects the thread that
  // releases them: a release can take the GIL, so it must not stay on the host worker.
  using CompletionCallback =
      std::function<void(const std::string& error, std::vector<at::Tensor> tensors)>;

  // --- Host worker: per-batch ---
  // Admit a batch, make one progress pass, and return its id. The first call per
  // process also runs libfabric init from the first entry's HBM VA, publishes our
  // endpoint, and AV-inserts peers.
  //
  // Returns immediately: a send whose descriptor has not arrived yet stays
  // registered rather than holding the host worker, and a later ProgressAll (from
  // the host worker's progress pass) finishes posting it. That is what lets two batches
  // whose counterparts are ordered oppositely on the peer both complete.
  //
  // The batch takes ownership of `entries` and `tensors`. The caller's Work cannot be relied
  // on to hold the tensors: nothing forces a caller to hold them, and an RDMA write is still
  // reading or writing that memory until the batch finalizes. At finalize, the batch moves
  // the tensors to on_complete. Without on_complete, the host worker releases them.
  //
  // Never throws. An admission failure is published through `status` and
  // `on_complete` and returns 0, so the submitter's Work always completes: throwing
  // would leave `done` unset and block wait() until the watchdog fired.
  uint64_t SubmitBatch(std::vector<P2PEntry> entries, std::vector<at::Tensor> tensors,
                       std::shared_ptr<BatchStatus> status, CompletionCallback on_complete = {},
                       int64_t timeout_ms = 0);

  // One progress pass over every outstanding batch, finalizing those that
  // completed or failed. Returns true while batches remain, which is what keeps
  // the host worker polling. Never throws: a batch's failure goes into its
  // BatchStatus. Registered as the HostWorkerPool progress callback, so
  // completion happens without a wait() call, as c10d requires.
  bool ProgressIdle();

 private:
  RdmaManager() = default;
  ~RdmaManager();
  RdmaManager(const RdmaManager&) = delete;
  RdmaManager& operator=(const RdmaManager&) = delete;

  // --- Init helpers ---
  struct HBMInfo {
    void* base;
    size_t size;
    int device_id;
    std::string efa_bdf;
  };
  // Engine-thread one-time fabric init. nrt_va must be a real HBM VA (resolved
  // via findTensor + nrt_tensor_get_va by the caller); nrt_get_attached_efa_bdf
  // is what turns it into the EFA NIC selection.
  void EnsureInitialized(void* nrt_va);

  void DiscoverHBMRegions();
  RdmaStatus DiscoverEFAInfo();
  RdmaStatus InitFabric();
  RdmaStatus CreateEndpoint();
  RdmaStatus EnsureRegistered(const HBMInfo& info);
  RdmaStatus EnsureBufferRegistered(void* addr, size_t size, int device_id = 0);
  fid_mr* FindMR(void* addr, size_t size);
  // Fill nrt_va for every entry of a batch: resolve the storage base, then add the
  // view offset. Returns the HBM base VA of the first entry that moves bytes or
  // nullptr for an all-zero-size batch.
  static void* ResolveEntryVAs(std::vector<P2PEntry>& entries, void* (*resolve)(void*));
  // Non-blocking AV insert: returns false (defer) if the peer hasn't published its
  // endpoint yet. On success caches + returns the fi_addr via *out. Uses store
  // check() (never blocks) before the one-time get()/fi_av_insert.
  bool TryGetOrInsertPeer(int peer, fi_addr_t* out);

  // --- State ---
  // initialized_ is engine-thread-only after the move to lazy init; atomic
  // is harmless overkill kept for tear-down readers.
  std::atomic<bool> initialized_{false};
  // Sticky fatal-CQ flag. Set when fi_cq_read returns an error that cannot be
  // attributed to a specific SendContext (no per-op error entry). Once set it
  // is never cleared — every subsequent batch fails rather
  // than busy-loop forever on recvs whose completions can no longer arrive (a
  // fabric-level CQ error is unrecoverable for the process). Touched only on the
  // single host worker thread (see the single-owner-thread invariant above).
  bool cq_fatal_{false};
  // rank_ is written by SetRank (user thread) and read by EnsureInitialized
  // (engine thread). atomic + seq_cst provides the missing happens-before edge
  // (SubmitOperationContext between SetRank and engine wake-up is incidental
  // ordering, not guaranteed).
  std::atomic<int> rank_{-1};
  std::string efa_bdf_;
  std::string efa_interface_;
  std::string local_endpoint_addr_;

  // Libfabric handles
  FidPtr<fid_fabric> fabric_;
  FidPtr<fid_domain> domain_;
  FidPtr<fid_ep> endpoint_;
  FidPtr<fid_cq> cq_;
  FidPtr<fid_av> av_;
  fi_info* hints_{nullptr};
  fi_info* info_{nullptr};

  // Memory registrations
  struct RegisteredMemory {
    int device_id;
    void* base_address;
    size_t size;
    FidPtr<fid_mr> mr;
  };
  std::vector<RegisteredMemory> registered_memory_;

  // AV cache: peer global rank -> resolved fi_addr_t.
  std::unordered_map<int, fi_addr_t> av_cache_;

  // A mailbox slot is a small fixed frame RMA-written from one rank's outbox into
  // another rank's inbox: a raw {seq, payload_len} header followed by a serialized
  // neuron::rdma::TransferDescriptor. Each (peer, tag) channel owns a ring of
  // kRingDepth such slots, indexed by seq % kRingDepth.
  //
  // The depth is fixed, so both ranks map every seq to the same slot with no
  // negotiation, even while batches overlap. Batches with more transfers on one channel
  // than kRingDepth go through the ring in windows (see RecvSlotFree).
  static constexpr uint32_t kRingDepth = 64;
  static constexpr uint32_t kMailboxImmFlag = 0x80000000u;  // imm bit: descriptor write
  static constexpr uint32_t kMailboxPayloadBytes = 128;     // max serialized descriptor
  struct MailboxSlot {
    uint32_t seq;                           // gen stamp; sender accepts when == expected
    uint32_t payload_len;                   // valid bytes in payload
    uint8_t payload[kMailboxPayloadBytes];  // serialized neuron::rdma::TransferDescriptor
  };
  static_assert(sizeof(MailboxSlot) == 8 + kMailboxPayloadBytes, "MailboxSlot frame changed");
  static_assert(std::is_trivially_copyable<MailboxSlot>::value,
                "MailboxSlot must be trivially copyable (it is RMA-written raw)");
  static constexpr size_t kMailboxSlotBytes = sizeof(MailboxSlot);

  // A (peer, tag) descriptor channel, created lazily on first use so tags are
  // unbounded.
  // Layout of buf: [ INBOX (peer writes our recv-descriptors here) | OUTBOX (we
  // stage our recv-descriptors before RMA-writing them to the peer) ], each half
  // kRingDepth slots. One MR over the whole buffer.
  struct TagChannel {
    std::vector<uint8_t> buf;  // [inbox | outbox]; each half = kRingDepth * kMailboxSlotBytes
    FidPtr<fid_mr> mr;
    uint64_t inbox_rkey = 0;         // rkey of our inbox half (published to the peer)
    uint32_t inbox_base_token = 0;   // imm token WE assign; ring r arrival carries base+r
    bool remote_ready = false;       // peer inbox coords fetched?
    uint64_t remote_inbox_addr = 0;  // peer's inbox half base (we write here)
    uint64_t remote_rkey = 0;        // rkey for the peer's inbox
    uint32_t remote_base_token = 0;  // imm token the peer assigned; we stamp base+r
  };
  std::unordered_map<uint64_t, TagChannel> tag_channels_;  // key = TagChannelKey(peer, tag)

  // Recv seqs per channel that are admitted and whose data has not arrived. Includes
  // recvs that are not posted yet, so a later batch cannot take an earlier recv's slot.
  // Keyed by TagChannelKey; independent of the channel, which needs the peer's endpoint.
  std::unordered_map<uint64_t, std::set<uint32_t>> open_recv_seqs_;

  // A recv can write the descriptor for seq only when every recv with a seq at least
  // kRingDepth lower has its data. Then the sender has read the old descriptor in that
  // slot. Arrival order is free: the endpoint requests no FI_ORDER_*, and SRD does
  // not keep order.
  static bool RecvSlotFree(const std::set<uint32_t>& open_seqs, uint32_t seq);

  // Dense imm-token allocator. Each channel's inbox reserves kRingDepth tokens (one
  // per ring slot); the token uniquely identifies a physical inbox slot so the
  // sender can match a CQ arrival to the exact pending send.
  // Must stay below kMailboxImmFlag so it never collides with the flag bit.
  std::atomic<uint32_t> next_imm_token_{1};
  static uint64_t TagChannelKey(int peer, int tag) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(peer)) << 32) | static_cast<uint32_t>(tag);
  }

  // Non-blocking: lazily create the (peer, tag) channel and PUBLISH our inbox
  // coordinates (addr + rkey + imm token + depth). Returns nullptr if the peer's
  // endpoint isn't published yet (bilateral AV: we must fi_av_insert the peer before
  // writing), so the caller defers this op instead of blocking the whole batch.
  TagChannel* TryEnsureLocalChannel(int peer, int tag);

  // Non-blocking one-time fetch of the peer's inbox coordinates, used only by the
  // recv side (which writes into the peer's inbox). Returns false (defer) if the peer
  // hasn't published its channel yet — check() never blocks server-side, so a
  // not-yet-ready peer just re-checks next iteration.
  bool TryResolveRemoteChannel(TagChannel& ch, int peer, int tag);

  // Per-entry progress state for one batch. The ring slot is seq % kRingDepth.
  struct RecvWork {
    size_t idx = 0;
    uint32_t seq = 0;
    bool posted = false;
  };
  struct SendWork {
    size_t idx = 0;
    uint32_t seq = 0;
    bool have_desc = false;
    bool posted = false;
    uint32_t transfer_id = 0;
    uint64_t remote_addr = 0;
    uint64_t rkey = 0;
    int32_t peer_rank = 0;
  };

  // One admitted batch. Any host op can advance any batch.
  struct BatchState {
    // Owns entries: the batch outlives the host op that submitted it.
    std::vector<P2PEntry> entries;
    // Tensor refs that must outlive the transfer.
    std::vector<at::Tensor> tensors;
    std::shared_ptr<BatchStatus> status;
    CompletionCallback on_complete;
    std::vector<RecvWork> recvs;
    std::vector<SendWork> sends;
    size_t posted_recvs = 0;
    size_t posted_sends = 0;
    std::exception_ptr error;
    int64_t timeout_ms = 0;
    std::optional<std::chrono::steady_clock::time_point> deadline;
    // Stall reporting. A batch that never advances is otherwise silent: with the
    // default timeout of 0 it waits forever with nothing in the log.
    std::chrono::steady_clock::time_point last_progress{};
    std::chrono::steady_clock::time_point last_report{};
    bool FullyPosted() const {
      return posted_recvs == recvs.size() && posted_sends == sends.size();
    }
  };

  // Assigns seqs, opens the recv windows, resolves VAs, and registers the batch. Runs once
  // per batch; returns its id in batches_.
  uint64_t AdmitBatch(std::vector<P2PEntry> entries);
  // One progress pass over every registered batch. True if anything advanced.
  bool ProgressAll();
  bool ProgressBatch(BatchState& b);
  bool TryPostRecvDescriptor(BatchState& b, RecvWork& rw);
  bool TryProgressSend(BatchState& b, SendWork& sw);
  // Publish `error` (empty = success) to the batch's BatchStatus, then retire it.
  void FinalizeBatch(uint64_t id, const std::string& error);

  // Names every unposted entry and what it is waiting on.
  std::string DescribeUnfinished(const BatchState& b) const;

  void PollCq();
  bool BatchPending(BatchState& b);

  // Keyed by submission order. A pass then checks the lower seq of two sends that
  // wait on one inbox slot first.
  std::map<uint64_t, BatchState> batches_;
  uint64_t next_batch_id_ = 1;

  // In-flight send tracking. ctx pointers are stable for the lifetime of the
  // send (until BatchPending consumes the completion); we hold ownership
  // here and stash a raw pointer in P2PEntry::send_ctx. Looped/interleaved
  // schedules can have multiple in-flight sends sharing the same nrt_va,
  // which is why we cannot key by nrt_va. Single-host-worker-owned (see above).
  std::unordered_set<std::unique_ptr<SendContext>> send_contexts_;

  // Recv completions: transfer_ids that arrived via CQ. Single-host-worker-owned.
  std::unordered_set<uint32_t> completed_recv_ids_;

  // Descriptor-mailbox arrivals confirmed on the CQ, keyed by imm (the per-slot
  // token, flag bit set). Consuming the remote-write completion that records an
  // entry here is the delivery barrier for that slot's payload; TryProgressSend
  // phase 2 waits on the matching imm before reading the slot, then erases it.
  // Single-host-worker-owned.
  std::unordered_set<uint32_t> mailbox_arrived_;

  // Transfer ID counter
  std::atomic<uint32_t> next_transfer_id_{1};

  // HBM discovery
  std::vector<HBMInfo> hbm_infos_;

  // --- Store-based control plane state ---
  // store_ is set by SetStore (user thread), read by EnsureInitialized /
  // AdmitBatch / TryGetOrInsertPeer (engine thread). One-time-write protection
  // via setup_mutex_; reads after EnsureInitialized are race-free because
  // initialized_ acts as the publication fence.
  c10::intrusive_ptr<c10d::Store> store_;
  mutable std::mutex setup_mutex_;
  std::unordered_map<uint64_t, uint32_t> seq_counters_;  // (src,dst,tag) -> next seq
  uint32_t NextSeq(int src, int dst, int tag);
};

}  // namespace neuron
