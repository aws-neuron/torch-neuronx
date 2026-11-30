// RdmaManager unit tests: descriptor wire format, the pure seq/channel-key
// logic, and the local (fabric-free) zero-size P2P path.
//
// Testable without Neuron hardware or a peer process:
//   1. the TransferDescriptor protobuf wire format (pure serialization);
//   2. NextSeq (per-(src,dst,tag) seq lockstep) and TagChannelKey (the channel-map
//      key), reached via a friend seam; and
//   3. the zero-size (empty-tensor) send/recv path, which by design touches
//      neither the store nor the fabric — it only advances the per-(src,dst,tag)
//      NextSeq counter to stay in lockstep with the peer.
// The per-(peer,tag) channel setup + RMA round-trip — MR registration, the
// store coordinate/imm-token exchange, fi_writedata, CQ completion and error
// attribution — needs hardware and a peer, and belongs in the multi-rank Python
// P2P tests.

#include <gtest/gtest.h>

#include <chrono>
#include <map>
#include <set>
#include <string>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <vector>

#include "torch_neuronx/csrc/core/rdma/RdmaManager.h"
#include "torch_neuronx/csrc/core/rdma/TransferDescriptor.pb.h"

namespace neuron {
namespace {

constexpr int kSelfRank = 3;
constexpr int kPeerRank = 1;

// In-memory Store standing in for the TCPStore. The zero-size path must NOT touch
// it (only the one-time endpoint/mailbox bootstrap does, and that needs hardware),
// so the tests assert these recording vectors stay empty. multiGet does not block
// on a missing key — a test that reached a blocking multiGet has already failed,
// and returning empty keeps the suite from hanging.
class FakeStore : public c10d::Store {
 public:
  void set(const std::string& key, const std::vector<uint8_t>& value) override {
    set_keys_.push_back(key);
    data_[key] = value;
  }

  std::vector<uint8_t> get(const std::string& key) override {
    requested_keys_.push_back(key);
    auto it = data_.find(key);
    return it == data_.end() ? std::vector<uint8_t>{} : it->second;
  }

  void multiSet(const std::vector<std::string>& keys,
                const std::vector<std::vector<uint8_t>>& values) override {
    for (size_t i = 0; i < keys.size(); ++i) {
      set_keys_.push_back(keys[i]);
      data_[keys[i]] = values[i];
    }
  }

  std::vector<std::vector<uint8_t>> multiGet(const std::vector<std::string>& keys) override {
    std::vector<std::vector<uint8_t>> out;
    out.reserve(keys.size());
    for (const auto& k : keys) {
      requested_keys_.push_back(k);
      auto it = data_.find(k);
      out.push_back(it == data_.end() ? std::vector<uint8_t>{} : it->second);
    }
    return out;
  }

  bool hasExtendedApi() const override { return true; }

  // Pure virtual on c10d::Store; RdmaManager never calls it. Returns a second
  // handle to this same object (refcount bumped) rather than a fresh copy, so
  // recorded calls stay observable through either handle.
  c10::intrusive_ptr<c10d::Store> clone() override {
    return c10::intrusive_ptr<c10d::Store>::reclaim_copy(this);
  }

  int64_t add(const std::string&, int64_t) override { return 0; }
  bool deleteKey(const std::string& key) override { return data_.erase(key) > 0; }
  bool check(const std::vector<std::string>& keys) override {
    for (const auto& k : keys) {
      if (data_.find(k) == data_.end()) return false;
    }
    return true;
  }
  int64_t getNumKeys() override { return static_cast<int64_t>(data_.size()); }
  void wait(const std::vector<std::string>&) override {}
  void wait(const std::vector<std::string>&, const std::chrono::milliseconds&) override {}

  // Keys this rank published and looked up, in order. Both stay empty for the
  // zero-size path.
  const std::vector<std::string>& set_keys() const { return set_keys_; }
  const std::vector<std::string>& requested_keys() const { return requested_keys_; }

 private:
  std::map<std::string, std::vector<uint8_t>> data_;
  std::vector<std::string> set_keys_;
  std::vector<std::string> requested_keys_;
};

neuron::P2PEntry ZeroSizeRecv(int tag, int peer = kPeerRank) {
  return neuron::P2PEntry{neuron::P2PEntry::Kind::kRecv, /*storage_va=*/nullptr, /*size=*/0, peer,
                          tag};
}

neuron::P2PEntry ZeroSizeSend(int tag, int peer = kPeerRank) {
  return neuron::P2PEntry{neuron::P2PEntry::Kind::kSend, /*storage_va=*/nullptr, /*size=*/0, peer,
                          tag};
}

// Allocation from the allocator registry
constexpr uintptr_t kStorageVA = 0x1000;
// Mapped NRT HBM VA
constexpr uintptr_t kHbmVA = 0x7F0000000000ULL;

// Stub for ResolveHbmVA
void* FakeResolveHbmVA(void* storage_va) {
  EXPECT_EQ(reinterpret_cast<uintptr_t>(storage_va), kStorageVA);
  return reinterpret_cast<void*>(kHbmVA);
}

// A send that starts offset_bytes into kStorageVA
neuron::P2PEntry SendAtOffset(size_t offset_bytes, size_t size) {
  return neuron::P2PEntry{neuron::P2PEntry::Kind::kSend,
                          reinterpret_cast<void*>(kStorageVA),
                          size,
                          kPeerRank,
                          /*tag=*/0,
                          offset_bytes};
}

}  // namespace

// ===========================================================================
// Descriptor wire format — the only bytes that cross between ranks.
// ===========================================================================

TEST(TransferDescriptor, RoundTripsRegionFields) {
  // The descriptor is the only thing crossing between ranks; a dropped or
  // narrowed field silently corrupts the remote write's target.
  neuron::rdma::TransferDescriptor desc;
  desc.set_receiver_endpoint(std::string("\x01\x00\x02", 3));  // binary fi_getname blob
  desc.set_transfer_id(0xFFFFFFFFu);
  desc.set_rank(7);
  auto* region = desc.add_regions();
  region->set_remote_addr(0x7F0000001000ULL);
  region->set_size(1ULL << 40);
  region->set_rkey(0xABCDEF0123456789ULL);

  std::string bytes;
  ASSERT_TRUE(desc.SerializeToString(&bytes));
  neuron::rdma::TransferDescriptor parsed;
  ASSERT_TRUE(parsed.ParseFromString(bytes));

  EXPECT_EQ(parsed.receiver_endpoint(), std::string("\x01\x00\x02", 3));
  EXPECT_EQ(parsed.transfer_id(), 0xFFFFFFFFu);
  EXPECT_EQ(parsed.rank(), 7);
  ASSERT_EQ(parsed.regions_size(), 1);
  EXPECT_EQ(parsed.regions(0).remote_addr(), 0x7F0000001000ULL);
  EXPECT_EQ(parsed.regions(0).size(), 1ULL << 40);
  EXPECT_EQ(parsed.regions(0).rkey(), 0xABCDEF0123456789ULL);
}

TEST(TransferDescriptor, EmptyBytesParseAsRegionlessMessage) {
  // proto3 accepts empty input as a valid empty message. The mailbox seq
  // handshake (not parse success) is what proves a slot was actually written.
  neuron::rdma::TransferDescriptor parsed;
  EXPECT_TRUE(parsed.ParseFromString(""));
  EXPECT_EQ(parsed.regions_size(), 0);
}

class RdmaManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    store_ = c10::make_intrusive<FakeStore>();
    auto& mgr = RdmaManager::Instance();
    mgr.SetStore(store_);
    mgr.SetRank(kSelfRank);
  }

  FakeStore& store() { return *store_; }
  RdmaManager& mgr() { return RdmaManager::Instance(); }

  // --- private-member seams (friendship-gated) ---
  uint32_t nextSeq(int src, int dst, int tag) { return mgr().NextSeq(src, dst, tag); }
  static uint64_t tagChannelKey(int peer, int tag) { return RdmaManager::TagChannelKey(peer, tag); }
  static bool recvSlotFree(const std::set<uint32_t>& open_seqs, uint32_t seq) {
    return RdmaManager::RecvSlotFree(open_seqs, seq);
  }
  static void* resolveEntryVAs(std::vector<P2PEntry>& entries, void* (*resolve)(void*)) {
    return RdmaManager::ResolveEntryVAs(entries, resolve);
  }
  static constexpr uint32_t kRingDepth = RdmaManager::kRingDepth;

  using Status = std::shared_ptr<RdmaManager::BatchStatus>;
  // Returns the status into which the manager publishes completion (same handle c10d::Work holds).
  Status submitBatch(std::vector<P2PEntry> entries) {
    auto status = std::make_shared<RdmaManager::BatchStatus>();
    mgr().SubmitBatch(std::move(entries), /*tensors=*/{}, status);
    return status;
  }
  static bool done(const Status& s) { return s->done.load(std::memory_order_acquire); }

  c10::intrusive_ptr<FakeStore> store_;
};

// ===========================================================================
// NextSeq: per-(src,dst,tag) counters kept in lockstep across ranks.
// The manager is a singleton with persistent counters, so each test uses a
// tuple range no other test touches (src/dst >= 40, tags >= 500).
// ===========================================================================

TEST_F(RdmaManagerTest, NextSeqAdvancesPerTuple) {
  // Consecutive transfers on one tuple must occupy consecutive seq slots, or the
  // sender's expected_seq guard would reject the receiver's descriptor.
  EXPECT_EQ(nextSeq(40, 41, 500), 0u);
  EXPECT_EQ(nextSeq(40, 41, 500), 1u);
  EXPECT_EQ(nextSeq(40, 41, 500), 2u);
}

TEST_F(RdmaManagerTest, NextSeqIsIndependentPerTag) {
  // Distinct tags are distinct streams: both start at 0. A shared counter would
  // strand the peer waiting on the seq the other tag consumed.
  EXPECT_EQ(nextSeq(42, 43, 501), 0u);
  EXPECT_EQ(nextSeq(42, 43, 502), 0u);
}

TEST_F(RdmaManagerTest, NextSeqIsIndependentPerEndpoint) {
  // Same tag, different src or dst — each (src,dst) pair is its own stream.
  EXPECT_EQ(nextSeq(44, 45, 503), 0u);
  EXPECT_EQ(nextSeq(46, 45, 503), 0u);  // different src
  EXPECT_EQ(nextSeq(44, 47, 503), 0u);  // different dst
}

TEST_F(RdmaManagerTest, NextSeqSeparatesSendAndRecvDirections) {
  // (src,dst) ordering distinguishes the two directions, so a bidirectional
  // exchange on one tag does not collide — both sit at seq 0.
  EXPECT_EQ(nextSeq(48, 49, 504), 0u);
  EXPECT_EQ(nextSeq(49, 48, 504), 0u);  // reversed direction is a separate stream
}

TEST_F(RdmaManagerTest, NextSeqRejectsFieldOverflow) {
  // (src,dst,tag) each pack into 20 bits; an out-of-range value would bleed into
  // the adjacent field and alias another tuple's counter.
  constexpr int kOverflow = 1 << 20;
  EXPECT_THROW(nextSeq(kOverflow, 1, 1), c10::Error);
  EXPECT_THROW(nextSeq(1, kOverflow, 1), c10::Error);
  EXPECT_THROW(nextSeq(1, 1, kOverflow), c10::Error);
}

// ===========================================================================
// TagChannelKey: packs (peer, tag) into the lazily-created channel-map key.
// Distinct channels must map to distinct keys, or two channels would alias one
// buffer + imm-token set.
// ===========================================================================

TEST_F(RdmaManagerTest, TagChannelKeyIsInjective) {
  std::set<uint64_t> seen;
  for (int peer = 0; peer < 40; ++peer) {
    for (int tag = 0; tag < 40; ++tag) {
      EXPECT_TRUE(seen.insert(tagChannelKey(peer, tag)).second)
          << "channel-key collision at peer=" << peer << " tag=" << tag;
    }
  }
}

TEST_F(RdmaManagerTest, TagChannelKeySeparatesPeerAndTag) {
  // peer and tag occupy disjoint halves of the 64-bit key.
  EXPECT_NE(tagChannelKey(1, 0), tagChannelKey(0, 1));
  EXPECT_EQ(tagChannelKey(0, 5), tagChannelKey(0, 5));
}

// ===========================================================================
// RecvSlotFree: a recv writes its descriptor into slot seq % kRingDepth only when
// no open recv on the channel is kRingDepth or more seqs older. A count of open
// recvs is not enough: data can arrive out of order, and the slot follows the seq.
// ===========================================================================

TEST_F(RdmaManagerTest, RecvSlotFreeAllowsAFullWindow) {
  std::set<uint32_t> open;
  for (uint32_t seq = 0; seq < kRingDepth; ++seq) open.insert(seq);
  for (uint32_t seq = 0; seq < kRingDepth; ++seq) EXPECT_TRUE(recvSlotFree(open, seq));
}

TEST_F(RdmaManagerTest, RecvSlotFreeBlocksTheSlotOfTheOldestOpenRecv) {
  // seq kRingDepth maps to the slot of seq 0, which is still open.
  std::set<uint32_t> open{0, kRingDepth};
  EXPECT_FALSE(recvSlotFree(open, kRingDepth));
}

TEST_F(RdmaManagerTest, RecvSlotFreeIgnoresOutOfOrderArrivals) {
  // Data for seqs 1..kRingDepth-1 arrived before seq 0. The open count is small, but
  // seq kRingDepth still maps to the slot of seq 0, so it must wait.
  std::set<uint32_t> open{0, kRingDepth};
  EXPECT_LT(open.size(), kRingDepth);
  EXPECT_FALSE(recvSlotFree(open, kRingDepth));
  open.erase(0);
  EXPECT_TRUE(recvSlotFree(open, kRingDepth));
}

TEST_F(RdmaManagerTest, RecvSlotFreeHoldsALaterBatchBehindAnUnpostedRecv) {
  // An earlier batch's recvs are open but not posted. A later shallow batch on the
  // same channel must not take their slots.
  std::set<uint32_t> open;
  for (uint32_t seq = 0; seq <= kRingDepth + 1; ++seq) open.insert(seq);
  EXPECT_FALSE(recvSlotFree(open, kRingDepth + 1));
}

// ===========================================================================
// Entry addressing: storage base VA + view offset -> nrt_va.
// ===========================================================================

TEST_F(RdmaManagerTest, EntryAtStorageBaseAddressesHbmBase) {
  std::vector<neuron::P2PEntry> entries{SendAtOffset(/*offset_bytes=*/0, /*size=*/32)};
  EXPECT_EQ(resolveEntryVAs(entries, FakeResolveHbmVA), reinterpret_cast<void*>(kHbmVA));
  EXPECT_EQ(entries[0].nrt_va, reinterpret_cast<void*>(kHbmVA));
}

TEST_F(RdmaManagerTest, EntryWithViewOffsetAddressesWithOffset) {
  constexpr size_t kOffset = 8;
  std::vector<neuron::P2PEntry> entries{SendAtOffset(kOffset, /*size=*/8)};
  resolveEntryVAs(entries, FakeResolveHbmVA);
  EXPECT_EQ(entries[0].nrt_va, reinterpret_cast<void*>(kHbmVA + kOffset));
}

TEST_F(RdmaManagerTest, EachEntryInABatchKeepsOwnOffset) {
  std::vector<neuron::P2PEntry> entries{SendAtOffset(0, 8), SendAtOffset(8, 8),
                                        SendAtOffset(56, 8)};
  resolveEntryVAs(entries, FakeResolveHbmVA);
  EXPECT_EQ(entries[0].nrt_va, reinterpret_cast<void*>(kHbmVA));
  EXPECT_EQ(entries[1].nrt_va, reinterpret_cast<void*>(kHbmVA + 8));
  EXPECT_EQ(entries[2].nrt_va, reinterpret_cast<void*>(kHbmVA + 56));
}

TEST_F(RdmaManagerTest, LazyFabricInitGetsBaseVA) {
  std::vector<neuron::P2PEntry> entries{SendAtOffset(/*offset_bytes=*/64, /*size=*/16)};
  EXPECT_EQ(resolveEntryVAs(entries, FakeResolveHbmVA), reinterpret_cast<void*>(kHbmVA));
}

TEST_F(RdmaManagerTest, ZeroSizeEntryKeepsNullVAAndNeverResolved) {
  std::vector<neuron::P2PEntry> entries{ZeroSizeSend(/*tag=*/600)};
  void* first = resolveEntryVAs(entries, [](void*) -> void* {
    ADD_FAILURE() << "a zero-size entry has no VA to resolve";
    return nullptr;
  });
  EXPECT_EQ(first, nullptr);
  EXPECT_EQ(entries[0].nrt_va, nullptr);
}

TEST_F(RdmaManagerTest, FabricInitVAComesFromTheFirstRealVA) {
  std::vector<neuron::P2PEntry> entries{ZeroSizeSend(/*tag=*/601),
                                        SendAtOffset(/*offset_bytes=*/16, /*size=*/4)};
  EXPECT_EQ(resolveEntryVAs(entries, FakeResolveHbmVA), reinterpret_cast<void*>(kHbmVA));
  EXPECT_EQ(entries[0].nrt_va, nullptr);
  EXPECT_EQ(entries[1].nrt_va, reinterpret_cast<void*>(kHbmVA + 16));
}

// ===========================================================================
// Zero-size (empty-tensor) path: local, fabric-free, store-free.
// ===========================================================================

// A zero-size batch has no HBM VA to init the fabric with and moves no bytes, so
// SubmitBatch must complete it entirely locally: the batch is already finalized
// when it returns and the store is never touched.
TEST_F(RdmaManagerTest, ZeroSizeRecvCompletesLocallyWithoutStoreOrFabric) {
  constexpr int kTag = 1;
  Status st;
  ASSERT_NO_THROW(st = submitBatch({ZeroSizeRecv(kTag)}));
  // Satisfied without any data completion ever arriving.
  EXPECT_TRUE(done(st));
  // The descriptor exchange is skipped entirely: nothing crossed the store.
  EXPECT_TRUE(store().set_keys().empty());
  EXPECT_TRUE(store().requested_keys().empty());
}

TEST_F(RdmaManagerTest, ZeroSizeSendCompletesLocallyWithoutStoreOrFabric) {
  constexpr int kTag = 2;
  Status st;
  ASSERT_NO_THROW(st = submitBatch({ZeroSizeSend(kTag)}));
  EXPECT_TRUE(done(st));
  EXPECT_TRUE(store().set_keys().empty());
  EXPECT_TRUE(store().requested_keys().empty());
}

TEST_F(RdmaManagerTest, AllZeroSizeBatchNeverTouchesUninitializedFabric) {
  // Regression: an all-zero-size batch has no HBM VA to lazily initialize the
  // fabric with, so it must complete without ever calling into libfabric. Routed
  // through the mailbox this segfaulted on a null endpoint/AV.
  constexpr int kTag = 3;
  Status st;
  ASSERT_NO_THROW(st = submitBatch({ZeroSizeRecv(kTag), ZeroSizeSend(kTag, /*peer=*/2)}));
  EXPECT_TRUE(done(st));
  EXPECT_TRUE(store().set_keys().empty());
  EXPECT_TRUE(store().requested_keys().empty());
}

TEST_F(RdmaManagerTest, MixedZeroSizeSendAndRecvInOneBatchBothComplete) {
  constexpr int kTag = 4;
  Status st;
  ASSERT_NO_THROW(st = submitBatch({ZeroSizeRecv(kTag), ZeroSizeSend(kTag)}));
  EXPECT_TRUE(done(st));
}

TEST_F(RdmaManagerTest, ZeroSizeAcceptsLargeTag) {
  // Tags are unbounded (channels are created lazily per (peer, tag)); zero-size
  // in particular is bounded only by NextSeq's 20-bit field. A large tag that a
  // fixed per-peer slot table would have rejected must be accepted.
  constexpr int kLargeTag = (1 << 20) - 7;
  EXPECT_NO_THROW(submitBatch({ZeroSizeRecv(kLargeTag)}));
}

// ===========================================================================
// Batch bookkeeping.
// ===========================================================================

TEST_F(RdmaManagerTest, CompletionIsObservableRepeatedly) {
  // A finalized batch is retired from the manager, but its status handle outlives
  // it, so a Work polling isCompleted() repeatedly keeps seeing done.
  constexpr int kTag = 5;
  const Status st = submitBatch({ZeroSizeRecv(kTag)});
  ASSERT_TRUE(done(st));
  EXPECT_TRUE(done(st));
  EXPECT_TRUE(store().set_keys().empty());
  EXPECT_TRUE(store().requested_keys().empty());
}

TEST_F(RdmaManagerTest, AdmissionFailureIsPublishedNotThrown) {
  // A failure with no registered batch to carry it must still reach the Work
  // through its status. Throwing instead would leave `done` unset, so the Work
  // would never complete and wait() would block until the watchdog fired.
  //
  // Empty is the cheapest admission failure to provoke; callers never submit one
  // (send/recv always carry an entry, endCoalescing returns early when every op was
  // a same-rank pair), but a tag over NextSeq's 20-bit field takes the same path.
  auto status = std::make_shared<RdmaManager::BatchStatus>();
  EXPECT_NO_THROW(mgr().SubmitBatch({}, /*tensors=*/{}, status));
  ASSERT_TRUE(done(status));
  EXPECT_FALSE(status->error.empty());
}

TEST_F(RdmaManagerTest, AdmissionFailureMovesTensorsToHook) {
  // The hook selects the thread that releases the tensors, so the failure path must give
  // them to it, not release them on the host worker.
  auto status = std::make_shared<RdmaManager::BatchStatus>();
  std::vector<at::Tensor> received;
  bool hook_ran = false;
  mgr().SubmitBatch({}, std::vector<at::Tensor>(2), status,
                    [&](const std::string& error, std::vector<at::Tensor> tensors) {
                      hook_ran = true;
                      EXPECT_FALSE(error.empty());
                      received = std::move(tensors);
                    });
  ASSERT_TRUE(hook_ran);
  EXPECT_EQ(received.size(), 2u);
  ASSERT_TRUE(done(status));
}

TEST_F(RdmaManagerTest, TagOverflowIsPublishedNotThrown) {
  // NextSeq packs (src, dst, tag) into 20 bits each; an out-of-range tag would
  // alias another tuple's counter. The guard fires during admission, so it takes
  // the publish-not-throw path above rather than hanging the Work.
  auto status = std::make_shared<RdmaManager::BatchStatus>();
  EXPECT_NO_THROW(mgr().SubmitBatch({ZeroSizeRecv(1 << 20)}, /*tensors=*/{}, status));
  ASSERT_TRUE(done(status));
  EXPECT_NE(status->error.find("20-bit field width"), std::string::npos) << status->error;
}

}  // namespace neuron
