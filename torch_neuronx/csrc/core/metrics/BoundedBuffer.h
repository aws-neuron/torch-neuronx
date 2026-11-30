#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace at::neuron::metrics {

// Callers provide synchronization. IDs survive clear and capacity changes.
template <typename T>
class BoundedBuffer {
 public:
  void resize(size_t capacity) {
    if (capacity == 0) throw std::invalid_argument("The buffer capacity must be positive.");
    if (capacity == entries_.size()) return;
    std::vector<Entry> entries(capacity);
    const auto retained = std::min(size_, capacity);
    for (auto id = next_id_ - retained; id < next_id_; ++id) {
      entries[(id - 1) % capacity] = std::move(entries_[(id - 1) % entries_.size()]);
    }
    dropped_ += size_ - retained;
    size_ = retained;
    entries_.swap(entries);
  }

  uint64_t push(T value) {
    const auto id = next_id_++;
    entries_[(id - 1) % entries_.size()] = {id, std::move(value)};
    if (size_ == entries_.size()) {
      ++dropped_;
    } else {
      ++size_;
    }
    return id;
  }

  T* find(uint64_t id) {
    if (id == 0 || entries_.empty()) return nullptr;
    auto& entry = entries_[(id - 1) % entries_.size()];
    return entry.id == id ? &entry.value : nullptr;
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    for (auto id = next_id_ - size_; id < next_id_; ++id) {
      fn(entries_[(id - 1) % entries_.size()].value);
    }
  }

  std::vector<T> snapshot() const {
    std::vector<T> result;
    result.reserve(size_);
    for_each([&](const T& value) { result.push_back(value); });
    return result;
  }

  uint64_t dropped() const { return dropped_; }

  void clear() {
    std::fill(entries_.begin(), entries_.end(), Entry{});
    size_ = 0;
    dropped_ = 0;
  }

 private:
  struct Entry {
    uint64_t id = 0;
    T value{};
  };
  std::vector<Entry> entries_;
  size_t size_ = 0;
  uint64_t next_id_ = 1;
  uint64_t dropped_ = 0;
};

}  // namespace at::neuron::metrics
