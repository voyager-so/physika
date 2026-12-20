// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "gpu/plan.h"

namespace physika::world {
// Estimate and allocate from the same page walk. A generation number selects
// published slots independently of the alternating private state slots.
gpu::Cost estimate(gpu::Device &, const gpu::Plan &, uint32_t held);
class Uploads {
 public:
  explicit Uploads(const gpu::View &staging) : staging(staging) {}
  void copy(gpu::Chunks &, const gpu::View &, core::ByteView);
  uint64_t remaining() const {
    if (page == staging.pages.size()) return 0;
    return staging.capacity * staging.stride -
           (uint64_t(page) * staging.per_page * staging.stride + offset);
  }
  void reset() { page = offset = 0; }
 private:
  const gpu::View &staging;
  size_t page = 0;
  uint64_t offset = 0;
};
class Storage {
 public:
  Storage(gpu::Device &, const gpu::Plan &, uint32_t held);
  // Only discardable destination slots, after their last consumer has retired.
  void reserve(gpu::Views &, const std::string &grid, uint32_t rows,
               uint64_t &resident, uint64_t budget);
  gpu::Views views(uint32_t published, uint64_t serial) const;
 private:
  gpu::Device &device;
  struct Column {
    gpu::View view;
    std::vector<std::unique_ptr<gpu::Buffer>> buffers;
  };
  Column allocate(const gpu::Array &, uint64_t);
  struct Slots { gpu::Array spec; std::vector<Column> views; };
  std::map<std::string, Slots> arrays;
};
} // namespace physika::world
