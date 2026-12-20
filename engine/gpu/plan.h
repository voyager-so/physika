// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "device.h"
#include "core/intent.h"
#include <algorithm>

namespace physika::gpu {
// Dense array split only between records. A record may be an entire tile.
struct Array {
  std::string name;
  uint64_t capacity;
  uint32_t stride;
  core::Role roles = core::SCRATCH;
  Memory memory = Memory::device;
  uint32_t usage = VS_STORAGE;
  uint32_t page_bytes = UINT32_MAX; // shader addressing range
  uint64_t initial = UINT64_MAX; // initial rows for growable device columns
};
using Plan = std::vector<Array>;

struct Layout {
  uint32_t per_page, pages;
  uint64_t slots, bytes_per_slot;
};
inline Layout layout(const Array &a, const Limits &limits, uint32_t held) {
  // Both APIs can bind larger ranges than a 32-bit shader byte address.
  const auto bytes = std::min<uint64_t>(limits.binding_bytes, a.page_bytes);
  if (!a.stride || a.stride > bytes || a.capacity > UINT64_MAX / a.stride ||
      (a.roles & ~core::BOTH))
    throw core::Error("gpu.layout", "Invalid device array", "Check stride and capacity", a.name);
  const auto per_page = uint32_t(bytes / a.stride);
  const auto pages = a.capacity / per_page + (a.capacity % per_page != 0);
  const auto slots = a.roles & core::PUBLISHED ? 2ull + held : a.roles & core::STATE ? 2ull : 1ull;
  const auto size = a.capacity * a.stride;
  if (pages > UINT32_MAX || size > UINT64_MAX / slots)
    throw core::Error("gpu.layout", "Device layout overflow", "Reduce capacity or leases", a.name);
  return {per_page, uint32_t(pages), slots, size};
}
struct View {
  Pages pages;
  uint64_t capacity;
  uint32_t stride, per_page;
  std::vector<void *> mapped{}; // upload and readback pages only
};
using Views = std::map<std::string, View, std::less<>>;
struct Step {
  const Views &previous, &next; // qualified world names
  Chunks &chunks;
  // Copy bytes now into admitted staging and append any necessary transfers.
  std::function<void(const View &, core::ByteView)> upload;
};
} // namespace physika::gpu
