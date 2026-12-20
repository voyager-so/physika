// SPDX-License-Identifier: MIT OR Apache-2.0
#include "storage.h"
#include <set>

namespace physika::world {
namespace {
gpu::Allocation allocation(const gpu::Array &a, uint64_t records) {
  return {(records * a.stride + 3) & ~uint64_t(3), a.memory, a.usage};
}
void add(uint64_t &total, uint64_t bytes, uint64_t count, const std::string &name) {
  if (count && bytes > (UINT64_MAX - total) / count)
    throw core::Error("gpu.layout", "Allocation estimate overflow", "Reduce capacity or leases", name);
  total += bytes * count;
}
}
gpu::Cost estimate(gpu::Device &device, const gpu::Plan &plan, uint32_t held) {
  gpu::Cost total{};
  std::set<std::string> names;
  for (const auto &a : plan) {
    if (a.name.empty() || !names.insert(a.name).second)
      throw core::Error("gpu.layout", "Missing or duplicate array name", "Check module plans", a.name);
    auto l = layout(a, device.limits(), held);
    auto charge = [&](uint64_t rows, uint64_t pages) {
      if (!pages) return;
      auto cost = device.cost(allocation(a, rows));
      uint64_t n = 0;
      add(n, pages, l.slots, a.name);
      add(total.host, cost.host, n, a.name);
      add(total.device, cost.device, n, a.name);
    };
    auto rows = std::min(a.initial, a.capacity);
    charge(l.per_page, rows / l.per_page);
    if (auto tail = rows % l.per_page) charge(tail, 1);
  }
  return total;
}
Storage::Column Storage::allocate(const gpu::Array &a, uint64_t rows) {
  auto l = layout(a, device.limits(), 0);
  Column column{{{}, rows, a.stride, l.per_page}, {}};
  auto &v = column.view;
  while (rows) {
    auto n = std::min<uint64_t>(rows, l.per_page);
    auto b = device.allocate(allocation(a, n));
    auto page = b->view();
    page.bytes = n * a.stride;
    v.pages.push_back(page);
    if (a.memory != gpu::Memory::device) v.mapped.push_back(b->mapped());
    column.buffers.push_back(std::move(b));
    rows -= n;
  }
  return column;
}
Storage::Storage(gpu::Device &dev, const gpu::Plan &plan, uint32_t held) : device(dev) {
  for (const auto &a : plan) {
    auto l = layout(a, device.limits(), held);
    auto &slots = arrays[a.name];
    slots.spec = a;
    if (!a.capacity) l.slots = 1;
    for (uint64_t s = 0; s < l.slots; ++s)
      slots.views.push_back(allocate(a, std::min(a.initial, a.capacity)));
  }
}
void Storage::reserve(gpu::Views &next, const std::string &grid, uint32_t rows,
                      uint64_t &resident, uint64_t budget) {
  auto prefix = grid + "/";
  struct Change { Column *slot; gpu::View *view; gpu::Array spec; };
  std::vector<Change> changes;
  uint64_t required = resident;
  for (auto it = arrays.lower_bound(prefix); it != arrays.end() &&
       it->first.compare(0, prefix.size(), prefix) == 0; ++it) {
    auto &slots = it->second;
    auto a = slots.spec;
    if (a.initial >= a.capacity) continue;
    auto &v = next.at(a.name);
    if (rows <= v.capacity) continue;
    if (rows > a.capacity || a.memory != gpu::Memory::device || !v.capacity)
      throw core::Error("gpu.layout", "Invalid device column growth", "Check grid plan", a.name);
    auto slot = std::find_if(slots.views.begin(), slots.views.end(), [&](const Column &c) {
      return c.view.pages.front().buffer == v.pages.front().buffer;
    });
    if (slot == slots.views.end())
      throw core::Error("gpu.layout", "Unknown destination slot", "Refresh device views", a.name);
    // Charge one slot only. Published and previous state stay untouched.
    a.roles = core::SCRATCH;
    a.initial = v.capacity;
    required -= estimate(device, {a}, 0).device;
    while (a.initial < rows) a.initial = std::min(a.capacity, 2 * a.initial);
    add(required, estimate(device, {a}, 0).device, 1, a.name);
    changes.push_back({&*slot, &v, a});
  }
  if (required > budget)
    throw core::Error("world.device_budget", "Grid growth exceeds device budget",
                      "Increase the device budget or voxel spacing", grid, {}, required);
  // These are fresh outputs. Release before replacing so growth has no
  // transient double allocation and never copies stale tentative data.
  for (auto &c : changes) c.slot->buffers.clear();
  for (auto &c : changes) {
    *c.slot = allocate(c.spec, c.spec.initial);
    *c.view = c.slot->view;
  }
  resident = required;
}
gpu::Views Storage::views(uint32_t published, uint64_t serial) const {
  gpu::Views result;
  for (auto &[name, slots] : arrays) {
    auto index = slots.views.size() == 1 ? 0 : slots.spec.roles & core::PUBLISHED ? published : serial % 2;
    result.emplace(name, slots.views.at(index).view);
  }
  return result;
}
} // namespace physika::world

#include <cstring>
namespace physika::world {
void Uploads::copy(gpu::Chunks &chunks, const gpu::View &dst, core::ByteView input) {
  if (!input.size) return;
  if (!input.data || input.size > dst.capacity * dst.stride ||
      (input.size % 4 && input.size != dst.capacity * dst.stride))
    throw core::Error("gpu.upload","Invalid destination range","Check upload size");
  auto data = static_cast<const std::byte *>(input.data);
  auto left = input.size;
  for (auto target : dst.pages) {
    auto bytes = std::min<uint64_t>(target.bytes,left);
    while (bytes) {
      if (page >= staging.pages.size())
        throw core::Error("gpu.upload","Staging capacity exceeded","Increase the declared upload bound");
      auto src = staging.pages[page];
      auto available = src.bytes-offset;
      auto n = std::min<uint64_t>({bytes,available,4u<<20});
      auto aligned = (n+3)&~3ull;
      if (!n || aligned>available || offset%4)
        throw core::Error("gpu.upload","Unaligned staging page","Use packed u32 staging pages");
      auto mapped = static_cast<std::byte *>(staging.mapped.at(page))+offset;
      std::memcpy(mapped,data,n);
      std::memset(mapped+n,0,aligned-n);
      src.offset += offset;
      src.bytes = target.bytes = aligned;
      chunks.push_back({"world.upload",uint32_t(aligned),
                        {gpu::Barrier{},gpu::Copy{src,target},gpu::Barrier{}}});
      offset += aligned;
      if (offset == staging.pages[page].bytes) { ++page; offset = 0; }
      target.offset += aligned;
      data += n;
      left -= n;
      bytes -= n;
    }
    if (!left) return;
  }
  throw core::Error("gpu.upload","Incomplete page list","Check the destination view");
}
} // namespace physika::world
