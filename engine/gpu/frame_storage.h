// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "gpu/device.h"
#include <algorithm>
#include <map>
#include <tuple>

namespace physika::gpu {
// Recycle scratch across synchronous intervals, never within a command
// stream. Only the allocation survives, including for pressure scratch.
class FrameStorage final : public gpu::Device {
  using Key=std::tuple<uint64_t,gpu::Memory,uint32_t>;
  struct Slot {
    gpu::Cost cost;
    std::unique_ptr<gpu::Buffer> buffer;
    bool returned = false;
  };
  using Pool=std::multimap<Key,Slot>;
  struct Slice final : gpu::Buffer {
    Slot &slot;
    bool &dirty;
    Slice(Slot &s, bool &d) : slot(s), dirty(d) {}
    ~Slice() { dirty = slot.returned = true; }
    gpu::Page view() const override { return slot.buffer->view(); }
    void *mapped() override { return slot.buffer->mapped(); }
  };
  gpu::Device &device;
  Pool active, idle;
  gpu::Cost released{};
  uint64_t limit, retained = 0;
  bool dirty = false;

 public:
  explicit FrameStorage(gpu::Device &d, uint64_t bytes = UINT64_MAX) : device(d), limit(bytes) {}
  void begin_frame() {
    idle.clear();
    idle.swap(active);
    released={};
    retained = 0;
    dirty = false;
  }
  std::unique_ptr<gpu::Buffer> allocate(gpu::Allocation a) override {
    // The bounded outer pool wraps real device allocations. If a grid is
    // replaced or a module evicts scratch, release its retired storage
    // before admitting replacements. In the inner interval arena, raw
    // pages can still be referenced by recorded commands until begin_frame.
    if (dirty && limit != UINT64_MAX) {
      for (auto it = active.begin(); it != active.end();) {
        if (!it->second.returned) { ++it; continue; }
        auto c = it->second.cost;
        retained -= std::max(c.host, c.device);
        it = active.erase(it);
      }
      dirty = false;
    }
    Key key{a.bytes,a.memory,a.usage};
    auto found=idle.find(key);
    auto need=found==idle.end() ? device.cost(a) : found->second.cost;
    auto bytes=std::max(need.host, need.device);
    if (bytes > limit - retained) {
      idle.clear();
      return device.allocate(a);
    }
    retained += bytes;
    if (found!=idle.end()) {
      auto slot=active.insert(idle.extract(found));
      slot->second.returned = false;
      return std::make_unique<Slice>(slot->second, dirty);
    }

    // A changed layout must not retain the old pressure grid next to
    // the new one. Fund growth from retired pages first, largest first.
    auto it=idle.end();
    while (it!=idle.begin() && (released.host<need.host || released.device<need.device)) {
      auto available=(--it)->second.cost;
      if ((released.host>=need.host || !available.host) &&
          (released.device>=need.device || !available.device)) continue;
      released.host+=available.host;
      released.device+=available.device;
      it=idle.erase(it);
    }
    released.host-=std::min(released.host,need.host);
    released.device-=std::min(released.device,need.device);
    auto slot=active.emplace(key,Slot{need,device.allocate(a)});
    return std::make_unique<Slice>(slot->second, dirty);
  }
  const gpu::Limits &limits() const override { return device.limits(); }
  gpu::Cost overhead() const override { return device.overhead(); }
  gpu::Cost cost(gpu::Allocation a) const override { return device.cost(a); }
  void warm_group(const std::vector<gpu::Kernel> &k) override { device.warm_group(k); }
  void *timeline() const override { return device.timeline(); }
  gpu::Value completed() const override { return device.completed(); }
  void wait(gpu::Value v) override { device.wait(v); }
  void wait_host(gpu::Value v) override { device.wait_host(v); }
  gpu::Executor &executor() override { return device.executor(); }
};
} // namespace physika::gpu
