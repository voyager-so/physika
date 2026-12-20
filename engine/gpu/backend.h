// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "device.h"
#include "core/intent.h"
#include <algorithm>
#include <mutex>

namespace physika::gpu {
[[noreturn]] inline void fail(std::string message, std::string path = "gpu",
                              std::string code = "gpu.invalid") {
  throw core::Error(code, message, "Check device support, queue ownership and command ranges", path);
}
constexpr size_t in_flight = 2, batch_limit = 128, command_limit = 1024;
struct Backend : Device, Executor {
  Limits caps{};
  Value last = 0;
  double budget_ns = 60000000;
  double budget_scale = 1;
  double predicted_ns(const Chunk&) const;
  bool host_event = false;
  const Limits& limits() const override { return caps; }
  Executor& executor() override { return *this; }
  Cost overhead() const override { return {8ull << 20, 8ull << 20}; }
  virtual vs_device borrow() const = 0;
  virtual void compile(const Kernel&, core::Hash) = 0;
  virtual void submit(const Chunk*, size_t, Value, Value, Value) = 0;
  virtual uint64_t elapsed(size_t) = 0;
  virtual void sync(Value) = 0;
  virtual void drain() noexcept = 0;
  void wait(Value) override;
  std::mutex pipeline_mutex;
  void warm_group(const std::vector<Kernel>&) override;
  Receipt run(const Chunks&, Value, Value, const std::function<bool(Progress)>&) override;
  std::vector<Timing> collect() override;
  uint64_t padded(Allocation) const;
  std::map<uint64_t, uint64_t> sizes;

 private:
  struct Layout {
    Extent threads;
    uint32_t count;
    core::Hash hash;
  };
  std::map<std::string, Layout> layouts;
  std::map<std::string, double> estimates;
  std::vector<Timing> samples;
  std::array<size_t, in_flight> counts{};
  Value retired = 0;
  size_t pending = 0;
  void validate(const Chunk&) const;
  void retire(Value);
};
struct Storage : Buffer {
  Backend& owner;
  Page page{};
  explicit Storage(Backend& b) : owner(b) {}
  void publish(uint64_t handle, uint64_t bytes) {
    owner.sizes.emplace(handle, bytes);
    page = {handle, 0, bytes};
  }
  ~Storage() { owner.sizes.erase(page.buffer); }
  Page view() const override { return page; }
};
}  // namespace physika::gpu
