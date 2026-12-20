// SPDX-License-Identifier: MIT OR Apache-2.0
#include "cloth_solve.cpp"
#include "gpu/device.h"
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {
namespace gpu = physika::gpu;
using U = uint32_t;

struct Storage final : gpu::Buffer {
  explicit Storage(size_t size) : data(size) {}
  std::vector<char> data;
  gpu::Page view() const override {
    return {reinterpret_cast<uintptr_t>(data.data()), 0, data.size()};
  }
  void *mapped() override { return data.data(); }
};

char *address(gpu::Page page) {
  return reinterpret_cast<char *>(page.buffer) + page.offset;
}

// Synchronous executor for the bounded deformable graph. Only the
// independent tree walks are large enough to warrant a worker barrier.
// Every worker reads the same frozen positions and writes its own lanes.
class Host final : public gpu::Device, public gpu::Executor {
  gpu::Limits caps{1ull << 30,  16,       1ull << 30,  30,  {65535, 1, 1}, true,
                   "Slang CPU", "native", "cloth-cpp", true};
  std::mutex mutex;
  std::condition_variable start, done;
  std::vector<std::thread> workers;
  GlobalParams_0 *job = nullptr;
  std::atomic<U> next{0};
  U groups = 0, pending = 0;
  uint64_t epoch = 0;
  bool stop = false;

  void walk() {
    ComputeVaryingInput range{};
    for (;;) {
      U i = next.fetch_add(1, std::memory_order_relaxed);
      if (i >= groups)
        break;
      range.startGroupID.x = i;
      cloth_solve_Group(&range, nullptr, job);
    }
  }
  void worker() {
    uint64_t last = 0;
    std::unique_lock lock(mutex);
    for (;;) {
      start.wait(lock, [&] { return stop || epoch != last; });
      if (stop)
        return;
      last = epoch;
      lock.unlock();
      walk();
      lock.lock();
      if (!--pending)
        done.notify_one();
    }
  }
  void finish() {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    start.notify_all();
    for (auto &t : workers)
      t.join();
  }
  void dispatch(const gpu::Dispatch &d) {
    if (d.entry != "cloth_solve" || d.bindings.size() != 30)
      throw std::logic_error("Unexpected CPU cloth dispatch");
    GlobalParams_0 g{};
    size_t k = 0;
    auto bind = [&](auto &b) {
      auto p = d.bindings.at(k++);
      b.data = reinterpret_cast<decltype(b.data)>(address(p));
      b.count = p.bytes / sizeof(*b.data);
    };
    bind(g.args_0);
    bind(g.pos_0);
    bind(g.old_0);
    bind(g.vel_0);
    bind(g.weight_0);
    bind(g.edges_0);
    bind(g.faces_0);
    bind(g.offsets_0);
    bind(g.incident_0);
    bind(g.order_0);
    bind(g.tree_0);
    bind(g.correction_0);
    bind(g.dist_0);
    bind(g.normal_0);
    bind(g.wall_0);
    bind(g.pinStart_0);
    bind(g.pinEnd_0);
    bind(g.rest_1);
    bind(g.materials_0);
    bind(g.owner_0);
    bind(g.boundary_0);
    bind(g.poses_0);
    bind(g.sweptWalls_0);
    bind(g.contact_0);
    bind(g.loads_0);
    bind(g.faceBlocks_0);
    bind(g.chambers_0);
    bind(g.partials_0);
    bind(g.gas_0);
    bind(g.visits_0);
    auto pass = g.args_0.data->passId_0;
    if (pass == 10 && !workers.empty() && d.groups[0] > 1) {
      std::unique_lock lock(mutex);
      job = &g;
      groups = d.groups[0];
      next = 0;
      pending = workers.size();
      ++epoch;
      lock.unlock();
      start.notify_all();
      walk();
      lock.lock();
      done.wait(lock, [&] { return !pending; });
      job = nullptr;
    } else {
      ComputeVaryingInput range{};
      range.endGroupID = {d.groups[0], 1, 1};
      cloth_solve(&range, nullptr, &g);
    }
  }

public:
  explicit Host(U threads) {
    try {
      for (U i = 1; i < std::min(threads, 8u); ++i)
        workers.emplace_back([this] { worker(); });
    } catch (...) {
      finish();
      throw;
    }
  }
  ~Host() override { finish(); }
  const gpu::Limits &limits() const override { return caps; }
  gpu::Cost overhead() const override { return {}; }
  gpu::Cost cost(gpu::Allocation a) const override { return {a.bytes, 0}; }
  std::unique_ptr<gpu::Buffer> allocate(gpu::Allocation a) override {
    return std::make_unique<Storage>(a.bytes);
  }
  void warm_group(const std::vector<gpu::Kernel> &) override {}
  void *timeline() const override { return nullptr; }
  gpu::Value completed() const override { return 0; }
  void wait(gpu::Value) override {}
  void wait_host(gpu::Value) override {}
  gpu::Executor &executor() override { return *this; }
  std::vector<gpu::Timing> collect() override { return {}; }
  gpu::Receipt
  run(const gpu::Chunks &chunks, gpu::Value, gpu::Value,
      const std::function<bool(gpu::Progress)> &progress) override {
    gpu::Receipt receipt{};
    for (auto &chunk : chunks) {
      for (auto &cmd : chunk.commands) {
        if (auto c = std::get_if<gpu::Copy>(&cmd))
          std::memcpy(address(c->dst), address(c->src), c->src.bytes);
        else if (auto d = std::get_if<gpu::Dispatch>(&cmd))
          dispatch(*d);
      }
      ++receipt.submitted;
      if (progress && !progress({receipt.submitted, chunks.size(), 0})) {
        receipt.cancelled = true;
        break;
      }
    }
    return receipt;
  }
};
} // namespace

std::shared_ptr<physika::gpu::Device> deformable_cpu(uint32_t threads) {
  return std::make_shared<Host>(threads);
}
