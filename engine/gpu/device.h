// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "capi/physika.h"
#include "core/asset.h"
#include <array>
#include <functional>
#include <future>
#include <atomic>
#include <memory>
#include <variant>
#include <string_view>

namespace physika::gpu {
using Value = uint64_t;
using Page = vs_page; // borrowed native handle, byte offset, byte length
using Pages = std::vector<Page>;
using Extent = std::array<uint32_t, 3>;
enum class Memory { device, upload, readback };
inline constexpr uint32_t collider_bindings = 30;
inline constexpr uint32_t smoke_bindings = 31; // paged momentum correction
constexpr bool supports_smoke(uint32_t bindings, uint64_t bytes) {
  return bindings >= smoke_bindings && bytes >= (128ull << 20);
}
struct Limits {
  uint64_t binding_bytes, alignment, budget;
  uint32_t bindings;
  Extent groups;
  bool unified;
  std::string device, driver;
  std::string identity; // backend and adapter identifiers for local checkpoints
  bool software = false;
};
struct Allocation {
  uint64_t bytes;
  Memory memory = Memory::device;
  uint32_t usage = VS_STORAGE;
};
struct Cost { uint64_t host = 0, device = 0; };
class Buffer {
 public:
  virtual ~Buffer() = default;
  virtual Page view() const = 0;
  virtual void *mapped() = 0; // upload/readback only, coherent at submission/completion
};
struct Kernel {
  std::string entry;
  core::ByteView code; // SPIR-V or metallib, borrowed until warm returns
  Extent threads;
  uint32_t bindings;
};
struct Dispatch {
  std::string entry;
  Extent groups;
  Pages bindings; // set 0 in binding order, including any parameter buffer
};
struct Copy { Page src, dst; }; // equal-sized disjoint ranges
struct Barrier {}; // all earlier compute/transfer writes visible to subsequent commands
using Command = std::variant<Dispatch, Copy, Barrier>;
struct Chunk {
  std::string kind;
  uint32_t units; // positive, for scaling the timestamp estimate
  std::vector<Command> commands;
};
using Chunks = std::vector<Chunk>;
struct Timing { std::string kind; uint32_t units; uint64_t nanoseconds; };
struct Progress { size_t submitted, total; Value signal; };
struct Receipt { Value signal; size_t submitted; bool cancelled; };
class Executor {
 public:
  virtual ~Executor() = default;
  // Wait on engine and optional host timeline before the first command.
  virtual Receipt run(const Chunks &, Value ready, Value host_wait,
                      const std::function<bool(Progress)> &progress) = 0;
  virtual std::vector<Timing> collect() = 0; // consume completed timestamps
};
class Device {
 public:
  virtual ~Device() = default;
  virtual const Limits &limits() const = 0;
  virtual Cost overhead() const = 0; // fixed device and bounded executor pools
  virtual Cost cost(Allocation) const = 0;
  virtual std::unique_ptr<Buffer> allocate(Allocation) = 0;
  void warm(const Kernel &kernel) { warm_group({kernel}); }
  virtual void warm_group(const std::vector<Kernel> &) = 0;
  virtual void *timeline() const = 0;
  virtual Value completed() const = 0;
  virtual void wait(Value) = 0;
  virtual void wait_host(Value) = 0; // destruction after deferred lease release
  virtual Executor &executor() = 0;
};
std::unique_ptr<Device> open(const vs_device *host = nullptr);
// Serial CLI requests may share a device. Embedded worlds retain independent
// ownership and never participate in the worker's allocation pool.
class FrameStorage;
struct BusyRetry {
  unsigned attempts = 0;
  bool wait(std::string_view code);
};
struct Session {
  ~Session() { requested = true; }
  void join();
  void finish();
  // A killed first use has no timing sample. Reduce its initial grid on
  // each new device until the executor has measured the work.
  double budget_scale = 1;
  void discard() {
    pool.reset();
    native.reset();
    budget_scale *= .5;
  }
  std::atomic<bool> requested{false};
  std::future<std::unique_ptr<Device>> preparing;
  std::unique_ptr<Device> native;
  std::shared_ptr<FrameStorage> pool;
};
std::shared_ptr<Device> acquire(Session *);
} // namespace physika::gpu
