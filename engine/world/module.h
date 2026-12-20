// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "colliders.h"
#include "forces.h"
#include "core/vsim.h"
#include "core/checkpoint.h"

namespace physika::world {
using namespace physika::core;
enum class Residency { cpu, gpu };
struct Demand {
  uint64_t host = 0, device = 0, disk = 0, tiles = 0, particles = 0, pairs = 0;
  std::map<std::string, uint32_t> rows;
  gpu::Plan arrays;
  uint64_t uploads = 0;
  PoseDemand poses;
  ColliderDemand colliders;
};
struct ColumnRef { std::string table, name; };
struct Declaration {
  std::vector<TableDecl> owns;
  std::vector<GridDecl> grids;
  std::vector<ColumnRef> reads, exchange;
  Residency where = Residency::cpu;
  Demand demand;
  bool resumable = false;
};
struct WorldInfo {
  uint32_t threads, held;
  uint64_t host_budget, device_budget, disk_budget;
  const gpu::Limits *limits = nullptr;
  std::shared_ptr<gpu::Device> device{};
  bool host_timeline = false;
  float pose_h = 0;
  float collider_h = 0;
  uint32_t event_consumers = 0;
  gpu::Session *session = nullptr;
  uint64_t device_scratch = 0; // available after all persistent plans are charged
};
inline WorldInfo defaults(WorldInfo info) {
  if (!info.host_budget) info.host_budget = 16ull << 30;
  if (!info.disk_budget) info.disk_budget = 16ull << 30;
  return info;
}
struct StepResult { enum Kind { ok, overflow, refine } kind = ok; Demand need; };
using HostField = std::function<void(std::string_view, const float *, size_t, float *)>;
struct DeviceContext {
  gpu::Step step;
  const Motion *motion;
  const Colliders *colliders;
  const Sweep *sweep;
  std::function<void()> flush; // world submits, resolves control/status and recycles staging
  std::function<void()> discard;
  uint32_t swept_tiles = 0;
  std::function<void(const std::string&, uint32_t)> reserve_grid;
  bool sample = false;
};
struct Context {
  const Intent &intent;
  const WorldInfo &info;
  const Ledger &ledger;
  const Generation *previous;
  Generation &next;
  const Tables &inputs;
  const HostField &host_field;
  const Read &read;
  uint64_t remaining;
  std::function<void(Table &, uint32_t)> grow;
  std::function<void(Grid &, uint32_t)> grow_grid;
  uint32_t subdivisions = 1; // absolute subdivisions of this tick
  DeviceContext *gpu = nullptr;
  uint64_t charged = 0; // active module's retained storage included in remaining's calculation
  Vec3 gravity = intent.gravity; // effective acceleration after world sampling
  void account(uint64_t retained);
};
class Module {
 public:
  virtual ~Module() = default;
  virtual Declaration declare(const Intent &, const WorldInfo &) const = 0;
  enum class Readback { feedback, full };
  virtual void readback(DeviceContext &, Generation &, Readback = Readback::full) {}
  // Private device state with a layout distinct from published cell fields.
  virtual void checkpoint_device(Checkpoint &, DeviceContext &, Generation &) {}
  virtual void rehydrate(DeviceContext &, Generation &) {}
  // Device scratch is shared by serial GPU modules. Drop cached work
  // buffers before another module borrows the same budget.
  virtual void release_scratch() {}
  // A prediction lets the world queue the sweep and its consumer
  // together. The consumer must be replayable without swept bounds.
  virtual uint32_t predict_subdivisions() const { return 0; }
  virtual void warm(gpu::Device &) {}
  virtual void admit(const Intent &) {}
  virtual void init(Context &) = 0;
  // Complete coupled velocity updates after all consumers of the
  // predicted trajectory have finished, before publication and checkpoint.
  virtual void finish_interval(Generation &) {}
  virtual StepResult step(Context &, const Tick &) = 0;
  virtual uint64_t retained() const { return 0; }
  virtual bool host_sampled() const { return false; }
  virtual std::map<std::string,double> metrics(uint64_t) const { return {}; }
  // Additive physical quantities can be signed, unlike peak diagnostics.
  virtual std::map<std::string,double> totals(uint64_t) const { return {}; }
  virtual std::string diagnostics() const { return "{}"; }
  // Shared traversal keeps read/write ordering identical. The restore
  // context supplies the admitted input tracks for topology reconstruction.
  virtual void checkpoint(Checkpoint &, Context *restore) = 0;
};

struct Callbacks {
  Read read;
  HostField host_field;
  std::function<bool(const Generation &)> sample;
  std::function<bool(std::string_view)> progress;
};
class World {
 public:
  explicit World(WorldInfo);
  ~World();
  World &operator=(World &&) noexcept;
  void use_session(gpu::Session *);
  void prepare_export(std::string_view module);
  void budget_output(uint64_t bytes);
  using Usage = std::map<std::string,uint32_t>;
  using TakeIndex = std::function<std::string(int64_t)>;
  void load(Intent, Usage = {}, std::vector<std::unique_ptr<Module>> downstream = {}, TakeIndex = {});
  const gpu::Views &published() const;
  gpu::Value ready() const;
  bool advance(int64_t to_tick, const Callbacks &); // false on cancellation
  uint64_t lease(uint64_t generation);
  bool has_leases() const;
  void release(uint64_t lease, uint64_t wait);
  bool host_sampled() const;
  std::map<std::string,double> metrics() const;
  std::string diagnostics() const;
  std::string save(const Write &) const;
  void restore(std::string_view, const Read &);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace physika::world
