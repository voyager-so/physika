// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/vsim.h"
#include "core/checkpoint.h"

namespace physika::world {
using namespace physika::core;
enum class Residency { cpu, gpu };
struct Demand {
  uint64_t host = 0, device = 0, disk = 0, tiles = 0, particles = 0, pairs = 0;
  std::map<std::string, uint32_t> rows;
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
struct WorldInfo { uint32_t threads, held; uint64_t host_budget, device_budget, disk_budget; };
inline WorldInfo defaults(WorldInfo info) {
  if (!info.host_budget) info.host_budget = 16ull << 30;
  if (!info.disk_budget) info.disk_budget = 16ull << 30;
  return info;
}
struct StepResult { enum Kind { ok, overflow, refine } kind = ok; Demand need; };
using HostField = std::function<void(std::string_view, const float *, size_t, float *)>;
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
  uint64_t charged = 0; // active module's retained storage included in remaining's calculation
  void account(uint64_t retained);
};
class Module {
 public:
  virtual ~Module() = default;
  virtual Declaration declare(const Intent &, const WorldInfo &) const = 0;
  virtual void admit(const Intent &) {}
  virtual void init(Context &) = 0;
  virtual StepResult step(Context &, const Tick &) = 0;
  virtual uint64_t retained() const { return 0; }
  virtual bool host_sampled() const { return false; }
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
  void load(Intent);
  bool advance(int64_t to_tick, const Callbacks &); // false on cancellation
  uint64_t lease(uint64_t generation);
  void release(uint64_t lease, uint64_t wait);
  bool host_sampled() const;
  std::string diagnostics() const;
  std::string save(const Write &) const;
  void restore(std::string_view, const Read &);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace physika::world
