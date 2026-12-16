// SPDX-License-Identifier: MIT OR Apache-2.0
#include "runtime.h"
#include "core/checkpoint.h"
#include "solvers/rigid/setup.h"
#include <algorithm>
#include <cstring>
#include <set>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#ifdef __linux__
#include <cstdio>
#include <unistd.h>
#endif

namespace physika::world {
[[noreturn]] static void reject(std::string code, std::string why) {
  throw Error("world." + code, why, "Check world settings and input declarations.");
}
[[noreturn]] void no_resume() {
  throw Error("world.not_resumable", "Rigid state cannot be checkpointed.", "Rebake from tick zero.");
}

std::vector<size_t> schedule(const std::vector<Declaration> &modules) {
  std::map<std::string, size_t> owner;
  std::set<std::pair<std::string, std::string>> published;
  for (size_t i = 0; i < modules.size(); ++i) {
    const auto &d = modules[i];
    auto claim = [&](const std::string &name) {
      if (!owner.emplace(name, i).second)
        reject("writers", "Multiple writers for " + name);
    };
    for (auto &t : d.owns) {
      claim(t.name);
      for (auto &c : t.columns)
        if (c.roles & PUBLISHED)
          published.emplace(t.name, c.name);
    }
    for (auto &g : d.grids) {
      claim(g.name);
      for (auto &f : g.fields)
        if (f.column.roles & PUBLISHED)
          published.emplace(g.name, f.column.name);
    }
  }
  std::vector<size_t> order;
  std::vector<int> state(modules.size());
  std::string path;
  std::function<void(size_t)> visit = [&](size_t i) {
    if (state[i] == 2)
      return;
    auto &d = modules[i];
    auto length = path.size();
    if (length)
      path += " -> ";
    path += !d.owns.empty()    ? d.owns.front().name
            : !d.grids.empty() ? d.grids.front().name
                               : std::to_string(i);
    if (state[i])
      reject("cycle", path);
    state[i] = 1;
    for (auto &r : d.reads) {
      if (!published.count({r.table, r.name}))
        reject("missing_input", r.table + "." + r.name);
      visit(owner.at(r.table));
    }
    path.resize(length);
    state[i] = 2;
    order.push_back(i);
  };
  for (size_t i = 0; i < modules.size(); ++i)
    visit(i);
  return order;
}

static uint64_t stride(const TableDecl &t) {
  uint64_t n = 0;
  for (auto &c : t.columns)
    n += c.stride();
  return n;
}
static uint64_t stride(const GridDecl &g) {
  uint64_t n = 36 + 32; // key, neighbours and up to four lookup rows
  for (auto &f : g.fields)
    n += 512 * f.column.stride();
  return n;
}
Tables streamed_inputs(const Intent &scene, size_t &cursor, int64_t tick, const Read &read, uint64_t &available) {
  Tables inputs;
  while (cursor < scene.tracks.size() && scene.tracks[cursor].tick <= tick) {
    auto &tr = scene.tracks[cursor++];
    if (tr.tick != tick || !streamed(tr.table)) continue;
    auto table = vsim::sample(tr, scene.schemas.at(tr.table), read, available);
    auto bytes = stride(table.schema()) * table.capacity();
    if (bytes > available) reject("memory", "Insufficient memory for sampled inputs.");
    available -= bytes;
    if (!inputs.emplace(tr.table, std::move(table)).second)
      reject("track", "Multiple samples per transition in " + tr.table);
  }
  return inputs;
}

// Reconcile retained storage both at module boundaries and before reserving
// output tables. A step may release the previous trajectory before growing
// knots, then allocate a different trajectory before publishing its events.
void Context::account(uint64_t retained) {
  if (retained > remaining + charged)
    reject("memory", "Insufficient memory for module state.");
  remaining = remaining + charged - retained;
  charged = retained;
}

void execute(Module &module, const Declaration &decl, Context &ctx) {
  auto &out = ctx.next;
  const auto births = out.births.size(), dense = out.dense.size(), warnings = out.warnings.size();
  auto knot = out.knot_h;
  const auto initial_steps = ctx.subdivisions;
  bool refined = false;
  for (;;) {
    auto result = module.step(ctx, out.tick);
    ctx.account(module.retained());
    if (result.kind == StepResult::ok) {
      // Refinements are private to the requesting module.
      if (refined)
        ctx.subdivisions = initial_steps;
      return;
    }
    // A module may append metadata. Preserve upstream records on retry.
    out.births.resize(births);
    out.dense.resize(dense);
    out.warnings.resize(warnings);
    out.knot_h = knot;
    for (auto &t : decl.owns)
      out.tables.at(t.name).resize(0);
    for (auto &g : decl.grids)
      out.grids.at(g.name).resize(0);
    if (result.kind == StepResult::refine) {
      if (ctx.subdivisions > UINT32_MAX / 2)
        reject("refinement", "Substep count exceeds the clock range.");
      refined = true;
      ctx.subdivisions *= 2;
    }
    auto &requests = result.need.rows;
    bool grew = false;
    auto reserve = [&](bool apply) {
      if (result.need.host > ctx.remaining) return false;
      uint64_t available = ctx.remaining - result.need.host;
      for (auto &[name, n] : requests) {
        auto grow = [&](auto &buffer, auto &schema, auto &resize) {
          if (n <= schema.capacity)
            return true;
          grew = true;
          if (apply) {
            resize(buffer, n);
            return true;
          }
          auto bytes = stride(schema);
          if (bytes && n > available / bytes)
            return false;
          available -= bytes * (n - schema.capacity);
          return true;
        };
        auto named = [&](const auto &s) { return s.name == name; };
        if (std::any_of(decl.owns.begin(), decl.owns.end(), named)) {
          auto &t = out.tables.at(name);
          if (!grow(t, t.schema(), ctx.grow))
            return false;
        } else if (std::any_of(decl.grids.begin(), decl.grids.end(), named)) {
          auto &g = out.grids.at(name);
          if (!grow(g, g.schema, ctx.grow_grid))
            return false;
        } else
          reject("overflow", "Cannot grow another module's output.");
      }
      return true;
    };
    auto exact = requests;
    for (auto &[name, n] : requests) {
      auto t = out.tables.find(name);
      auto g = out.grids.find(name);
      uint32_t cap = t != out.tables.end()  ? t->second.capacity()
                     : g != out.grids.end() ? g->second.schema.capacity
                                            : 0;
      auto limit = g == out.grids.end() ? UINT32_MAX : UINT32_MAX / 512;
      if (n > cap && cap <= limit / 2)
        n = std::max(n, cap * 2);
    }
    if (!reserve(false)) {
      requests = std::move(exact);
      if (!reserve(false))
        reject("memory", "Insufficient space to grow module outputs.");
    }
    if (!grew && result.kind == StepResult::overflow)
      reject("overflow", "Module failed to supply increased capacity.");
    reserve(true);
  }
}

// Jolt allocates virtual arenas before the first step. A process limit
// can be tighter than the host budget, even when resident memory is low.
static uint64_t available_address_space() {
#ifndef _WIN32
  rlimit limit{};
  if (!getrlimit(RLIMIT_AS, &limit) && limit.rlim_cur != RLIM_INFINITY) {
    uint64_t available = limit.rlim_cur;
#ifdef __linux__
    if (auto *file = std::fopen("/proc/self/statm", "r")) {
      unsigned long long pages = 0;
      int read = std::fscanf(file, "%llu", &pages);
      std::fclose(file);
      long size = sysconf(_SC_PAGESIZE);
      if (read == 1 && size > 0)
        available -= std::min<uint64_t>(available, pages * size);
    }
#endif
    return available;
  }
#endif
  return UINT64_MAX;
}
struct World::Impl {
  WorldInfo info;
  std::optional<Intent> scene;
  Ledger ledger;
  std::vector<std::unique_ptr<Module>> modules;
  std::vector<Declaration> declarations;
  std::vector<Generation> slots;
  Generation *current = nullptr, *sampling = nullptr;
  std::map<uint64_t, Generation *> held;
  uint64_t token = 0, used = 0;
  size_t cursor = 0;
  bool advancing = false, failed = false;
  explicit Impl(WorldInfo options) : info(defaults(options)) {
    if (!info.threads || info.threads > 256)
      reject("threads", "Expected 1 to 256 threads.");
    if (info.device_budget)
      reject("unsupported", "This build supports CPU only.");
  }
  void charge(uint64_t bytes, uint64_t n = 1) {
    if (n && bytes > (info.host_budget - used) / n)
      throw Error("world.memory", "Host memory budget exceeded.",
                  "Increase host budget or reduce scene size.", {}, {},
                  n && bytes > (UINT64_MAX - used) / n ? UINT64_MAX : used + bytes * n);
    used += bytes * n;
  }
  void admit(Intent input) {
    scene.emplace(std::move(input));
    add_modules(modules, *scene);
    std::vector<Declaration> ds;
    for (auto &m : modules)
      ds.push_back(m->declare(*scene, info));
    auto order = schedule(ds);
    auto pending = std::move(modules);
    modules.clear();
    uint64_t count = 2ull + info.held;

    for (auto &[name, t] : scene->initial)
      charge(stride(t.schema()), t.capacity());
    for (auto &[key, b] : scene->assets.all())
      charge(b.size());
    auto resident = used;
    charge(sizeof(Generation), count);
    uint64_t disk = info.disk_budget;
    for (auto i : order) {
      modules.push_back(std::move(pending[i]));
      auto &d = ds[i];
      if (d.where != Residency::cpu || d.demand.device)
        reject("unsupported", "GPU module in CPU world.");
      charge(d.demand.host);
      if (d.demand.disk > disk)
        reject("disk", "Insufficient disk budget.");
      disk -= d.demand.disk;
      for (auto &t : d.owns)
        charge(stride(t) * t.capacity, count);
      for (auto &g : d.grids)
        charge(stride(g) * g.capacity, count);
    }
    if (used - resident > available_address_space())
      throw Error("world.memory", "Insufficient process address space.",
                  "Raise the address-space limit or reduce scene size.", {}, {}, used);
    for (auto &m : modules)
      m->admit(*scene);
    // Host identity and setup metadata have been resolved to solver order.
    // The published objects table and the ledger retain the persistent ids.
    decltype(scene->objects){}.swap(scene->objects);
    decltype(scene->slots){}.swap(scene->slots);
    decltype(scene->prototypes){}.swap(scene->prototypes);
    // Allocate the final array once. resize instantiates relocation, which
    // MSVC attempts by copy for maps even when their values own buffers.
    slots = std::vector<Generation>(count);
    for (auto &s : slots)
      for (auto &d : ds) {
        for (auto &t : d.owns)
          s.tables.try_emplace(t.name, t);
        for (auto &g : d.grids)
          s.grids.try_emplace(g.name, g);
      }
    // Project once before constructing Jolt so the input buffers can retire.
    for (auto &[name, t] : scene->initial) {
      used -= stride(t.schema()) * t.capacity();
      auto target = slots.front().tables.find(name);
      if (target == slots.front().tables.end())
        continue;
      auto &dst = target->second;
      dst.resize(t.count());
      size_t i = 0;
      for (auto &column : dst.schema().columns) {
        auto j = t.index(column.name);
        if (t.schema().columns[j].stride() != column.stride())
          reject("schema", name);
        if (t.count())
          std::memcpy(dst.data(i), t.data(j), column.stride() * t.count());
        ++i;
      }
    }
    scene->initial.clear();
    // Scene identities predate simulation. Module init can now allocate
    // from the next sequence, and only new births enter the tick delta.
    ledger.commit(scene->lineage);
    decltype(scene->lineage){}.swap(scene->lineage);
    for (auto i : order)
      declarations.push_back(std::move(ds[i]));
  }
  Generation &available() {
    for (auto &s : slots)
      if (&s != current && std::none_of(held.begin(), held.end(), [&](auto &p) { return p.second == &s; }))
        return s;
    reject("lease_limit", "No free generation.");
  }
  void grow(Table &t, uint32_t n) {
    if (n <= t.capacity())
      return;
    auto old = stride(t.schema()) * t.capacity();
    charge(stride(t.schema()), n);
    t.reserve(n);
    used -= old;
  }
  void grow(Grid &g, uint32_t n) {
    if (n <= g.schema.capacity)
      return;
    auto old = stride(g.schema) * g.schema.capacity;
    charge(stride(g.schema), n);
    g.reserve(n);
    used -= old;
  }
  bool advance(int64_t target, const Callbacks &cb) {
    if (!scene || failed || advancing)
      reject("state", "World unavailable.");
    int64_t k = current ? current->tick.k : -1;
    if (target < k || target < 0 || target > scene->clock.last())
      reject("tick", "Invalid advance target.");
    advancing = true;
    struct Reset {
      Impl &w;
      ~Reset() {
        w.advancing = false;
        w.sampling = nullptr;
      }
    } reset{*this};
    while (k < target) {
      ++k;
      if (cb.progress && !cb.progress("{\"tick\":" + std::to_string(k) + "}"))
        return false;
      auto &next = available();
      next.tick = scene->clock.at(k);
      next.serial = current ? current->serial + 1 : 1;
      next.warnings.clear();
      next.knot_h.reset();
      decltype(next.births){}.swap(next.births);
      next.dense.clear();

      size_t pos = cursor;
      auto available_bytes = info.host_budget - used;
      auto inputs = streamed_inputs(*scene, pos, k, cb.read, available_bytes);
      struct LiveInputs {
        Impl &w;
        uint64_t bytes;
        ~LiveInputs() { w.used -= bytes; }
      } live{*this, info.host_budget - used - available_bytes};
      used += live.bytes;
      Module *active = nullptr;
      Context ctx{*scene,
                  info,
                  ledger,
                  current,
                  next,
                  inputs,
                  cb.host_field,
                  cb.read,
                  info.host_budget - used,
                  [&](Table &t, uint32_t n) {
                    ctx.account(active->retained());
                    used = info.host_budget - ctx.remaining;
                    grow(t, n);
                    ctx.remaining = info.host_budget - used;
                  },
                  [&](Grid &g, uint32_t n) {
                    ctx.account(active->retained());
                    used = info.host_budget - ctx.remaining;
                    grow(g, n);
                    ctx.remaining = info.host_budget - used;
                  }};
      ctx.subdivisions = scene->substeps;
      // Once Jolt has moved, a failed tick cannot be re-entered. Downstream
      // overflow retries stay local to the requesting module.
      failed = true;
      for (size_t i = 0; i < modules.size(); ++i) {
        active = modules[i].get();
        ctx.charged = active->retained();
        if (!k) {
          active->init(ctx);
          ctx.account(active->retained());
        } else {
          execute(*active, declarations[i], ctx);
        }
        used = info.host_budget - ctx.remaining;
      }
      charge(sizeof(LineageSpan), next.births.size());
      ledger.commit(next.births);
      cursor = pos;
      current = &next;
      sampling = current;
      bool proceed = !cb.sample || cb.sample(next);
      sampling = nullptr;
      failed = false;
      if (!proceed)
        return false;
    }
    return true;
  }
};

World::World(WorldInfo i) : impl_(std::make_unique<Impl>(i)) {}
World::~World() = default;
void World::load(Intent input) {
  if (impl_->scene)
    reject("state", "World already loaded.");
  auto candidate = std::make_unique<Impl>(impl_->info);
  candidate->admit(std::move(input));
  impl_ = std::move(candidate);
}
bool World::advance(int64_t target, const Callbacks &cb) {
  try {
    return impl_->advance(target, cb);
  } catch (const BudgetError &e) {
    throw Error(e.code, e.what(), "Reduce the emitter count or simulation resolution.", {}, {}, e.bytes);
  } catch (const Error &) {
    throw;
  } catch (const std::runtime_error &e) {
    throw Error("rigid.invalid", e.what(), "Check the rigid inputs and simulation scale.");
  }
}
uint64_t World::lease(uint64_t serial) {
  auto &w = *impl_;
  if (!w.sampling || serial != w.sampling->serial)
    reject("generation", "Lease during the sample callback.");
  if (w.held.size() >= w.info.held)
    reject("lease_limit", "Release an existing lease.");
  w.held.emplace(++w.token, w.sampling);
  return w.token;
}
void World::release(uint64_t token, uint64_t wait) {
  if (wait)
    reject("unsupported", "CPU releases require zero wait.");
  if (!impl_->held.erase(token))
    reject("lease", "Unknown lease.");
}
bool World::host_sampled() const {
  return std::any_of(impl_->modules.begin(), impl_->modules.end(), [](auto &m) { return m->host_sampled(); });
}
std::string World::diagnostics() const {
  return impl_->modules.empty() ? "{}" : impl_->modules.front()->diagnostics();
}
// Authored spans are already admitted at load. Save dynamic spans including
// settled chips so their IDs are never reused by a later emission.
static void lineage(Checkpoint &io, const Intent &scene, Ledger &ledger, int64_t tick) {
  std::vector<LineageSpan> births;
  for (auto &[stream, name] : scene.streams.names) {
    auto &spans = ledger.spans(stream);
    auto first = std::upper_bound(spans.begin(), spans.end(), int64_t(0),
                                  [](int64_t t, auto &span) { return t < span.tick; });
    size_t n = spans.end() - first;
    io(n);
    if (io.reading()) {
      io.admit(n, sizeof(LineageSpan), sizeof(LineageSpan));
      births.reserve(births.size() + n);
      for (size_t i = 0; i < n; ++i) {
        LineageSpan span;
        io(span);
        io.require(core::stream(span.first) == stream && span.tick > 0 && span.tick <= tick);
        births.push_back(span);
      }
    } else if (n) {
      io.write(&*first, n*sizeof(LineageSpan));
    }
  }
  if (io.reading()) ledger.commit(births);
}
// Persist the STATE projection plus the sampled break force carried by links.
static void columns(Checkpoint &io, Generation &g, const std::function<void(Table &, uint32_t)> &grow = {}) {
  for (auto &[name, t] : g.tables) {
    size_t i = 0;
    bool first = true;
    for (auto &c : t.schema().columns) {
      if ((c.roles & STATE) || (name == "links" && c.name == "break_force")) {
        // Output tables marked as state can grow after tick zero.
        if (first) {
          uint32_t rows = t.count();
          io(rows);
          if (io.reading()) {
            grow(t, rows);
            t.resize(rows);
          }
          first = false;
        }
        auto n = t.count() * c.stride();
        if (io.reading()) io.read(t.data(i), n);
        else io.write(t.data(i), n);
      }
      ++i;
    }
  }
}
std::string World::save(const Write &write) const {
  auto &w = *impl_;
  if (!w.current || w.failed || w.advancing || !write) reject("state", "Save requires a committed tick and writer.");
  for (auto &d : w.declarations) if (!d.resumable) no_resume();
  return vsim::checkpoint(*w.scene, w.current->tick.k, write, w.info.host_budget - w.used,
                          [&](Checkpoint &io) {
    columns(io, *w.current);
    lineage(io, *w.scene, w.ledger, w.current->tick.k);
    for (auto &m : w.modules) m->checkpoint(io, nullptr);
  });
}
void World::restore(std::string_view index, const Read &read) {
  auto &w = *impl_;
  if (!w.scene || w.current || w.failed || w.advancing) reject("state", "Restore into a freshly loaded world.");
  for (auto &d : w.declarations) if (!d.resumable) no_resume();
  auto saved = vsim::snapshot(*w.scene, index, read, w.info.host_budget - w.used);
  w.charge(block_size);
  Callbacks cb{read};
  w.advance(0, cb);
  w.failed = true;
  auto &g = *w.current;
  g.tick = w.scene->clock.at(saved.tick);
  g.serial = uint64_t(saved.tick) + 1;
  while (w.cursor < w.scene->tracks.size() && w.scene->tracks[w.cursor].tick <= saved.tick) ++w.cursor;
  auto &io = saved.state;
  columns(io, g, [&](Table &t, uint32_t n) {
    auto previous = w.used;
    w.grow(t, n);
    io.admit(w.used - previous, 0, 1);
  });
  lineage(io, *w.scene, w.ledger, g.tick.k);
  Tables empty;
  Context ctx{*w.scene, w.info, w.ledger, nullptr, g, empty, cb.host_field, read,
              w.info.host_budget - w.used, {}, {}};
  for (auto &m : w.modules) m->checkpoint(io, &ctx);
  io.finish();
  w.used -= block_size;
  for (auto &m : w.modules) w.charge(m->retained());
  for (auto &[stream, name] : w.scene->streams.names) {
    auto &spans = w.ledger.spans(stream);
    auto first = std::upper_bound(spans.begin(), spans.end(), int64_t(0),
                                  [](int64_t t, auto &span) { return t < span.tick; });
    w.charge(sizeof(LineageSpan), spans.end() - first);
  }
  w.failed = false;
}
} // namespace physika::world
