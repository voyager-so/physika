// SPDX-License-Identifier: MIT OR Apache-2.0
#include "runtime.h"
#include "storage.h"
#include "solvers/smoke/module.h"
#include "solvers/liquid/module.h"
#include "core/checkpoint.h"
#include "core/names.h"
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

void execute(Module &module, const Declaration &decl, Context &ctx,
             std::function<void()> validate_motion) {
  auto &out = ctx.next;
  const auto births = out.births.size(), dense = out.dense.size(), warnings = out.warnings.size();
  auto knot = out.knot_h;
  auto initial_steps = ctx.subdivisions;
  bool refined = false;
  for (;;) {
    auto result = module.step(ctx, out.tick);
    ctx.account(module.retained());
    bool retry_motion = false;
    if (validate_motion) {
      validate_motion();
      validate_motion = {};
      retry_motion = ctx.subdivisions != initial_steps;
      initial_steps = ctx.subdivisions;
      if (retry_motion) module.release_scratch();
    }
    if (!retry_motion && result.kind == StepResult::ok) {
      // Refinements are private to the requesting module.
      if (refined)
        ctx.subdivisions = initial_steps;
      return;
    }
    if (ctx.gpu) ctx.gpu->discard();
    // A module may append metadata. Preserve upstream records on retry.
    out.births.resize(births);
    out.dense.resize(dense);
    out.warnings.resize(warnings);
    out.knot_h = knot;
    for (auto &t : decl.owns)
      out.tables.at(t.name).resize(0);
    for (auto &g : decl.grids)
      out.grids.at(g.name).resize(0);
    if (retry_motion) continue;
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
namespace {
struct Replay final : Module {
  World::TakeIndex index;
  explicit Replay(World::TakeIndex fn):index(std::move(fn)) {}
  Declaration declare(const Intent &in,const WorldInfo &) const override {
    Declaration d;
    for (auto name:{"objects","materials","pieces","links","events","event_sites","knots",
                   "impact.births","impact.vertices","impact.faces","impact.poses","impact.motion"}) {
      if (!in.schemas.count(name)) continue;
      TableDecl t{name,{}};
      for (auto &c:in.schemas.at(name).columns) if (c.roles & PUBLISHED) t.columns.push_back(c);
      if (in.initial.count(name)) t.capacity=in.initial.at(name).count();
      d.owns.push_back(std::move(t));
    }
    return d;
  }
  void init(Context &ctx) override {
    vsim::replay(index(ctx.next.tick.k),ctx.intent,ctx.next,declare(ctx.intent,ctx.info).owns,ctx.read,ctx.grow);
  }
  StepResult step(Context &ctx,const Tick &) override { init(ctx); return {}; }
  void checkpoint(Checkpoint &,Context *) override { no_resume(); }
};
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
  Module *scratch_owner = nullptr;
  std::unique_ptr<Storage> storage;
  uint64_t device_bytes = 0, budget = 0;
  std::map<Generation *, gpu::Value> deferred;
  gpu::Views committed, published;
  gpu::Value ready = 0;
  std::set<std::string> device_columns;
  std::vector<ColumnRef> copies;
  std::unique_ptr<PoseRing> ring;
  gpu::Chunks pose_uploads;
  ColliderDemand walls{};
  std::unique_ptr<Colliders> colliders;
  std::set<Hash> shape_assets;
  std::vector<Solid> solids;
  std::map<Id,Hash> shard_shapes;
  uint64_t shard_bytes=0, shard_budget=0;
  uint32_t shard_capacity=0;
  std::set<Hash> transient;
  Hash retain_shard(Bytes bytes) {
    auto h=hash({bytes.data(),bytes.size()});
    if (!scene->assets.all().count(h)) {
      transient.insert(h);
      scene->assets.insert(std::move(bytes));
    }
    return h;
  }
  void retire_shards(const Generation &g,const gpu::Views &views) {
    if (shard_shapes.empty()) return;
    auto &poses=g.tables.at("impact.poses");
    std::set<Id> live;
    std::set<Hash> used;
    for (uint32_t i=0;i<poses.count();++i) {
      auto id=poses.get<Id>("id")[i];
      if (!live.insert(id).second || !shard_shapes.count(id))
        reject("colliders","Unknown or repeated live shard");
      used.insert(shard_shapes.at(id));
    }
    if (live.size()==shard_shapes.size()) return;
    for (auto it=shard_shapes.begin();it!=shard_shapes.end();) {
      if (live.count(it->first)) { ++it; continue; }
      shard_bytes-=scene->assets.at(it->second).size;
      it=shard_shapes.erase(it);
    }
    rebuild_shards(views);
    for (auto it=transient.begin();it!=transient.end();) {
      if (used.count(*it)) { ++it; continue; }
      scene->assets.erase(*it);
      it=transient.erase(it);
    }
  }
  void bind_shards(const Generation &g, const gpu::Views &views) {
    if (!shard_capacity) return;
    auto &births=g.tables.at("impact.births");
    if (!births.count()) return;
    auto &points=g.tables.at("impact.vertices"), &faces=g.tables.at("impact.faces");
    auto indices=faces.get<uint32_t>("vertices",3);
    auto xyz=points.get<float>("P",3);
    uint64_t v=0,f=0;
    for (uint32_t i=0;i<births.count();++i) {
      auto id=births.get<Id>("id")[i];
      auto nv=births.get<uint32_t>("points")[i],nf=births.get<uint32_t>("faces")[i];
      if (!nv || !nf || v+nv>points.count() || f+nf>faces.count() ||
          40+36ull*nf>shard_budget) reject("colliders","Invalid shard geometry");
      Shape shape{"MESH"};
      shape.data.reserve(9ull*nf);
      for (uint64_t j=3*f;j<3*(f+nf);++j) {
        if (indices[j]>=nv) reject("colliders","Invalid shard triangle");
        auto p=xyz+3*(v+indices[j]);
        shape.data.insert(shape.data.end(),p,p+3);
      }
      auto bytes=encode_shape(shape);
      auto h=hash({bytes.data(),bytes.size()});
      if (auto it=shard_shapes.find(id);it!=shard_shapes.end()) {
        if (it->second!=h) reject("colliders","Shard shape changed on retry");
      } else {
        if (shard_shapes.size()>=shard_capacity || bytes.size()>shard_budget-shard_bytes)
          reject("capacity","Shard geometry exceeds admitted capacity");
        shard_bytes+=bytes.size();
        retain_shard(std::move(bytes));
        shard_shapes.emplace(id,h);
      }
      f+=nf; v+=nv;
    }
    if (f!=faces.count() || v!=points.count()) reject("colliders","Unused shard geometry");
    rebuild_shards(views);
  }
  void rebuild_shards(const gpu::Views &views) {
    auto list=solids;
    for (auto &[id,h]:shard_shapes) list.push_back({id,h,{1,1,1},0});
    auto service=world::colliders(scene->assets,list,walls,*info.limits);
    for (auto &a:service->plan()) if (views.at(a.name).capacity<a.capacity)
      reject("capacity","Shard collider exceeds "+a.name);
    colliders=std::move(service);
    baked=false;
  }
  void checkpoint_shards(Checkpoint &io,Generation &g) {
    if (!shard_capacity) return;
    auto &poses=g.tables.at("impact.poses");
    uint32_t n=poses.count();
    io(n);
    Checkpoint::require(n<=shard_capacity);
    if (io.reading()) { grow(poses,n); poses.resize(n); }
    for (auto &c:poses.schema().columns) {
      auto data=poses.data(poses.index(c.name));
      if (!n) continue;
      if (io.reading()) io.read(data,n*c.stride());
      else io.write(data,n*c.stride());
    }
    uint32_t count=shard_shapes.size();
    io(count);
    Checkpoint::require(count<=shard_capacity);
    if (io.reading()) {
      for (uint32_t i=0;i<count;++i) {
        Id id; uint64_t size;
        io(id); io(size);
        Checkpoint::require(size<=shard_budget-shard_bytes);
        Bytes data(size);
        io.read(data.data(),size);
        shard_bytes+=size;
        Checkpoint::require(shard_shapes.emplace(id,retain_shard(std::move(data))).second);
      }
      if (count) rebuild_shards(committed);
    } else {
      for (auto &[id,h]:shard_shapes) {
        auto bytes=scene->assets.at(h);
        io.write(&id,sizeof(id));
        uint64_t size=bytes.size;
        io(size);
        io.write(bytes.data,size);
      }
    }
  }
  std::map<Id,Hash> deforming;
  bool baked = false;
  std::optional<Poses> start, end;
  Generation *pending = nullptr;
  size_t resume_module = 0;
  uint32_t resume_steps = 1;
  Vec3 resume_gravity{};
  // Checkpoints carry canonical active rows only. The directory, scratch
  // fields and pose ring are derived again on the destination device.
  void checkpoint_grids(Checkpoint &io) {
    if (!storage) return;
    auto &g = *current;
    auto &dev = *info.device;
    dev.wait(ready);
    checkpoint_shards(io,g);
    io.match(deforming.size());
    for (auto &[id,shape]:deforming) {
      io.match(id);
      io(shape);
    }
    if (io.reading()) {
      if (ring) {
        ring->retire(start->tick, ready);
        start = ring->seed(g, dev.executor());
        ready = std::max(ready, start->ready);
      }
      committed = storage->views(uint32_t(&g-slots.data()),g.serial);
      for (auto &key : device_columns) published.at(key) = committed.at(key);
    }
    gpu::Chunks chunks;
    gpu::View empty{};
    Uploads uploads(committed.count("world/upload") ? committed.at("world/upload") : empty);
    DeviceContext ctx{{committed,committed,chunks,[&](auto &dst,auto bytes) {
      uploads.copy(chunks,dst,bytes);
    }},nullptr,nullptr,nullptr};
    ctx.flush = [&] {
      if (chunks.empty()) return;
      auto r=dev.executor().run(chunks,ready,0,[](auto){return true;});
      ready=r.signal;
      dev.wait(ready);
      dev.executor().collect();
      chunks.clear();
      uploads.reset();
    };
    if (io.reading()) {
      for (auto &[id,shape]:deforming) {
        auto bytes=scene->assets.at(shape);
        auto &dst=committed.at("deform/"+std::to_string(id));
        Checkpoint::require(bytes.size==40+12*dst.capacity);
        ctx.step.upload(dst,{static_cast<const std::byte*>(bytes.data)+40,bytes.size-40});
      }
      for (auto &c : copies) {
        auto &t = g.tables.at(c.table);
        auto col = t.index(c.name);
        ctx.step.upload(committed.at(c.table+"/"+c.name),{t.data(col),t.count()*t.schema().columns[col].stride()});
      }
      ctx.flush();
    }
    for (size_t i=0;i<modules.size();++i) {
      auto &d=declarations[i];
      if (d.where!=Residency::gpu) continue;
      if (!io.reading()) modules[i]->readback(ctx,g);
      for (auto &decl:d.grids) {
        auto &grid=g.grids.at(decl.name);
        io.match(hash({decl.name.data(),decl.name.size()}));
        io.match(decl.fields.size());
        for (auto &f:decl.fields) {
          auto &c=f.column;
          io.match(hash({c.name.data(),c.name.size()}));
          io.match(c.type); io.match(c.lanes); io.match(c.roles); io.match(f.kind);
        }
        uint32_t n=grid.keys.count();
        float h=decl.h;
        io(h);
        io(n);
        Checkpoint::require(h==decl.h && n<=decl.capacity);
        if (io.reading()) {
          auto previous = used;
          grow(grid, n);
          io.admit(used - previous, 0, 1);
          storage->reserve(committed, decl.name, n, device_bytes, budget);
          info.device_scratch = budget - device_bytes;
          for (auto &key : device_columns) published.at(key) = committed.at(key);
          grid.resize(n);
        }
        auto transfer=[&](void *data,size_t bytes) {
          if (!bytes) return;
          if (io.reading()) io.read(data,bytes);
          else io.write(data,bytes);
        };
        transfer(grid.keys.data(0),12ull*n);
        if (io.reading()) grid.rebuild();
        for (auto &f:decl.fields) if (f.column.roles & STATE)
          transfer(grid.values.data(grid.values.index(f.column.name)),512ull*n*f.column.stride());
      }
      modules[i]->checkpoint_device(io,ctx,g);
      if (io.reading()) modules[i]->rehydrate(ctx,g);
      ctx.flush();
    }
  }
  ~Impl() {
    if (!info.device) return;
    try {
      info.device->wait(ready);
      for (auto &fence : deferred) info.device->wait_host(fence.second);
    } catch (...) { /* Destructors cannot propagate a lost device through C. */ }
  }
  explicit Impl(WorldInfo options) : info(defaults(options)) {
    if (!info.threads || info.threads > 256)
      reject("threads", "Expected 1 to 256 threads.");
    if (info.device) info.limits = &info.device->limits();
  }
  void charge(uint64_t bytes, uint64_t n = 1) {
    if (n && bytes > (info.host_budget - used) / n)
      throw Error("world.memory", "Host memory budget exceeded.",
                  "Increase host budget or reduce scene size.", {}, {},
                  n && bytes > (UINT64_MAX - used) / n ? UINT64_MAX : used + bytes * n);
    used += bytes * n;
  }
  // Consumed by the live load. A failed transaction must not retain
  // a possibly lost device for a later retry.
  std::shared_ptr<gpu::Device> prepared_liquid;
  // A completed probe may have found no device. Keep the caller's native
  // device and its timeline intact until the load transaction succeeds.
  std::optional<std::shared_ptr<gpu::Device>> gas_device;
  static bool supports_gas(const gpu::Device &device) {
    auto &caps = device.limits();
    return gpu::supports_smoke(caps.bindings, caps.binding_bytes) && !caps.software;
  }
  std::shared_ptr<gpu::Device> open_gas_device() {
    if (!gas_device) {
      auto device = info.device;
      try {
        if (!device) device = gpu::acquire(info.session);
        if (!supports_gas(*device)) device.reset();
      } catch (const Error &e) {
        if (e.module != "gpu") throw;
      }
      gas_device = std::move(device);
    }
    return *gas_device;
  }
  void admit(Intent input, Usage usage, std::vector<std::unique_ptr<Module>> downstream, TakeIndex take, bool skip_gas) {
    scene.emplace(std::move(input));
    if (take) modules.push_back(std::make_unique<Replay>(std::move(take)));
    else if (downstream.empty() || scene->initial.count("pieces")) add_modules(modules, *scene, skip_gas);
    for (auto &m : downstream) modules.push_back(std::move(m));
    std::vector<Declaration> ds;
    for (auto &m : modules)
      ds.push_back(m->declare(*scene, info));
    for (auto &d:ds) if (d.where==Residency::gpu) for (auto &r:d.reads)
      if (r.table=="events" && r.name=="rigid.emit") info.event_consumers++;
    // Only device-resident simulation state depends on the GPU. A renderer
    // borrowing CPU output pages must not change a CPU checkpoint's key.
    if (info.limits && std::any_of(ds.begin(), ds.end(), [](const Declaration &d) {
          return d.where == Residency::gpu;
        })) {
      std::string key = hex(scene->initial_key);
      for (auto text : {&info.limits->device, &info.limits->driver, &info.limits->identity})
        key += hex(hash({text->data(), text->size()}));
      scene->initial_key = hash({key.data(), key.size()});
    }
    auto order = schedule(ds);
    std::stable_partition(order.begin(), order.end(), [&](size_t i) { return ds[i].where == Residency::cpu; });
    for (auto &d : ds) if (d.where == Residency::cpu)
      for (auto &r : d.reads) for (auto &producer : ds) if (producer.where == Residency::gpu) {
        for (auto &t : producer.owns) if (t.name == r.table) reject("coupling","GPU to CPU feedback");
        for (auto &g : producer.grids) if (g.name == r.table) reject("coupling","GPU to CPU feedback");
      }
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
    gpu::Plan plan;
    PoseDemand poses{};
    uint64_t staging = 0;
    budget = info.limits ? info.limits->budget : 0;
    if (info.device_budget) budget = std::min(budget, info.device_budget);
    auto device_charge = [&](uint64_t bytes) {
      if (bytes > budget - device_bytes)
        throw Error("world.device_budget","Device budget exceeded","Reduce grid capacity or held generations",
                    {},{},device_bytes+std::min(bytes,UINT64_MAX-device_bytes));
      device_bytes += bytes;
    };
    auto stage = [&](uint64_t bytes) {
      if (bytes > UINT64_MAX - 3 - staging) reject("memory","Upload capacity overflow");
      staging += (bytes+3)&~3ull;
    };
    if (info.device) {
      auto cost = info.device->overhead();
      charge(cost.host);
      device_charge(cost.device);
    }
    for (auto i : order) {
      modules.push_back(std::move(pending[i]));
      auto &d = ds[i];
      if (d.where == Residency::gpu) {
        if (!info.device) reject("unsupported", "GPU module requires a device.");
        device_charge(d.demand.device);
        stage(d.demand.uploads);
        for (auto a : d.demand.arrays) {
          if (a.roles & PUBLISHED) {
            device_columns.insert(a.name);
            auto it = usage.find(a.name);
            if (it != usage.end()) { a.usage |= it->second; usage.erase(it); }
          }
          plan.push_back(std::move(a));
        }
        auto w = d.demand.colliders;
        if (w.h > 0) {
          walls.h = walls.h ? std::min(walls.h,w.h) : w.h;
          walls.local_tiles = std::max(walls.local_tiles,w.local_tiles);
          walls.swept_tiles = std::max(walls.swept_tiles,w.swept_tiles);
          walls.pairs = std::max(walls.pairs,w.pairs);
          walls.thermal_surfaces = std::max(walls.thermal_surfaces,w.thermal_surfaces);
          walls.points = std::max(walls.points,w.points);
          walls.deformation_vertices = std::max(walls.deformation_vertices,w.deformation_vertices);
          walls.deformation_samples = std::max(walls.deformation_samples,w.deformation_samples);
        }
        auto p = d.demand.poses;
        if (p.h > 0) {
          poses.h = poses.h ? std::min(poses.h,p.h) : p.h;
          poses.pieces = std::max(poses.pieces,p.pieces);
          poses.knots = std::max(poses.knots,p.knots);
          poses.events = std::max(poses.events,p.events);
          poses.sites = std::max(poses.sites,p.sites);
        }
      } else {
        if (d.demand.device || !d.demand.arrays.empty()) reject("unsupported","CPU module declared device storage");
        for (auto &t : d.owns) for (auto &c : t.columns) {
          auto key = t.name + "/" + c.name;
          auto it = usage.find(key);
          if (it == usage.end() || !(c.roles & PUBLISHED) || !t.capacity) continue;
          plan.push_back({key,t.capacity,uint32_t(c.stride()),PUBLISHED,gpu::Memory::device,
                          uint32_t(VS_STORAGE | it->second)});
          stage(t.capacity*c.stride());
          device_columns.insert(key);
          copies.push_back({t.name,c.name});
          usage.erase(it);
        }
      }
      charge(d.demand.host);
      if (d.demand.disk > disk)
        reject("disk", "Insufficient disk budget.");
      disk -= d.demand.disk;
      for (auto &t : d.owns)
        charge(stride(t) * t.capacity, count);
      for (auto &g : d.grids)
        charge(stride(g) * std::min(g.initial, g.capacity), count);
    }
    if (!usage.empty()) reject("unsupported","Unknown or unbounded device column " + usage.begin()->first);
    if (walls.h) {
      info.collider_h = walls.h;
      if (!poses.h || poses.h > walls.h) reject("poses","Insufficient collider pose resolution");
      auto &pieces = scene->initial.at("pieces");
      auto ids = pieces.get<Id>("id");
      auto proto = pieces.get<uint32_t>("proto"), order = pieces.get<uint32_t>("rigid.order");
      auto scales = pieces.get<float>("scale",3);

      auto animated = std::any_of(scene->tracks.begin(),scene->tracks.end(),
                                  [](auto &t) { return t.table=="rigid.deform"; });
      uint64_t vertices = 0;
      std::function<void(Hash,unsigned)> collect = [&](Hash hash,unsigned depth) {
        if (depth>63) reject("colliders","Nested shape exceeds depth limit");
        if (!shape_assets.insert(hash).second) return;
        auto bytes = scene->assets.at(hash);
        auto shape = decode_shape(bytes);
        for (auto &c : shape.children) collect(c.shape,depth+1);
        if (shape.kind=="MESH") {
          plan.push_back({"assets/"+hex(hash),bytes.size,1});
          stage(bytes.size);
        }
      };
      // A flow with no enabled interval still must not become an obstacle.
      std::set<std::string> flowKeys;
      for (auto &record : scene->records)
        if (!record.flows.empty()) flowKeys.insert(record.targets.begin(),record.targets.end());
      std::set<Id> emitters;
      for (auto &obj : scene->objects)
        if (flowKeys.count(obj.key)) emitters.insert(obj.piece);
      for (uint32_t i=0;i<pieces.count();++i) {
        if (order[i]==absent) continue;
        auto hash = scene->prototypes.at(proto[i]).collision;
        collect(hash,0);
        if (animated && !pieces.get<uint8_t>("rigid.active")[i]) {
          auto shape = decode_shape(scene->assets.at(hash));
          if (shape.kind=="MESH") {
            auto count = shape.data.size()/3;
            vertices += count;
            if (vertices>UINT32_MAX/2) reject("colliders","Deformation samples exceed address range");
            deforming.emplace(ids[i],hash);
            plan.push_back({"deform/"+std::to_string(ids[i]),count,12,STATE});
            stage(count*12);
          }
        }
        auto s = scales+3ull*i;
        solids.push_back({ids[i],hash,{s[0],s[1],s[2]},0,emitters.count(ids[i])!=0});
      }
      walls.deformation_vertices = std::max(walls.deformation_vertices,uint32_t(2*vertices));
      walls.deformation_samples = std::max(walls.deformation_samples,uint32_t(2*deforming.size()));
      // A take must publish exactly the columns in its authored manifest.
      if (scene->initial.count("impact.sources")) {
        auto motion = scene->schemas.find("impact.motion");
        for (auto name : {"id", "frac", "P", "orient"}) {
          auto expected = column(name, PUBLISHED);
          if (motion == scene->schemas.end() ||
              std::none_of(motion->second.columns.begin(), motion->second.columns.end(),
                           [&](const ColumnDecl &c) {
                             return c.name == name && c.type == expected.type &&
                                    c.lanes == expected.lanes && (c.roles & PUBLISHED);
                           }))
            throw Error("world.poses", "Missing published shard trajectories",
                        "Re-export the impact scene and rebake its take with the current writer.");
        }
      }
      colliders = world::colliders(scene->assets,solids,walls,*info.limits);
      auto arrays = colliders->plan();
      if (scene->initial.count("impact.sources")) {
        shard_capacity=65536u;
        // New shards share one geometry binding with authored solids.
        // Reserve only its usable tail, independent of fluid field paging.
        auto range = std::min<uint64_t>(UINT32_MAX, info.limits->binding_bytes);
        auto geometry = std::find_if(arrays.begin(), arrays.end(),
                                     [](auto &a) { return a.name == "colliders/geometry"; });
        auto available = range - geometry->capacity * geometry->stride;
        shard_budget = std::min<uint64_t>(uint64_t(walls.local_tiles) * 4096, available & ~3ull);
        if (!shard_budget || poses.pieces>UINT32_MAX-shard_capacity)
          reject("capacity","Impact mesh or pose binding too large");
        poses.pieces+=shard_capacity;
        uint64_t samples=uint64_t(poses.pieces)*(scene->substeps+1)+poses.knots;
        if (samples>UINT32_MAX) reject("capacity","Too many shard motion samples");
        poses.knots=uint32_t(samples);
        charge(80,samples);
        charge(2*shard_budget+256ull*poses.pieces);
        stage(shard_budget+512ull*shard_capacity+32ull*1024*1024);
        plan.push_back({"world/shards",shard_budget,1});
        for (auto &a:arrays) {
          if (a.name=="colliders/emitters" && walls.thermal_surfaces) a.capacity+=shard_capacity;
          if (a.name=="colliders/bodies" || a.name=="colliders/frames") a.capacity+=shard_capacity;
          if (a.name=="colliders/geometry") a.capacity+=shard_budget/12;
          if (a.name=="colliders/scan") a.capacity+=2ull*shard_capacity;
          if (a.name=="colliders/bounds") {
            uint64_t n=1;
            while (n<a.capacity/2+shard_capacity) n*=2;
            a.capacity=2*n;
          }
          if (layout(a,*info.limits,info.held).pages>1) reject("capacity","Impact binding too large");
        }
      }
      plan.insert(plan.end(),arrays.begin(),arrays.end());
      auto cost = colliders->uploads(0);
      stage(cost.bake);
      stage(cost.prepare);
      uint64_t faces = 0;
      for (auto &d : ds) if (d.demand.colliders.h>0)
        for (auto &g : d.grids) faces=std::max(faces,colliders->uploads(g.capacity).faces);
      stage(faces);
      plan.push_back({"world/status",4,4,SCRATCH,gpu::Memory::readback});
    }
    if (poses.h) {
      info.pose_h = poses.h;
      charge(sizeof(uint32_t),uint64_t(poses.pieces)+poses.knots);
      auto arrays = pose_plan(poses,2,*info.limits);
      plan.insert(plan.end(),arrays.begin(),arrays.end());
    }
    if (staging) plan.push_back({"world/upload",staging/4,4,SCRATCH,gpu::Memory::upload});
    if (!plan.empty()) {
      if (!info.device) reject("unsupported","Device output requires an open GPU");
      auto cost = estimate(*info.device,plan,info.held);
      charge(cost.host);
      device_charge(cost.device);
    }
    info.device_scratch = budget - device_bytes;
    if (used - resident > available_address_space())
      throw Error("world.memory", "Insufficient process address space.",
                  "Raise the address-space limit or reduce scene size.", {}, {}, used);
    if (!plan.empty()) {
      storage = std::make_unique<Storage>(*info.device,plan,info.held);
      if (poses.h) ring = pose_ring(poses,2,*info.device,storage->views(0,0));
    }
    if (info.device) {
      // Let a module batch shared service kernels with its own pipelines.
      for (auto &m : modules) m->warm(*info.device);
      // Emitter-only gas queries points but never samples wall faces.
      // Liquid always batches faces itself, even with an empty tank.
      if (colliders) {
        if (shard_capacity || std::any_of(solids.begin(), solids.end(), [](auto &s) { return !s.emitter; }))
          colliders->warm(*info.device);
        else
          info.device->warm(Colliders::kernel());
      }
    }
    for (auto &m : modules) m->admit(*scene);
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
        for (auto g : d.grids) {
          g.capacity = std::min(g.initial, g.capacity);
          s.grids.try_emplace(g.name, g);
        }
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
    if (pending) return *pending;
    Generation *waiting = nullptr;
    for (auto &s : slots)
      if (&s != current && std::none_of(held.begin(), held.end(), [&](auto &p) { return p.second == &s; })) {
        if (!deferred.count(&s)) return s;
        if (!waiting || deferred.at(&s) < deferred.at(waiting)) waiting = &s;
      }
    if (waiting) return *waiting;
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
      if (!pending) {
        next.tick = scene->clock.at(k);
        next.serial = current ? current->serial + 1 : 1;
        next.warnings.clear();
        next.knot_h.reset();
        decltype(next.births){}.swap(next.births);
        next.dense.clear();
      }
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
      gpu::Views tentative;
      gpu::Chunks chunks;
      gpu::View empty{};
      if (storage) {
        info.device->wait(ready); // staging may still be in use by the preceding tick
        info.device->executor().collect();
        tentative = storage->views(uint32_t(&next-slots.data()),next.serial);
      }
      Uploads uploads(tentative.count("world/upload") ? tentative.at("world/upload") : empty);
      DeviceContext device_ctx{{committed,tentative,chunks,[&](auto &dst,auto bytes) {
        // Substeps can outnumber the admitted staging ring. Retire only
        // when the next upload would overwrite data still in use.
        if (bytes.size > uploads.remaining()) device_ctx.flush();
        uploads.copy(chunks,dst,bytes);
      }},nullptr,nullptr,nullptr};
      auto progress = [&](gpu::Progress p) {
        return !cb.progress || cb.progress("{\"tick\":"+std::to_string(k)+",\"submitted\":"+
                                          std::to_string(p.submitted)+"}");
      };
      struct Cancelled {};
      device_ctx.sample = bool(cb.sample);
      device_ctx.reserve_grid = [&](const std::string &grid, uint32_t n) {
        storage->reserve(tentative, grid, n, device_bytes, budget);
        info.device_scratch = budget - device_bytes;
      };
      device_ctx.discard = [&] { chunks.clear(); uploads.reset(); };
      device_ctx.flush = [&] {
        // Keep the copies until the first consumer completes, even across cancellation.
        chunks.insert(chunks.begin(),pose_uploads.begin(),pose_uploads.end());
        if (chunks.empty()) return;
        auto fence = deferred.find(&next);
        auto r = info.device->executor().run(chunks,ready,fence==deferred.end()?0:fence->second,progress);
        ready = r.signal;
        if (fence != deferred.end()) deferred.erase(fence);
        info.device->wait(ready);
        info.device->executor().collect();
        device_ctx.discard();
        if (r.cancelled) throw Cancelled{};
        pose_uploads.clear();
      };
      size_t births = next.births.size(), dense = next.dense.size(), warnings = next.warnings.size();
      auto knot_h = next.knot_h;
      auto cancel = [&] {
        next.births.resize(births);
        next.dense.resize(dense);
        next.warnings.resize(warnings);
        next.knot_h = knot_h;
        for (size_t i=resume_module;i<declarations.size();++i) {
          for (auto &t : declarations[i].owns) next.tables.at(t.name).resize(0);
          for (auto &g : declarations[i].grids) next.grids.at(g.name).resize(0);
        }
        pending = &next;
        failed = false;
        return false;
      };
      if (pending) {
        ctx.subdivisions = resume_steps;
        ctx.gravity = resume_gravity;
      }
      auto shapes = deforming;
      if (!shapes.empty() && inputs.count("rigid.deform")) {
        auto &t = inputs.at("rigid.deform");
        for (uint32_t r=0;r<t.count();++r) {
          auto id=t.get<Id>("id")[r];
          if (!shapes.count(id)) reject("colliders","Unknown deforming mesh");
          auto &hash=shapes.at(id);
          std::memcpy(hash.data(),t.get<uint32_t>("shape",4)+4ull*r,hash.size());
        }
      }
      std::vector<Deformation> samples;
      bool staged=false;
      std::optional<Motion> motion;
      std::optional<Sweep> sweep;
      try {
      for (size_t i = resume_module; i < modules.size(); ++i) {
        auto &decl = declarations[i];
        std::function<void()> validate_motion;
        if (decl.where == Residency::gpu) {
          if (scratch_owner && scratch_owner != modules[i].get())
            scratch_owner->release_scratch();
          scratch_owner = modules[i].get();
          if (ring && !end) {
            bind_shards(next,tentative);
            end = ring->publish(next,info.device->executor(),progress,&pose_uploads);
            if (!end) return cancel();
            ready = std::max(ready,end->ready);
          }
          if (!staged && !shapes.empty()) {
            for (auto &[id,hash] : shapes) {
              auto key="deform/"+std::to_string(id);
              auto &view=tentative.at(key);
              auto bytes=scene->assets.at(hash);
              // Rigid has validated the packed triangle soup and unchanged vertex count.
              if (bytes.size!=40+12*view.capacity) reject("colliders","Changed mesh topology");
              device_ctx.step.upload(view,{static_cast<const std::byte *>(bytes.data)+40,bytes.size-40});
              if (start) {
                samples.push_back({id,0,committed.at(key)});
                samples.push_back({id,1,view});
              }
            }
            device_ctx.flush();
            staged=true;
          }
          // Initial marker placement needs the published solid poses
          // before any interval exists. Both endpoints are the same.
          if (end && (start || !k)) {
            motion.emplace(Motion{start ? *start : *end,*end,k ? next.tick.dt.seconds() : 0.f,samples});
            // Preparation can sample a static pose at initialization,
            // but consumers have no motion interval until tick one.
            device_ctx.motion = start ? &*motion : nullptr;
          }
          if (colliders && !baked) {
            gpu::Views assets;
            for (auto hash : shape_assets) {
              auto it = tentative.find("assets/"+hex(hash));
              if (it==tentative.end()) continue;
              device_ctx.step.upload(it->second,scene->assets.at(hash));
              assets.emplace(hex(hash),it->second);
            }
            uint64_t offset=0;
            for (auto &[id,h]:shard_shapes) {
              if (assets.count(hex(h))) continue;
              auto bytes=scene->assets.at(h);
              auto page=tentative.at("world/shards").pages.at(0);
              page.offset+=offset;
              page.bytes=bytes.size;
              gpu::View view{{page},bytes.size,1,uint32_t(bytes.size)};
              device_ctx.step.upload(view,bytes);
              assets.emplace(hex(h),view);
              offset+=bytes.size;
            }
            colliders->bake(device_ctx.step,assets);
            device_ctx.flush();
            baked = true;
          }
          if (colliders && motion && !sweep) {
            sweep = colliders->prepare(device_ctx.step,*motion);
            auto &status = tentative.at("world/status");
            auto a = status.pages[0], b = a;
            a.bytes = 12; b.offset += 12; b.bytes = 4;
            chunks.push_back({"world.status",1,{gpu::Barrier{},gpu::Copy{sweep->required,a},
                              gpu::Copy{sweep->subdivisions,b}}});
            auto validate = [&,mapped=status.mapped[0]] {
              device_ctx.flush();
              auto p = static_cast<uint32_t *>(mapped);
              if (p[0]>walls.local_tiles || (walls.swept_tiles && p[1]>walls.swept_tiles) ||
                  (walls.pairs && p[2]>walls.pairs))
                reject("capacity","Collider demand exceeds plan: "+std::to_string(p[0])+"/"+
                       std::to_string(p[1])+"/"+std::to_string(p[2]));
              if (!p[3] || p[3]==UINT32_MAX) reject("refinement","Invalid wall motion");
              ctx.subdivisions = p[3];
              device_ctx.swept_tiles = p[1];
            };
            if (auto guess = modules[i]->predict_subdivisions()) {
              ctx.subdivisions = guess;
              validate_motion = validate;
            } else validate();
            device_ctx.sweep = &*sweep;
            device_ctx.colliders = colliders.get();
          }
          ctx.gpu = &device_ctx;
        } else ctx.gpu = nullptr;
        active = modules[i].get();
        ctx.charged = active->retained();
        if (!k) {
          active->init(ctx);
          ctx.account(active->retained());
        } else execute(*active,decl,ctx,std::move(validate_motion));
        used = info.host_budget - ctx.remaining;
        if (ctx.gpu) device_ctx.flush();
        {
          births = next.births.size(); dense = next.dense.size(); warnings = next.warnings.size();
          knot_h = next.knot_h;
          resume_module = i+1;
          resume_steps = ctx.subdivisions;
          resume_gravity = ctx.gravity;
        }

      }
      // Treat the final coupled update as a completed stage as well.
      // Cancellation during readback or uploads may retry this boundary.
      if (k && resume_module==modules.size()) {
        for (auto &module:modules) module->finish_interval(next);
        ++resume_module;
      }
      // A retry can request a host sample after some modules have already finished.
      for (size_t i=0;i<modules.size();++i)
        if (declarations[i].where==Residency::gpu)
          modules[i]->readback(device_ctx,next,cb.sample ? Module::Readback::full : Module::Readback::feedback);
      } catch (const Cancelled &) { return cancel(); }
      for (auto &c : copies) {
        auto &t = next.tables.at(c.table);
        auto index = t.index(c.name);
        uploads.copy(chunks,tentative.at(c.table+"/"+c.name),
                     {t.data(index),t.count()*t.schema().columns[index].stride()});
      }
      if (!chunks.empty()) {
        auto fence = deferred.find(&next);
        auto receipt = info.device->executor().run(chunks,ready,fence==deferred.end()?0:fence->second,progress);
        ready = receipt.signal;
        if (fence != deferred.end()) deferred.erase(fence);
        if (receipt.cancelled) return cancel();
      }
      retire_shards(next,tentative);
      charge(sizeof(LineageSpan), next.births.size());
      if (ring && start) ring->retire(start->tick,ready);
      deforming = std::move(shapes);
      start = std::move(end);
      end.reset();
      pending = nullptr;
      resume_module = 0;
      committed = std::move(tentative);
      published.clear();
      for (auto &key : device_columns) published.emplace(key,committed.at(key));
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
World &World::operator=(World &&) noexcept = default;
const gpu::Views &World::published() const { return impl_->published; }
gpu::Value World::ready() const { return impl_->ready; }
void World::budget_output(uint64_t bytes) {
  if (impl_->scene) reject("state", "World already loaded.");
  impl_->info.disk_budget = bytes;
}
void World::use_session(gpu::Session *session) { impl_->info.session = session; }
void World::prepare_export(std::string_view module) {
  if (module == "liquid") {
    auto device = impl_->info.device ? impl_->info.device : gpu::acquire(impl_->info.session);
    liquid::warm_liquid(*device);
    impl_->prepared_liquid = std::move(device);
  } else if (auto device = impl_->open_gas_device()) smoke::warm_kernels(*device, module == "flows");
}
void World::load(Intent input, Usage usage, std::vector<std::unique_ptr<Module>> downstream, TakeIndex take) {
  if (impl_->scene)
    reject("state", "World already loaded.");
  auto options = impl_->info;
  auto prepared = std::move(impl_->prepared_liquid);
  // Gas has stricter requirements. A rejected gas probe must not replace
  // the native device (and its timeline) used by liquid in a mixed world.
  if (!prepared) prepared = options.device;
  bool skip_gas = false;
  if (!take && std::any_of(input.records.begin(), input.records.end(),
                           [](const Record &r) { return r.kind == "smoke" || r.kind == "fire"; })) {
    if (prepared) options.device = Impl::supports_gas(*prepared) ? prepared : nullptr;
    else options.device = impl_->open_gas_device();
    options.limits = options.device ? &options.device->limits() : nullptr;
    skip_gas = !options.device;
  }
  if (!take && !options.device && std::any_of(input.records.begin(), input.records.end(),
      [](const Record &r) { return r.kind == "liquid"; })) {
    options.device = prepared ? std::move(prepared) : gpu::acquire(options.session);
    options.limits = &options.device->limits();
  }
  if (!options.device && skip_gas && !usage.empty()) reject("unsupported", "Native buffer output requires a usable GPU");
  auto candidate = std::make_unique<Impl>(options);
  candidate->admit(std::move(input),std::move(usage),std::move(downstream),std::move(take),skip_gas);
  impl_ = std::move(candidate);
}
bool World::advance(int64_t target, const Callbacks &cb) {
  try {
    return impl_->advance(target, cb);
  } catch (const BudgetError &e) {
    throw Error(e.code, e.what(), "Reduce the emitter count or simulation resolution.", {}, {}, e.bytes);
  } catch (const Error &) {
    throw;
  } catch (const CollisionError &e) {
    auto target = std::to_string(e.piece);
    throw Error("rigid.invalid", target + ": " + e.what(),
                "Check for zero-area faces or extreme dimensions. Simplify the collision mesh or use a primitive.",
                "pieces", target);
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
bool World::has_leases() const { return !impl_->held.empty(); }
void World::release(uint64_t token, uint64_t wait) {
  auto &w = *impl_;
  if (wait && !w.info.host_timeline) reject("unsupported", "Missing host timeline.");
  auto it = w.held.find(token);
  if (it == w.held.end()) reject("lease", "Unknown lease.");
  if (wait) {
    auto &fence = w.deferred[it->second];
    fence = std::max(fence,wait);
  }
  w.held.erase(it);
}
bool World::host_sampled() const {
  return std::any_of(impl_->modules.begin(), impl_->modules.end(), [](auto &m) { return m->host_sampled(); });
}
std::map<std::string,double> World::metrics() const {
  std::map<std::string,double> values;
  if (!impl_->current) return values;
  for (auto& module : impl_->modules) {
    for (auto& [key,value] : module->metrics(impl_->current->serial))
      values[key] = std::max(values[key],value);
    for (auto& [key,value] : module->totals(impl_->current->serial))
      values[key] += value;
  }
  return values;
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
  if (w.pending) no_resume();
  for (auto &d : w.declarations) if (!d.resumable) no_resume();
  return vsim::checkpoint(*w.scene, w.current->tick.k, write, w.info.host_budget - w.used,
                          [&](Checkpoint &io) {
    columns(io, *w.current);
    w.checkpoint_grids(io);
    lineage(io, *w.scene, w.ledger, w.current->tick.k);
    for (auto &m : w.modules) m->checkpoint(io, nullptr);
  });
}
void World::restore(std::string_view index, const Read &read) {
  auto &w = *impl_;
  if (!w.scene || w.current || w.failed || w.advancing) reject("state", "Restore into a freshly loaded world.");
  if (w.pending) no_resume();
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
  w.checkpoint_grids(io);
  lineage(io, *w.scene, w.ledger, g.tick.k);
  Tables empty;
  Context ctx{*w.scene, w.info, w.ledger, nullptr, g, empty, cb.host_field, read,
              w.info.host_budget - w.used, {}, {}};
  // advance(0) already accounted for the initialized modules. Replace
  // that charge with the restored sizes once deserialization succeeds.
  uint64_t initialized = 0;
  for (auto &m : w.modules) initialized += m->retained();
  for (auto &m : w.modules) m->checkpoint(io, &ctx);
  io.finish();
  w.used -= block_size + initialized;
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
