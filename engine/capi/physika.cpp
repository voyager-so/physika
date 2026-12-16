// SPDX-License-Identifier: MIT OR Apache-2.0
#include "cli.h"
#include "world/module.h"
#include <algorithm>
#include <utility>

using namespace physika::core;
namespace world = physika::world;

struct vs_world {
  explicit vs_world(world::WorldInfo info)
      : engine(info), budget(info.host_budget), disk_budget(info.disk_budget) {}
  world::World engine;
  uint64_t budget, disk_budget, written = 0;
  vsim::Catalog catalog;
  std::string error, checkpoint, saved_pack;
  uint64_t saved_bytes = 0;
  int64_t last = -1;
  bool busy = false, sampling = false;
  std::optional<bool> writing;
};

namespace {
thread_local std::string open_error;

// Even failure to allocate or serialize the diagnostic must stay inside C++.
constexpr char exhausted[] = R"({"ok":false,"code":"world.memory","module":"world","target":"","path":"","message":"Allocation failed","fix":"Reduce scene size or increase memory","estimate":{"bytes":0}})";
constexpr char internal[] = R"({"ok":false,"code":"world.internal","module":"world","target":"","path":"","message":"Unexpected engine exception","fix":"Check engine and callbacks","estimate":{"bytes":0}})";

int category(const Error &e) {
  const auto &s = e.code;
  if (s == "world.not_resumable" || s == "world.unsupported") return VS_UNSUPPORTED;
  if (s == "world.generation" || s.find("lease") != std::string::npos) return VS_LEASE;
  if (s == "smoke.particles" || s == "bake.events" || s.find("budget") != std::string::npos || s.find("memory") != std::string::npos ||
      s.find("disk") != std::string::npos) return VS_BUDGET;
  if (s == "abi.read" || s == "abi.write" || s == "abi.host_field" || s == "vsim.io") return VS_IO;
  return VS_INVALID;
}

void diagnostic(vs_world *w, vs_error *err, const Error &e) noexcept {
  if (!err) return;
  try {
    auto &text = w ? w->error : open_error;
    text = vsim::error_json(e);
    *err = {category(e), text.c_str()};
  } catch (...) {
    *err = {VS_INTERNAL, internal};
  }
}

template<class F>
int guard(vs_world *w, vs_error *err, F call) noexcept {
  if (err) *err = {};
  try {
    return call();
  } catch (const Error &e) {
    diagnostic(w, err, e);
  } catch (const std::bad_alloc &) {
    if (err) *err = {VS_BUDGET, exhausted};
  } catch (...) {
    if (err) *err = {VS_INTERNAL, internal};
  }
  return VS_ERROR;
}

struct ScopedFlag {
  bool &flag;
  explicit ScopedFlag(bool &f) : flag(f) { flag = true; }
  ~ScopedFlag() { flag = false; }
};

template<class F>
int exclusive(vs_world *w, vs_error *err, F call) {
  return guard(w, err, [&] {
    if (!w || w->busy)
      throw Error("abi.world", "Missing world or reentrant call", "Call on an idle open world");
    ScopedFlag busy(w->busy);
    return call();
  });
}

vs_ref reference(const Block &b) {
  vs_ref ref{{}, b.bytes, b.pack.c_str(), b.offset};
  std::copy(b.hash.begin(), b.hash.end(), ref.hash);
  return ref;
}

Read reader(vs_read_chunk read, void *ctx) {
  return [=](const Block &b, void *dst) {
    auto ref = reference(b);
    if (!read || read(ctx, &ref, dst))
      throw Error("abi.read", "Cannot read input block", "Supply a full block reader", b.pack, hex(b.hash));
  };
}

Write writer(vs_write_chunk write, void *ctx) {
  if (!write) return {};
  return [=](const Block &b, const void *src) {
    auto ref = reference(b);
    if (write(ctx, &ref, src))
      throw Error("abi.write", "Cannot write output block", "Check the output store", b.pack, hex(b.hash));
  };
}

bool publish(vs_world &w, const Generation &g, const vs_callbacks &cb) {
  if (!cb.sample && !cb.write) return true;
  Write output;
  if (cb.write) {
    output = [&, sink = writer(cb.write, cb.ctx)](const Block &block, const void *src) {
      if (block.bytes > w.disk_budget - w.written)
        throw Error("world.disk", "Take exceeds disk budget", "Increase disk budget or reduce tick count",
                    block.pack, {}, w.written + std::min(block.bytes, UINT64_MAX - w.written));
      sink(block, src);
      w.written += block.bytes;
    };
  }
  auto index = vsim::index(g, w.catalog, output);
  if (!cb.sample) return true;
  std::vector<vs_column> views;
  auto append = [&](const std::string &name, const Table &table) {
    const auto &columns = table.schema().columns;
    for (size_t i = 0; i < columns.size(); ++i) {
      const auto &c = columns[i];
      if (c.roles & PUBLISHED)
        views.push_back({name.c_str(), c.name.c_str(), uint32_t(c.type), c.lanes, table.count(),
                         table.data(i), nullptr, 0, 0});
    }
  };
  for (const auto &[name, table] : g.tables) append(name, table);
  for (const auto &[name, grid] : g.grids) {
    append(name, grid.keys);
    append(name, grid.neighbours);
    append(name, grid.lookup);
    append(name, grid.values);
  }
  std::vector<const char *> warnings;
  for (auto &s : g.warnings) warnings.push_back(s.c_str());
  const vs_sample sample{g.tick.k, g.tick.time.str().c_str(), g.serial, views.data(), views.size(),
                         index.json.c_str(), index.pack_bytes, warnings.data(), warnings.size()};
  ScopedFlag sampling(w.sampling);
  return cb.sample(cb.ctx, &sample) == 0;
}
} // namespace

extern "C" vs_world *vs_open(const vs_open_info *info, vs_world_info *out, vs_error *err) {
  if (out) *out = {};
  vs_world *result = nullptr;
  guard(nullptr, err, [&] {
    if (!info || info->abi != VS_ABI || !info->threads || info->threads > 256)
      throw Error("abi.open", "Invalid world options", "Use ABI 2 and 1 to 256 threads");
    if (info->device)
      throw Error("world.unsupported", "GPU device unavailable", "Pass a null device for CPU simulation");
    result = new vs_world(world::defaults({info->threads, info->held, info->host_budget,
                                           info->device_budget, info->disk_budget}));
    return VS_OK;
  });
  return result;
}

extern "C" int vs_load(vs_world *w, const char *manifest, size_t m, const char *scene, size_t n,
                       const vs_usage *usage, size_t count, vs_read_chunk read, void *ctx, vs_error *err) {
  return exclusive(w, err, [&] {
    if (!manifest || !scene || (!usage && count) || w->last >= 0)
      throw Error("abi.load", "Invalid input or already loaded", "Provide manifest and scene to a new world");
    for (size_t i = 0; i < count; ++i)
      if (usage[i].flags)
        throw Error("world.unsupported", "GPU usage unavailable", "Use CPU columns with zero usage flags");
    vsim::Catalog catalog;
    auto intent = vsim::load({manifest, m}, {scene, n}, reader(read, ctx), w->budget, &catalog);
    auto last = intent.clock.last();
    w->engine.load(std::move(intent));
    w->catalog = std::move(catalog);
    w->last = last;
    return VS_OK;
  });
}

extern "C" int vs_advance(vs_world *w, int64_t to, const vs_callbacks *callbacks, vs_error *err) {
  return exclusive(w, err, [&] {
    if (to < 0 || to > w->last)
      throw Error("abi.tick", "Tick outside loaded clock", "Load a scene and request a tick in range");
    const vs_callbacks cb = callbacks ? *callbacks : vs_callbacks{};
    if (w->writing && *w->writing != bool(cb.write))
      throw Error("abi.sink", "Output mode changed", "Keep one output store across advances");
    world::Callbacks bridge;
    bridge.read = reader(cb.read, cb.ctx);
    bridge.host_field = [&](std::string_view request, const float *xyz, size_t n, float *out) {
      if (!cb.host_field || cb.host_field(cb.ctx, std::string(request).c_str(), xyz, n, out))
        throw Error("abi.host_field", "Host field sampling failed", "Provide four floats per position");
    };
    if (cb.progress) bridge.progress = [&](std::string_view json) {
      return cb.progress(cb.ctx, std::string(json).c_str()) == 0;
    };
    bridge.sample = [&](const Generation &g) {
      w->writing = bool(cb.write);
      return publish(*w, g, cb);
    };
    return w->engine.advance(to, bridge) ? VS_OK : VS_CANCELLED;
  });
}

extern "C" int vs_lease(vs_world *w, uint64_t generation, uint64_t *lease, vs_error *err) {
  return guard(w, err, [&] {
    if (!w || !lease || (w->busy && !w->sampling))
      throw Error("abi.lease", "Invalid lease request", "Pass a world and lease destination during sample");
    *lease = w->engine.lease(generation);
    return VS_OK;
  });
}

extern "C" void vs_release(vs_world *w, uint64_t lease, uint64_t wait) {
  if (w && (!w->busy || w->sampling))
    guard(w, nullptr, [&] { w->engine.release(lease, wait); return VS_OK; });
}

extern "C" int vs_save(vs_world *w, vs_write_chunk write, void *ctx, const char **index, vs_error *err) {
  if (index) *index = nullptr;
  return exclusive(w, err, [&] {
    if (!write || !index) throw Error("abi.save", "Missing writer or index", "Supply both destinations");
    auto sink = writer(write, ctx);
    uint64_t used = w->written, bytes = 0;
    std::string pack;
    w->checkpoint = w->engine.save([&](const Block &block, const void *src) {
      if (pack.empty()) {
        pack = block.pack;
        if (pack == w->saved_pack) used -= w->saved_bytes;
      }
      if (block.bytes > w->disk_budget - used - bytes)
        throw Error("world.disk", "Checkpoint exceeds disk budget", "Increase disk budget");
      sink(block, src);
      bytes += block.bytes;
    });
    w->written = used + bytes;
    w->saved_pack = std::move(pack);
    w->saved_bytes = bytes;
    *index = w->checkpoint.c_str();
    return VS_OK;
  });
}

extern "C" int vs_restore(vs_world *w, const char *index, size_t n, vs_read_chunk read, void *ctx, vs_error *err) {
  return exclusive(w, err, [&] {
    if (!index && n) throw Error("abi.index", "Missing index", "Provide checkpoint JSON");
    w->engine.restore({index ? index : "", n}, reader(read, ctx));
    return VS_OK;
  });
}

extern "C" void vs_close(vs_world *w) {
  if (w && !w->busy) delete w;
}

void physika::cli::copy_prefix(vs_world &w, const std::filesystem::path &source,
                              const std::filesystem::path &dest, int64_t tick) {
  namespace fs = std::filesystem;
  w.catalog = vsim::prefix(source, tick);
  for (int64_t k = 0; k <= tick; ++k) {
    auto name = std::to_string(k);
    if (name.size() < 6) name.insert(0, 6-name.size(), '0');
    auto pack = fs::path("packs") / (name+".pack");
    auto index = fs::path("ticks") / (name+".json");
    auto bytes = fs::file_size(source / pack);
    if (bytes > w.disk_budget - w.written)
      throw Error("world.disk", "Prefix exceeds disk budget", "Increase disk budget");
    w.written += bytes;
    fs::copy_file(source / pack, dest / pack);
    fs::copy_file(source / index, dest / index);
  }
}

bool physika::cli::host_sampled(const vs_world &w) { return w.engine.host_sampled(); }

void physika::cli::retire_checkpoint(vs_world &w, uint64_t bytes) {
  if (bytes > w.written - w.saved_bytes) throw Error("cli.pack", "Checkpoint size changed", "Check take storage");
  w.written -= bytes;
}

int64_t physika::cli::last_tick(const vs_world &w) { return w.last; }

std::string physika::cli::diagnostics(const vs_world &w) { return w.engine.diagnostics(); }
