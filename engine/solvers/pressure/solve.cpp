// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include "pressure_coarse.h"
#include "pressure_cycle.h"
#include "pressure_faces.h"
#include "pressure_graph.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace physika::pressure {
namespace {
using namespace gpu;
using Index = uint32_t;
struct Command {
  Index op, base, count, mode, page_shift = 0;
};

// Temporary allocations live through the world fence, including on
// cancellation. Only the active prefix is allocated. The module reserves the
// upper bound.
struct Scratch {
  Device &device;
  Step &step;
  uint64_t host, gpu_bytes;
  std::vector<std::unique_ptr<Buffer>> buffers;
  uint64_t charged = 0;
  Buffer &make(uint64_t bytes, Memory kind = Memory::device) {
    if (bytes > device.limits().binding_bytes)
      throw core::Error("pressure.capacity",
                        "Pressure buffer exceeds the device binding limit",
                        "Reduce active tiles", {}, {}, bytes);
    Allocation a{std::max<uint64_t>(4, bytes), kind};
    auto cost = device.cost(a);
    charged += cost.device;
    if (cost.host > host || cost.device > gpu_bytes)
      throw core::Error("pressure.capacity",
                        "Pressure scratch exceeds the remaining world budget",
                        "Reduce active tiles", {}, {},
                        std::max(charged, cost.host));
    host -= cost.host;
    gpu_bytes -= cost.device;
    buffers.push_back(device.allocate(a));
    return *buffers.back();
  }
  void copy(Page src, Page dst) {
    src.bytes = dst.bytes = std::min(src.bytes, dst.bytes);
    step.chunks.push_back({"pressure.copy",
                           Index(src.bytes),
                           {Barrier{}, Copy{src, dst}, Barrier{}}});
  }
};
} // namespace

// No borrowed grid views, uploads or command lists survive publication.
struct Workspace {
  std::vector<std::unique_ptr<Buffer>> storage;
  uint64_t bytes = 0;
  bool sealed = false;
  Index fine = 0, tail = 0, iterations = Solver::cycles;
  Page seam{}, shell{};
  Pages bindings, graph;
};

struct Cache {
  Scratch pool;
  const core::DeviceGrid &grid;
  core::Vec3 wind;
  Index fine;
  Page seam{}, shell{};
  Pages bindings, graph;
  Buffer *result = nullptr;
  struct Sample { Buffer *buffer; bool status; };
  std::vector<Sample> measurements;
  std::shared_ptr<Workspace> data;
  Chunks repeated;
  float scale = 0;
  void faces(Index project, Index count, const Pages &bindings, float scale) {
    auto &step = pool.step;
    auto &mac = grid.fields.at("mac");
    Pages fields{{},
                 seam,
                 shell,
                 bindings[5],
                 bindings[24],
                 grid.fields.at("expansion").pages.at(0),
                 grid.fields.at("pressure").pages.at(0)};
    auto carrier = grid.fields.count("carrier") != 0;
    if (project && carrier)
      project = 2;
    for (auto name : {"aperture", "wall", "mac", carrier ? "carrier" : "mac"}) {
      auto &v = grid.fields.at(name);
      if (v.per_page != mac.per_page || fine / 512 > 3ull * v.per_page)
        throw core::Error("pressure.capacity", "Invalid face layout",
                          "Check MAC pages");
      for (unsigned i = 0; i < 3; ++i)
        fields.push_back(v.pages.at(i < v.pages.size() ? i : 0));
    }

    for (Index base = 0; base < count; base += 1u << 21) {
      struct FaceArgs {
        Index fine, per_page, project, base;
        float h, scale, wx, wy, wz;
      };
      FaceArgs a{fine,  mac.per_page, project, base,   grid.h,
                 scale, wind[0],      wind[1], wind[2]};
      auto &buf = pool.make(sizeof(a), Memory::upload);
      std::memcpy(buf.mapped(), &a, sizeof(a));
      fields[0] = buf.view();
      auto size = std::min(count - base, 1u << 21);
      step.chunks.push_back(
          {"pressure.faces",
           size,
           {Barrier{},
            Dispatch{"pressure_faces", {(size + 63) / 64, 1, 1}, fields},
            Barrier{}}});
    }
  }
};
std::vector<gpu::Kernel> Solver::kernels() {
  return {
      {"pressure_faces", embedded::pressure_faces, {64, 1, 1}, 19},
      {"pressure_graph", embedded::pressure_graph, {64, 1, 1}, bindings_count},
      {"pressure_coarse",
       embedded::pressure_coarse,
       {PRESSURE_LANES, 1, 1},
       bindings_count},
      {"pressure_cycle", embedded::pressure_cycle, {64, 1, 1}, bindings_count}};
}
void Solver::solve(Step &step, const core::DeviceGrid &grid, float dt,
                   float rho) {
  Index tiles = Index(grid.directory.keys.capacity);
  if (!tiles)
    return;
  Index fine = tiles * 512, n = fine + 96 * tiles, blocks = (n + 63) / 64;
  auto shift = page_shift(device.limits().binding_bytes);
  bool reuse = bool(cache);
  if (!reuse) {
    cache = std::make_shared<Cache>(Cache{
        {device, step, host_bytes, device_bytes, {}}, grid, ambient, fine});
  }
  auto &c = *cache;
  // Commands borrow their upload buffers until the world fence. Retain
  // both immutable argument sets, including across several queued solves.
  c.result = nullptr;
  float scale = rho * grid.h / dt;
  if (!c.repeated.empty() && c.wind == ambient && c.scale == scale) {
    step.chunks.insert(step.chunks.end(), c.repeated.begin(), c.repeated.end());
    return;
  }
  auto start = step.chunks.size();
  c.wind = ambient;
  c.scale = scale;
  auto &pool = c.pool;
  auto &bindings = c.bindings;
  auto &graph = c.graph;
  auto &aperture = grid.fields.at("aperture");
  bool unchanged = !reuse && workspace && workspace->fine == fine;
  if (!reuse) {
    if (!unchanged) {
      workspace = std::make_shared<Workspace>();
      auto temp = [&](Index count) { return pool.make(4ull * count).view(); };
      bindings.resize(26);
      auto pages = [&](Index first, Index overflow, Index count, Index capacity,
                       Index bytes, Index slots) {
        for (Index i = 0; i < slots; ++i) {
          auto size = std::min(count, capacity);
          bindings[i ? overflow + i - 1 : first] =
              size ? pool.make(uint64_t(size) * bytes).view() : bindings[first];
          count -= size;
        }
        if (count)
          throw core::Error("pressure.capacity",
                            "Pressure graph exceeds address space",
                            "Reduce active tiles");
      };
      pages(1, 13, 2 * fine, 1u << (22 + shift), 24, 4);
      pages(2, 16, 15 * fine, 1u << (24 + shift), 8, 8);
      bindings[3] = temp(64 + 2 * fine);
      bindings[4] = temp(2 * fine);
      bindings[5] = temp(n);
      bindings[6] = temp(n);
      bindings[7] = temp(2 * fine + 1);
      bindings[8] = temp(2 * fine);
      bindings[9] = temp(n);
      bindings[10] = temp(n);
      bindings[11] = temp((n + 1023) / 1024);
      bindings[12] = temp(6);
      bindings[23] = temp(n);
      bindings[24] = temp(n);
      bindings[25] = temp(3 + 2 * blocks);
      c.seam = temp(tiles * 384);
      c.shell = temp(tiles * 96 * 13);
      graph = bindings;
      graph[6] = temp(tiles * 194);
      graph[12] = c.seam;
      graph[24] = c.shell;
      graph[25] = temp(2 * fine);
      auto &w = *workspace;
      w.storage = std::move(pool.buffers);
      w.bytes = pool.charged;
      w.fine = fine;
      w.seam = c.seam;
      w.shell = c.shell;
      w.bindings = bindings;
      w.graph = graph;
    } else {
      auto &w = *workspace;
      if (w.bytes > pool.gpu_bytes)
        throw core::Error("pressure.capacity",
                          "Pressure scratch exceeds the remaining world budget",
                          "Reduce active tiles", {}, {}, w.bytes);
      pool.gpu_bytes -= w.bytes;
      pool.charged = w.bytes;
      c.seam = w.seam;
      c.shell = w.shell;
      bindings = w.bindings;
      graph = w.graph;
    }
    c.data = std::move(workspace);
    graph[5] = grid.directory.keys.pages.at(0);
    for (unsigned k = 0; k < 3; ++k)
      graph[9 + k] = aperture.pages.at(k < aperture.pages.size() ? k : 0);
  }
  auto init = [&](Page dst, std::initializer_list<Index> values,
                  Index start = 0) {
    auto &src = pool.make(values.size() * 4, Memory::upload);
    std::memcpy(src.mapped(), values.begin(), values.size() * 4);
    dst.offset += 4 * start;
    pool.copy(src.view(), dst);
  };
  if (!reuse && !unchanged)
    init(bindings[3], {fine, aperture.per_page, 15 * fine, 0, 1, 1, 1, 0, 0, 0,
                       0, 0, 0, 0, 0, 0, 0, n});
  else
    init(bindings[3], {0, 0, 0, 0}, 5);
  init(bindings[25], {0, fine, 0});
  auto align = device.limits().alignment;
  auto stride = (sizeof(Command) + align - 1) / align * align;
  auto &args = pool.make(stride * (512 + 32 * ((n >> 21) + 1)), Memory::upload);
  uint64_t offset = 0;
  bool building = true, newChunk = true;
  auto launch = [&](Command cmd) {
    for (Index done = 0; done < cmd.count;) {
      auto a = cmd;
      a.page_shift = shift;
      a.base += done;
      a.count = std::min(cmd.count - done, 1u << 21);
      auto p = args.view();
      if (offset + sizeof(a) > p.bytes)
        throw core::Error("pressure.commands", "Command storage exhausted",
                          "Reduce tile count");
      std::memcpy(static_cast<char *>(args.mapped()) + offset, &a, sizeof(a));
      p.offset += offset;
      p.bytes = sizeof(a);
      offset += stride;
      auto &fields = building ? graph : bindings;
      fields[0] = p;
      Index groups = (a.count + 63) / 64;
      if (!building && a.op == 4)
        groups = a.count;
      if (newChunk || step.chunks.back().commands.size() >= 256 ||
          step.chunks.back().units + a.count > (1u << 23)) {
        step.chunks.push_back(
            {building ? "pressure.graph" : "pressure.cycle", 0, {}});
        newChunk = false;
      }
      auto &chunk = step.chunks.back();
      chunk.units += std::max(64u, a.count);
      chunk.commands.push_back(
          Dispatch{building     ? "pressure_graph"
                   : a.op == 18 ? "pressure_coarse"
                                : "pressure_cycle",
                   {std::min(groups, 32768u), (groups + 32767) / 32768, 1},
                   fields});
      chunk.commands.push_back(Barrier{});
      done += a.count;
    }
  };
  auto width = [&](Index l) {
    return std::min(1u << 21, std::max(64u, n >> std::min(2 * l, 24u)));
  };
  if (!unchanged) {
    if (!reuse) {
      launch({0, 0, 194 * tiles, 0});
      launch({1, 0, tiles, 0});
    } else
      launch({0, 2 * tiles, 192 * tiles, 0});
    launch({2, 0, 96 * tiles, 0});
    launch({3, 0, 384 * tiles, 0});
    launch({4, 0, n, 0});
    if (reuse)
      launch({18, 0, n, 0});
    launch({5, 0, 2 * fine, 0});
    for (Index l = 1; l < 12; ++l) {
      for (Index op = 6; op <= 13; ++op) {
        auto count =
            op == 6 || op == 9 || op == 12 ? 1u : width(op <= 10 ? l - 1 : l);
        launch({op, 0, count, l});
      }
    }
    launch({14, 0, 2 * fine, 0});
    launch({15, 0, 1024, 0});
    launch({16, 0, n, 0});
    launch({17, 0, 2 * fine, 0});
  }
  c.faces(0, n, bindings, rho * grid.h / dt);
  building = false;
  newChunk = true;
  launch({13, 0, n, 0});
  bool rooms = !unchanged || c.data->sealed;
  if (rooms)
    launch({14, 0, n, 0});
  if (reuse) {
    launch({15, 0, n, 0});
    launch({17, 0, 1, blocks});
  }
  launch({10, 0, n, Index(reuse)});
  newChunk = true;
  auto first = step.chunks.size();
  // The two finest levels use the same polynomial for fresh and
  // retained graphs. Restriction starts the forward sweep. The reverse
  // sweep starts with prolongation. Only the red/black tail can move
  // between workgroups without changing the arithmetic.
  auto smooth = [&](Index l, bool reverse) {
    if (l < 2) {
      for (Index k = !l && !reverse ? 1 : 0; k < 4; ++k)
        launch({11, 0, width(l), 16 * l + (reverse ? 4u : 0u) + k});
    } else {
      for (Index k = 0; k < 6; ++k)
        launch({1, 0, width(l), 2 * l + ((k & 1) ^ Index(reverse))});
    }
  };
  Index tail = 1;
  while (tail < 12 && width(tail) > 64)
    ++tail;
  if (unchanged)
    tail = c.data->tail;
  tail = std::max(tail, 2u);
  for (Index l = 0; l < tail; ++l) {
    if (l >= 2)
      launch({2, 0, width(l), 2 * l});
    smooth(l, false);
  }
  // Restriction gathers all children and their neighbours. Spread the
  // widest gather over the device before switching to one workgroup.
  if (tail < 12)
    launch({2, 0, width(tail), 2 * tail});
  launch({18, 0, 64, tail});
  for (Index l = tail; l-- > 0;) {
    if (l >= 2 && l < 11)
      launch({3, 0, width(l), 2 * l});
    smooth(l, true);
  }
  for (Index j = 0; j < 2; ++j) {
    auto groups = (n + 1023) / 1024;
    launch({4, j, groups, n});
    launch({5, j, 1, groups});
    launch({j ? 8u : 6u, 0, n, 0});
  }
  if (rooms)
    launch({9, 0, n, 0});
  launch({16, 0, n, 1});
  launch({17, 2, 1, blocks});
  auto end = step.chunks.size();
  auto limit = unchanged ? c.data->iterations : budget;
  for (Index k = 1; k < limit; ++k)
    for (auto i = first; i < end; ++i)
      step.chunks.push_back(step.chunks[i]);

  if (rooms && grid.fields.count("incident_source"))
    launch({19, 0, n, 0});
  c.faces(1, fine, bindings, scale);
  if (reuse)
    c.repeated.assign(step.chunks.begin() + start, step.chunks.end());
}
gpu::Page Solver::compatible_rhs() const { return cache->bindings[24]; }
void Solver::measure(gpu::Page prior_status) {
  if (!cache)
    return;
  cache->result = &cache->pool.make(24 + 40 * 4, Memory::readback);
  cache->measurements.push_back({cache->result,prior_status.bytes!=0});
  auto out = cache->result->view();
  out.bytes = 4;
  cache->pool.copy(cache->bindings[25], out);
  out.offset += 4;
  auto scalars = cache->bindings[12];
  scalars.offset += 8;
  scalars.bytes = out.bytes = 16;
  cache->pool.copy(scalars, out);
  out.offset += 16;
  out.bytes = 40 * 4;
  cache->pool.copy(cache->bindings[3], out);
  if (prior_status.bytes) {
    out.offset+=out.bytes;
    out.bytes=4;
    cache->pool.copy(prior_status,out);
  }
}
Report Solver::report() const {
  if (!cache || !cache->result)
    return {};
  auto v = static_cast<const float *>(cache->result->mapped());
  auto info = static_cast<const Index *>(cache->result->mapped()) + 5;
  return {v[4] ? std::sqrt(double(v[3]) / v[4]) : 0, v[0] / cache->grid.h,
          info[6] != 0};
}
bool Solver::complete() const {
  if (!cache || !cache->result) return false;
  for (auto sample : cache->measurements) {
    auto data=sample.buffer->mapped();
    // A preceding transport rejection invalidates every later solve.
    // The caller will replay that interval from its committed state.
    if (sample.status && static_cast<const Index *>(data)[45]) break;
    auto v = static_cast<const float *>(data);
    if (v[1]!=1 || !std::isfinite(v[3]) || !std::isfinite(v[4]) ||
        !(v[3]>=0 && v[3]<=2.5e-9f*v[4])) return false;
  }
  return true;
}
std::shared_ptr<Workspace> Solver::retain() const {
  auto v = static_cast<const float *>(cache->result->mapped());
  auto info = static_cast<const Index *>(cache->result->mapped()) + 5;
  auto &w = *cache->data;
  w.sealed = info[9] != 0;
  w.tail = 1;
  while (w.tail < info[4] && info[17 + 2 * w.tail] > 1024)
    ++w.tail;
  w.iterations = std::clamp(Index(v[2]), 1u, maximum);
  return cache->data;
}
} // namespace physika::pressure
