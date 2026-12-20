// SPDX-License-Identifier: MIT OR Apache-2.0
#include "cloth_solve.h"
#include "solve.h"
#include "clearance.h"
#include "world/colliders.h"
#include "world/module.h"
#include "world/storage.h"
#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
std::shared_ptr<physika::gpu::Device> deformable_cpu(uint32_t threads);

namespace physika::deformable {
namespace {
using namespace physika;
using namespace core;
using namespace world;
using namespace gpu;
void check(bool ok, int line) {
  if (!ok)
    throw std::runtime_error("cloth input or capacity error at line " +
                             std::to_string(line));
}
#define CHECK(x) check(bool(x), __LINE__)
constexpr Vec3 one{1, 1, 1};

struct Batch {
  Device &device;
  Assets assets;
  std::vector<std::unique_ptr<Buffer>> storage;
  std::unique_ptr<Colliders> service;
  std::unique_ptr<world::Storage> arena;
  Views views;
  Chunks commands;
  uint64_t staged = 0;
  // Parameters and collider uploads live until the recording is drained.
  // Pose and mesh columns outlive individual submissions and stay separate.
  std::unique_ptr<Buffer> staging;
  size_t cursor = 0;
  Page stage(const void *src, size_t bytes) {
    const size_t align = std::max<uint64_t>(device.limits().alignment, 4);
    cursor = (cursor + align - 1) / align * align;
    auto &b = *staging;
    CHECK(bytes <= b.view().bytes);
    if (cursor + bytes > b.view().bytes)
      run();
    auto p = b.view();
    p.offset += cursor;
    p.bytes = bytes;
    std::memcpy(static_cast<char *>(b.mapped()) + cursor, src, bytes);
    cursor += bytes;
    return p;
  }
  Step step{views, views, commands, [this](const View &v, ByteView src) {
              auto dst = v.pages.at(0);
              CHECK(dst.bytes >= src.size);
              dst.bytes = src.size;
              auto input = stage(src.data, src.size);
              staged += src.size;
              commands.push_back({"upload",
                                  uint32_t(src.size),
                                  {Copy{input, dst}, Barrier{}}});
            }};
  explicit Batch(Device &d) : device(d) {}
  View buffer(const void *data, size_t n, uint32_t stride) {
    auto &b = storage.emplace_back(
        device.allocate({n * stride, data ? Memory::upload : Memory::device}));
    if (data)
      std::memcpy(b->mapped(), data, n * stride);
    return {{b->view()}, n, stride, uint32_t(n)};
  }
  template <class T> View col(const std::vector<T> &data) {
    return buffer(data.data(), data.size(), sizeof(T));
  }
  template <class T> T *read(Page p) {
    auto &b =
        storage.emplace_back(device.allocate({p.bytes, Memory::readback}));
    commands.push_back(
        {"read", uint32_t(p.bytes), {Copy{p, b->view()}, Barrier{}}});
    return static_cast<T *>(b->mapped());
  }
  void run() {
    auto receipt = device.executor().run(commands, device.completed(), 0, {});
    device.wait(receipt.signal);
    device.executor().collect();
    commands.clear();
    cursor = 0;
  }
  void init() {
    device.warm(Colliders::kernel());
    arena = std::make_unique<world::Storage>(device, service->plan(), 0);
    views = arena->views(0, 0);
    Views encoded;
    for (auto &[hash, bytes] : assets.all())
      encoded[hex(hash)] = buffer(bytes.data(), bytes.size(), 1);
    service->bake(step, encoded);
    CHECK(staged <= service->uploads(0).bake);
    staged = 0;
  }
  Poses pose(std::vector<Id> ids, std::vector<Vec3> p,
             const std::vector<Quat> &orient) {
    Poses result{};
    auto n = ids.size();
    result.pieces = {uint32_t(n),
                     {{"id", col(ids)},
                      {"P", col(p)},
                      {"orient", col(orient)},
                      {"scale", col(std::vector<Vec3>(n, one))},
                      {"jump", col(std::vector<uint32_t>(n))}}};
    return result;
  }
};
struct Params {
  U pass, start, count, leaves;
  float dt, shell, begin, frac;
  U wallCount;
  U vertices, solids;
  U roundIndex, rounds, nodeLimit, fields;
  U stride, first;
  float elapsed;
  U laneWidth;
  Vec3 origin;
};
// World owns the local state and publishes world positions. The authored
// poses are immutable under the checkpoint key.
struct Deformable final : Module {
  U n;
  Demand demand;
  std::function<void(Context &)> sample;
  std::function<void(Checkpoint &)> motion;
  Declaration declare(const Intent &, const WorldInfo &) const override {
    Declaration d;
    d.demand = demand;
    d.resumable = true;
    d.where = Residency::gpu;
    d.owns = {
        {"cloth",
         {{"P", Type::f32, 3, PUBLISHED, "m"},
          {"v", Type::f32, 3, BOTH, "m/s"},
          {"local", Type::f32, 3, STATE, "m"}},
         n}};
    return d;
  }
  void init(Context &ctx) override { sample(ctx); }
  StepResult step(Context &ctx, const Tick &) override {
    sample(ctx);
    return {};
  }
  void checkpoint(Checkpoint &io, Context *) override { motion(io); }
};

} // namespace

void Distances::add(Edge edge, bool prescribed) {
  U vertices[] = {edge.a, edge.b, edge.c, edge.d};
  U count = edge.c == UINT32_MAX ? 2 : 4;
  U g = 0;
  // Fans can require more colours than a regular weave. Allocate
  // only the words that each endpoint actually touches.
  while (std::any_of(vertices, vertices + count, [&](U i) {
    return g < used[i].size() && used[i][g];
  }))
    ++g;
  // Bound the structural neighbourhood used to enumerate two-edge
  // paths. Generated yarns and hinge samples can have higher degree.
  CHECK(count == 4 || edge.tensionOnly || g < 256);
  for (U k = 0; k < count; ++k) {
    U i = vertices[k];
    if (used[i].size() <= g) used[i].resize(g + 1);
    used[i][g] = true;
  }
  if (g == groups.size())
    groups.emplace_back();
  // Reserve the color even if all endpoints are prescribed.
  if (!prescribed)
    groups[g].push_back(edge);
}

Distances::Schedule Distances::pack() && {
  Schedule result;
  for (auto &g : groups) {
    result.counts.push_back(g.size());
    result.edges.insert(result.edges.end(), g.begin(), g.end());
  }
  groups.clear();
  used.clear();
  return result;
}

void solve(Model &model, Source &source, const std::filesystem::path &raw,
           Hash key, U target, U threads, const std::filesystem::path &folder,
           gpu::Session *session, int64_t &published) {
  auto &x = model.points.position;
  auto &v = model.points.velocity;
  auto &w = model.points.inverseMass;
  auto &spacing = model.points.spacing;
  auto &pin = model.points.pin;
  auto &owner = model.points.owner;
  auto &nodes = model.points.nodes;
  auto &faces = model.surface.triangles;
  auto &offset = model.surface.offsets;
  auto &incident = model.surface.incident;
  auto &fabrics = model.surface.materials;
  auto &dynamicSheet = model.surface.dynamic;
  auto &edges = model.distances.edges;
  const U n = x.size(), m = faces.size() / 3, sheets = fabrics.size();
  const U frames = model.frames, bodies = model.bodies, quality = model.quality;
  const float fps = model.fps, minShell = model.minShell;
  const U baseSteps = model.baseSteps;
  Params p{};
  // Preserve the exact authored positions on frame zero and for hard
  // pins. The simulation and checkpoints only consume local coordinates.
  p.origin = model.fieldOrigin;
  Motion motion{{}, {}, std::vector<Vec3>(bodies), std::vector<Quat>(bodies)};
  motion.targets.reserve(n);
  for (U i = 0; i < n; ++i) {
    motion.targets.push_back(nodes[i].rest);
    nodes[i].rest = x[i];
  }
  p.fields = model.fields;
  p.shell = model.shell;
  // Only a bounded, single-walk job can run the host kernel. Rigid
  // shapes and analytic field dispatches require their device services.
  bool small = quality && !p.fields && n <= 2048 && m <= 4096;
  // Without another surface or enabled self-contact, no pair can
  // contribute a correction. Keep the elastic steps and their exact dt.
  const bool contacts = bodies || sheets > 1 || fabrics.front().selfGap > 0;
  std::shared_ptr<Device> gpu =
      small ? deformable_cpu(contacts ? threads : 1) : gpu::acquire(session);
  auto &device = *gpu;
  std::cerr << device.limits().device << "\n";
  const bool prescribedOnly = quality &&
      std::none_of(dynamicSheet.begin(), dynamicSheet.end(), [](bool d) { return d; });
  // A serial pass keeps colour order without barriers between colours.
  auto edgeCounts = model.distances.counts;
  if (small && !edges.empty())
    edgeCounts = {U(edges.size())};
  // Bindings must be nonempty even if all endpoints are prescribed.
  if (edges.empty()) edges.emplace_back();
  Batch f(device);
  std::vector<Id> ids;
  std::vector<Solid> solids;
  std::vector<Vec3> prev(bodies);
  std::vector<Quat> q0(bodies);
  auto &next = motion.positions;
  auto &q1 = motion.rotations;
  struct Boundary {
    Vec3 a, b, c;
    U body, escape = 0;
    float radius = 0;
  };
  struct Pose {
    Vec3 pos;
    Quat q;
  };
  std::vector<Boundary> boundary;
  std::vector<Pose> poses(std::max(1u, 2 * bodies));
  U local = 0;
  for (U i = 0; i < bodies; i++) {
    auto collider = source.collider(prev[i], q0[i]);
    prev[i] = sub(prev[i], model.origin);
    auto &s = collider.shape;
    const auto &kind = s.kind;
    if (kind == "MESH")
      local = 16384;
    if (kind == "BOX") {
      Vec3 corner[8];
      for (U j = 0; j < 8; j++)
        for (U k = 0; k < 3; k++)
          corner[j][k] = (j & (1 << k)) ? s.data[k] : -s.data[k];
      for (U j = 0; j < 3; j++) {
        U u = 1 << ((j + 1) % 3), v = 1 << ((j + 2) % 3);
        for (U a : {0u, 1u << j}) {
          boundary.push_back({corner[a], corner[a + u], corner[a + v], i});
          boundary.push_back(
              {corner[a + u + v], corner[a + u], corner[a + v], i});
        }
      }
    } else if (kind == "MESH") {
      std::vector<Boundary> mesh;
      for (U j = 0; j < s.data.size(); j += 9) {
        auto point = [&](U k) {
          return Vec3{s.data[k], s.data[k + 1], s.data[k + 2]};
        };
        mesh.push_back({point(j), point(j + 3), point(j + 6), i});
      }
      // Preorder with escape indices permits stackless traversal. A rigid
      // transform preserves the local bounding sphere of each subtree.
      auto tree = [&](auto &self, U first, U end) -> void {
        if (end - first <= 8) {
          boundary.insert(boundary.end(), mesh.begin() + first,
                          mesh.begin() + end);
          return;
        }
        Vec3 lo = mesh[first].a, hi = lo;
        for (U j = first; j < end; j++) {
          for (auto point : {mesh[j].a, mesh[j].b, mesh[j].c})
            for (U k = 0; k < 3; k++) {
              lo[k] = std::min(lo[k], point[k]);
              hi[k] = std::max(hi[k], point[k]);
            }
        }
        auto span = sub(hi, lo);
        auto axis = std::max_element(span.begin(), span.end()) - span.begin();
        Vec3 center{};
        for (U k = 0; k < 3; k++)
          center[k] = lo[k] + span[k] * .5f;
        U node = boundary.size(), mid = first + (end - first) / 2;
        boundary.push_back({center, center, center, i, 0, .5f * length(span)});
        auto centroid = [&](const Boundary &t) {
          return t.a[axis] + t.b[axis] + t.c[axis];
        };
        std::stable_sort(
            mesh.begin() + first, mesh.begin() + end,
            [&](auto &l, auto &r) { return centroid(l) < centroid(r); });
        self(self, first, mid);
        self(self, mid, end);
        boundary[node].escape = boundary.size();
      };
      tree(tree, 0, mesh.size());
    } else {
      boundary.push_back({{}, {}, {}, i, 0, s.data[0]});
    }
    ids.push_back(i + 1);
    solids.push_back(
        {i + 1, f.assets.insert(encode_shape(s)), one, collider.open ? .0002f : 0.f});
  }
  // A walk visits each of the 2m-1 nodes at most once. Retain a single
  // cursor per lane, independent of the number of overlaps.
  constexpr U contactSlice = 16384;
  constexpr U cursorWords = contactSlice;
  p.nodeLimit = quality && m <= 4096 ? 2 * m : 4096;
  const U maxRounds = (2 * m - 1 + p.nodeLimit - 1) / p.nodeLimit;
  const U samples = bodies ? n + 4 * m : n;
  const auto &limits = device.limits();
  // Admission includes the largest continuation arena. A longer search
  // reuses those lanes, so contact storage never depends on fold density.
  Demand demand;
  auto charge = [&](Cost cost) {
    demand.host += cost.host;
    demand.device += cost.device;
  };
  // One admitted upload buffer. Drain before reuse, including when
  // collider dispatches stage many small aligned parameter records.
  uint64_t stageBytes = 1 << 20;
  uint64_t largest = 0;
  auto reserve = [&](uint64_t bytes, Memory memory = Memory::device) {
    largest = std::max(largest, bytes);
    if (bytes <= limits.binding_bytes)
      charge(device.cost({bytes, memory}));
  };
  if (bodies) {
    f.service = colliders(f.assets, solids, {.025f, local, 0, 0, samples}, limits);
    charge(estimate(device, f.service->plan(), 0));
    auto uploads = f.service->uploads(0);
    stageBytes = std::max({stageBytes, uploads.bake, uploads.prepare, uploads.points});
    reserve(12, Memory::readback); // required
    reserve(4, Memory::readback);  // subdivisions
    for (auto &[hash, bytes] : f.assets.all())
      reserve(bytes.size(), Memory::upload);
    for (int pose = 0; pose < 2; ++pose)
      for (auto stride : {sizeof(Id), sizeof(Vec3), sizeof(Quat), sizeof(Vec3), sizeof(U)})
        reserve(stride * bodies, Memory::upload);
  }
  p.wallCount = boundary.size();
  if (boundary.empty())
    boundary.emplace_back();
  // Sort once in rest space. Only the topology is fixed. Every contact interval
  // refits the tree to the actual swept positions, including moving pins.
  p.leaves = m;
  // Partition in physical units. Normalizing a shallow wrinkle to the
  // full extent of a sheet produces long, overlapping subtrees. Match
  // each partition to the actual leaf count under its heap child.
  std::vector<U> order(m);
  std::iota(order.begin(), order.end(), 0u);
  {
    std::vector<Vec3> centres(m);
    for (U t : order)
      for (U k = 0; k < 3; ++k)
        centres[t][k] = (x[faces[3 * t]][k] + x[faces[3 * t + 1]][k] +
                         x[faces[3 * t + 2]][k]) /
                        3;
    std::vector<U> counts(2 * m, 1);
    for (U i = m - 1; i; --i)
      counts[i] = counts[2 * i] + counts[2 * i + 1];
    std::vector<U> ids = order;
    auto partition = [&](auto &self, U node, U first) -> void {
      if (node >= m) {
        order[node - m] = ids[first];
        return;
      }
      auto end = first + counts[node], mid = first + counts[node * 2];
      Vec3 lo = centres[ids[first]], hi = lo;
      for (U i = first + 1; i < end; ++i)
        for (U k = 0; k < 3; ++k) {
          lo[k] = std::min(lo[k], centres[ids[i]][k]);
          hi[k] = std::max(hi[k], centres[ids[i]][k]);
        }
      auto span = sub(hi, lo);
      U k = std::max_element(span.begin(), span.end()) - span.begin();
      std::nth_element(ids.begin() + first, ids.begin() + mid,
                       ids.begin() + end, [&](U a, U b) {
                         auto i = owner[faces[3 * a]], j = owner[faces[3 * b]];
                         if (i != j)
                           return i < j;
                         if (centres[a][k] != centres[b][k])
                           return centres[a][k] < centres[b][k];
                         return a < b;
                       });
      self(self, 2 * node, first);
      self(self, 2 * node + 1, mid);
    };
    partition(partition, 1, 0);
  }
  std::vector<Vec3> sweepStart;
  bool movingPins = false;
  for (U i = 0; contacts && i < n; ++i)
    if (pin[i] && model.isCloth(owner[i])) {
      movingPins = true;
      break;
    }
  // Describe each binding once for both admission and allocation.
  struct Slot {
    size_t count;
    U stride;
    const void *source = nullptr;
    Memory memory = Memory::device;
    View *view = nullptr;
  };
  auto column = [](auto &v) {
    return Slot{v.size(), sizeof(v[0]), v.data(), Memory::upload};
  };
  auto initial = [](auto &v, View &view) {
    return Slot{v.size(), sizeof(v[0]), v.data(), Memory::device, &view};
  };
  // The shared force evaluator reads the current substep position and
  // velocity. Analytic fields have no host texture samples.
  View records, payload, loads, receivers, hostSamples, fieldPoints;
  if (p.fields) {
    world::warm_forces(device);
    reserve(16);
    reserve(128ull * p.fields);
    reserve(256ull * p.fields);
    reserve(16ull * n * p.fields);
  }
  std::vector<float> far(samples, 1e20f);
  std::vector<Vec3> empty(samples);
  View pos, velocity, pinStart, pinEnd, materials, transforms, support;
  const U blocks = model.blocks.size(), chambers = model.chambers.size();
  if (!blocks) model.blocks.emplace_back();
  if (!chambers) model.chambers.emplace_back();
  View gas;
  std::vector<float> history(12ull * chambers);
  size_t historyBytes = history.size() * sizeof(float);
  Contacts c;
  const Slot slots[] = {
      {1, sizeof(p)},
      {samples, 12, nullptr, Memory::device, &pos},
      {quality ? 2 * n : n, 12},
      {n, 12, nullptr, Memory::device, &velocity},
      column(w), column(edges), column(faces), column(offset),
      column(incident), column(order),
      {2 * m, 24}, {n, 16, nullptr, Memory::device, &fieldPoints},
      initial(far, c.distance), initial(empty, c.normal), initial(empty, c.velocity),
      initial(x, pinStart), initial(x, pinEnd), column(nodes),
      initial(fabrics, materials), column(owner), column(boundary),
      initial(poses, transforms), {boundary.size(), 96},
      {12 * m + 2 * n, 16, nullptr, Memory::device, &support}, // four records per corner and local support velocity per vertex
      {p.fields ? n : 1u, 12, nullptr, Memory::device, &loads},
      column(model.blocks), column(model.chambers),
      {model.blocks.size(), 80},
      {model.chambers.size(), 48, nullptr, Memory::device, &gas},
      // Collider IDs are internal to the point service.
      {samples, 8, nullptr, Memory::device, &c.id}};
  for (auto &slot : slots) {
    auto bytes = slot.count * slot.stride;
    reserve(bytes, slot.memory);
    if (slot.source && slot.memory == Memory::device)
      stageBytes = std::max<uint64_t>(stageBytes, bytes);
  }
  size_t supportBytes = 32ull * n;
  stageBytes = std::max<uint64_t>(stageBytes, supportBytes);
  reserve(supportBytes, Memory::readback);
  if (chambers) reserve(historyBytes, Memory::readback);
  reserve(stageBytes, Memory::upload);
  reserve(4ull * (1 + cursorWords));
  reserve(12ull * n, Memory::readback);
  reserve(12ull * n, Memory::readback);
  reserve(sizeof(U), Memory::readback);
  auto available = limits.budget - std::min(limits.budget, device.overhead().device);
  if (largest > limits.binding_bytes || demand.device > available)
    throw std::runtime_error(
        "Cloth needs " + std::to_string(demand.device) +
        " device bytes (available " + std::to_string(available) +
        "), largest buffer " + std::to_string(largest) +
        " bytes (limit " + std::to_string(limits.binding_bytes) +
        "). Reduce mesh resolution or use a larger GPU.");
  warm(device);
  f.staging = device.allocate({stageBytes, Memory::upload});
  p.vertices = n;
  p.solids = bodies;
  if (bodies)
    f.init();
  Pages bindings;
  for (auto &slot : slots) {
    auto view = f.buffer(slot.memory == Memory::upload ? slot.source : nullptr,
                         slot.count, slot.stride);
    if (slot.source && slot.memory == Memory::device)
      f.step.upload(view, {slot.source, slot.count * slot.stride});
    if (slot.view)
      *slot.view = view;
    if (slot.view != &c.id)
      bindings.push_back(view.pages[0]);
  }
  f.run();
  if (p.fields) {
    f.views["forces/params"] = f.buffer(nullptr, 4, 4);
    records = f.buffer(nullptr, p.fields * 32, 4);
    payload = f.buffer(nullptr, p.fields * 64, 4);
    hostSamples = f.buffer(nullptr, 4 * n * p.fields, 4);
    // Analytic object fields have no owner exclusion. ID words are unused.
    receivers = c.id;
  }
  // The tail of the manifold carries normal support through a stack.
  // Retain it with the velocities, including on retry and restart.
  support.pages[0].offset += 12ull * m * 16;
  support.pages[0].bytes = supportBytes;
  std::vector<float> held(8ull * n);
  const bool stitched = std::any_of(nodes.begin(), nodes.end(),
                                    [](const Node &v) { return v.farPin >= 0; });
  auto persistent = f.storage.size();
  U rounds = 1;
  auto dispatch = [&](U op, U count, U base = 0) {
    p.pass = op;
    bool contact = op == 10;
    U slice = contact ? contactSlice : 262144;
    for (p.start = base; p.start < base + count; p.start += p.count) {
      p.count = std::min(slice, base + count - p.start);
      // Only host contact walks split the pass across workers.
      p.laneWidth = small ? (contact ? 8 : p.count) : 1;
      p.rounds = contact ? rounds : 1;
      for (p.roundIndex = 0; p.roundIndex < p.rounds; ++p.roundIndex) {
        bindings[0] = f.stage(&p, sizeof(p));
        // Keep dependent colours and refit levels in order but share their
        // timestamp pair and submission budget across consecutive slices.
        auto kind = "cloth." + std::to_string(op);
        // Each continuation is a separate bounded chunk, even when the
        // final slice has only one lane and takes hundreds of rounds.
        if (contact || f.commands.empty() || f.commands.back().kind != kind ||
            f.commands.back().units + p.count > slice)
          f.commands.push_back({kind, 0, {}});
        auto &chunk = f.commands.back();
        chunk.units += p.count;
        U width = small ? p.laneWidth : 64;
        chunk.commands.emplace_back(
            Dispatch{"cloth_solve", {(p.count + width - 1) / width, 1, 1}, bindings});
        chunk.commands.emplace_back(Barrier{});
        if (f.commands.size() >= 4096)
          f.run();
      }
    }
  };
  auto module = std::make_unique<Deformable>();
  module->n = n;
  module->demand = demand;
  int64_t saved = -1;
  Hash prefix{};
  module->motion = [&](Checkpoint &io) {
    io(saved);
    io(prefix);
    source.cursor(io);
    io.array(x.data(), n);
    io.array(held.data(), held.size());
    if (chambers) io.array(history.data(), history.size());
    io.array(prev.data(), bodies);
    io.array(q0.data(), bodies);
  };
  module->sample = [&](Context &ctx) {
    auto &state = ctx.next.tables.at("cloth");
    state.resize(n);
    auto publish = [&](const void *points) {
      auto *local = state.get<float>("local", 3);
      std::memcpy(local, points, 12ull * n);
      auto *world = state.get<float>("P", 3);
      for (U i = 0; i < n; ++i)
        for (U k = 0; k < 3; ++k)
          world[3 * i + k] = !ctx.previous || pin[i] ? motion.targets[i][k]
                                                     : local[3 * i + k] + model.origin[k];
    };
    if (!ctx.previous) {
      if (contacts && (frames == 1 || !target))
        clearance::check(model, order, x);
      publish(x.data());
      std::memcpy(state.data(1), v.data(), 12ull * n);
      return;
    }
    auto &last = ctx.previous->tables.at("cloth");
    CHECK(last.count() == n);
    motion.fields = {};
    source.sample(motion);
    for (auto &position : next)
      position = sub(position, model.origin);
    if (p.fields) {
      auto &batchFields = motion.fields;
      f.step.upload(records, {batchFields.records.data(), batchFields.records.size()});
      if (!batchFields.payload.empty())
        f.step.upload(payload, {batchFields.payload.data(), batchFields.payload.size()});
    }
    f.step.upload(materials, {fabrics.data(), sheets * sizeof(Fabric)});
    // Hard pins follow a linear segment throughout this tick. Use its
    // derivative for field samples and the published
    // velocity, including the first substep and replay after restart.
    std::memcpy(v.data(), last.data(1), 12ull * n);
    f.step.upload(pinStart, {x.data(), 12ull * n});
    // Keep both ends in solver coordinates. At rest the first authored
    // displacement can disambiguate coincident surfaces moving apart.
    bool initial = contacts && !ctx.previous->tick.k;
    if (initial || movingPins) sweepStart = x;
    // Quality bounds the contact interval. Resolve internal elastic
    // forces at the finer stability rate within each swept interval.
    // Limit each linear sweep to five material steps.
    U steps = quality ? std::max(quality, (model.contactSteps + 4) / 5) : baseSteps;
    for (U i = 0; i < n; i++)
      if (pin[i] || nodes[i].goal > 0) {
        auto start = x[i];
        x[i] = sub(motion.targets[i], model.origin);
        if (pin[i])
          for (U k = 0; k < 3; ++k)
            v[i][k] = (x[i][k] - start[k]) * fps;
        if (prescribedOnly) continue;
        // Bound the strain imposed by a moving boundary before a sweep.
        // Prescribed collision meshes impose no internal strain.
        // Resolve them at the smallest combined object clearance.
        auto sheet = owner[i];
        float travel = length(sub(x[i], start)) /
                       (!quality || dynamicSheet[sheet] ? .15f * spacing[i]
                                                       : minShell + fabrics[sheet].shell);
        if (!(travel <= 512))
          throw Error("cloth.travel", "Prescribed motion exceeds 512 sweeps at vertex " +
                      std::to_string(i), "Reduce pin or collider travel per frame.");
        steps = std::max(steps, U(std::ceil(travel)));
      }
    if (initial) clearance::check(model, order, sweepStart);
    // A long linear sweep can miss a reversal inside a fold. Apply the
    // same travel criterion as for pins to the free cloth using the
    // last committed velocities. Dense cloth can need even finer steps.
    if (quality) {
      auto *speed = static_cast<const Vec3 *>(last.data(1));
      float travel = 0;
      for (U i = 0; i < n; ++i) {
        if (pin[i])
          continue;
        float rate = length(speed[i]);
        if (model.surface.closed[i] != UINT32_MAX) {
          // A translating shell sweeps a straight segment even at
          // its thin hems. Bound changes of each material edge instead.
          // Prescribed ends have their own travel bound above.
          for (U j = offset[n + 1 + i]; j < offset[n + 2 + i]; ++j) {
            U u = incident[j];
            float l = length(sub(nodes[i].rest, nodes[u].rest));
            travel = std::max(travel, length(sub(speed[i], speed[u])) / (.15f * l));
          }
        } else {
          travel = std::max(travel, rate / (.15f * spacing[i]));
        }
        // Keep a cached mesh plane local to the cloth shell. Once each
        // elastic step has its own sweep, no plane is extrapolated and
        // a tiny collision distance need not drive the elastic clock.
        if (sheets > 1)
          travel = std::max(travel, std::min(baseSteps * fps, rate / fabrics[owner[i]].shell));
      }
      U required = U(std::ceil(std::min(travel / fps, 512.f)));
      if (required > steps) {
        U stride = std::max(1u, baseSteps / required);
        steps = std::max(required, (baseSteps + stride - 1) / stride);
      }
    }
    f.step.upload(pinEnd, {x.data(), 12ull * n});
    for (U i = 0; i < bodies; i++) {
      poses[2 * i] = {prev[i], q0[i]};
      poses[2 * i + 1] = {next[i], q1[i]};
    }
    if (bodies) {
      f.step.upload(transforms, {poses.data(), poses.size() * sizeof(Pose)});
      auto a = f.pose(ids, prev, q0), b = f.pose(ids, next, q1);
      auto sweep = f.service->prepare(f.step, {a, b, 1 / fps, {}});
      auto required = f.read<U>(sweep.required),
           subdiv = f.read<U>(sweep.subdivisions);
      f.run();
      CHECK(required[0] <= local);
      steps = std::max(steps, *subdiv);
      prev = next;
      q0 = q1;
    }
    CHECK(steps <= 512 && baseSteps <= 512);
    // Replay from the immutable world columns. Authored motion and the
    // prepared collider sweep stay resident across attempts.
    // Overflow changes only the number of traversal rounds. Replay
    // the identical integration schedule even for a long through-hit.
    rounds = 1;
    const U zero = 0;
    auto inputs = f.storage.size();
    for (;;) {
      auto visits = f.buffer(nullptr, 1 + (rounds > 1 ? cursorWords : 0), sizeof(U));
      f.step.upload(visits, {&zero, sizeof(zero)});
      bindings.resize(29);
      bindings.push_back(visits.pages[0]);
      // Keep both minimum rates when rounding to uniform sweeps. If the
      // rounded total exceeds capacity, shorten the sweep and use more.
      p.stride = std::min((baseSteps + steps - 1) / steps, 512u / steps);
      while ((baseSteps + p.stride - 1) / p.stride * p.stride > 512)
        --p.stride;
      steps = std::max(steps, (baseSteps + p.stride - 1) / p.stride);
      p.dt = 1 / (fps * steps * p.stride);
      if (chambers) f.step.upload(gas, {history.data(), historyBytes});
      f.step.upload(support, {held.data(), supportBytes});
      f.step.upload(pos, {last.get<float>("local", 3), 12ull * n});
      f.step.upload(velocity, {v.data(), 12ull * n});
      for (U s = 1; s <= steps * p.stride; s++) {
        p.first = (s - 1) % p.stride == 0;
        p.begin = float(s - 1) / (steps * p.stride);
        p.frac = float(s) / (steps * p.stride);
        p.elapsed = (ctx.previous->tick.k + p.frac) / fps;
        if (p.fields) {
          // Global turbulence samples absolute coordinates. Borrow the
          // correction scratch before prediction for the world query.
          dispatch(17, n);
          world::evaluate(f.step, records, payload, p.fields,
                          {receivers, fieldPoints, velocity, hostSamples}, n, loads);
        }
        if (chambers) {
          dispatch(14, blocks);
          dispatch(15, chambers);
        }
        dispatch(0, n);
        dispatch(1, n);
        U base = 0;
        for (U count : edgeCounts) {
          dispatch(2, count, base);
          base += count;
        }
        if (stitched) dispatch(13, n);
        if (!contacts || s % p.stride) {
          dispatch(12, n);
          continue;
        }
        dispatch(4, m);
        // The host streams the heap backwards, children before parents.
        // On device, finish each level before its parents can run.
        if (small)
          dispatch(3, m - 1, 1);
        else
          for (U end = m; end > 1; end = (end + 1) / 2)
            dispatch(3, end / 2, (end + 1) / 2);
        dispatch(9, p.wallCount);
        dispatch(10, m);
        dispatch(5, n);

        if (bodies) {
          dispatch(8, m);
          f.service->points(f.step, p.frac, pos, samples, c);
        }
        dispatch(7, n);
        if (bodies) {
          f.service->points(f.step, p.frac, pos, n, c);
          dispatch(11, n);
        }
      }
      // Also validate the final projected shell. Pass 15's history is
      // needed for the next step, so only check the volume here.
      if (chambers) {
        dispatch(14, blocks);
        dispatch(16, chambers);
      }
      auto page = pos.pages[0];
      page.bytes = 12ull * n;
      auto data = f.read<float>(page);
      auto nextGas = chambers ? f.read<float>(gas.pages[0]) : nullptr;
      auto nextSupport = f.read<float>(support.pages[0]);
      auto speed = f.read<float>(velocity.pages[0]);
      auto flag = visits.pages[0];
      flag.bytes = sizeof(U);
      auto overflow = f.read<U>(flag);
      f.run();
      if (*overflow) {
        if (*overflow & 1) {
          CHECK(rounds < maxRounds);
          rounds = std::min(maxRounds, 2 * rounds);
        } else {
          U elapsed = steps * p.stride;
          if (elapsed >= 512)
            throw core::Error("cloth.chamber", "Pressure chamber inverted.",
                              "Reduce compression or time scale.");
          steps = std::min(512u, 2 * elapsed);
        }
        f.storage.resize(inputs);
        continue;
      }
      for (U i = 0; i < 3 * n; i++)
        CHECK(std::isfinite(data[i]) && std::isfinite(speed[i]));
      if (chambers) std::memcpy(history.data(), nextGas, historyBytes);
      if (movingPins) clearance::check(model, order, sweepStart, data);
      std::memcpy(held.data(), nextSupport, supportBytes);
      publish(data);
      std::memcpy(state.data(1), speed, 12ull * n);
      f.storage.resize(persistent);
      break;
    }
  };
  auto rate = int64_t(std::round(fps * 1000000.0));

  auto g = std::gcd(rate, int64_t(1000000));
  Rational dt(std::to_string(1000000 / g) +
              (rate == g ? "" : "/" + std::to_string(rate / g)));
  Intent intent{Up::Z,
                {},
                Clock({}, frames > 1 ? std::vector<Span>{{frames - 1, dt}}
                                     : std::vector<Span>{}),
                {0, 0, -9.81f},
                0,
                1,
                1};
  // A prepared take directory supplies the host's exact rational clock
  // and initial topology. Blender consumes the same generations as raw XYZ.
  const bool take = std::filesystem::is_directory(raw);
  vsim::Directory output{raw};
  vsim::Catalog catalog;
  if (take) {
    CHECK(folder.empty());
    auto text = [&](const char *name) {
      std::ifstream file(raw / name, std::ios::binary);
      CHECK(file);
      return std::string(std::istreambuf_iterator<char>(file), {});
    };
    auto manifest = vsim::resolved_manifest(text("manifest.json"), PHYSIKA_BUILD);
    auto scene = vsim::load(manifest, text("scene.json"),
                            [&](auto &b, void *dst) { output.read(b, dst); },
                            UINT64_MAX, &catalog);
    if (published >= 0) catalog = vsim::prefix(raw, published);
    intent.clock = scene.clock;
    std::ofstream resolved(raw / "manifest.json", std::ios::binary);
    resolved << manifest;
    resolved.close();
    CHECK(resolved);
  }
  intent.initial_key = key;
  WorldInfo info{threads, 0, 0, 0, 0};
  info.device = gpu;
  World world(info);
  std::vector<std::unique_ptr<Module>> modules;
  modules.push_back(std::move(module));
  world.load(std::move(intent), {}, std::move(modules));
  vsim::Directory dir{folder};
  auto index = folder / "checkpoint.json";
  if (!folder.empty() && std::filesystem::exists(index)) {
    std::ifstream file(index);
    std::string json(std::istreambuf_iterator<char>(file), {});
    world.restore(json, [&](auto &b, void *dst) { dir.read(b, dst); });
  }
  if (target == UINT32_MAX)
    target = frames - 1;
  CHECK(target < frames && saved >= -1 && saved <= int64_t(target));
  const size_t row = 12ull * n;
  auto extend = [&](Hash previous, const void *points) {
    std::array<Hash, 2> keys{previous, hash({points, row})};
    return hash({keys.data(), sizeof(keys)});
  };
  // Only published frames survive cancellation. Verify the prefix before
  // truncating any bytes left behind by a later incomplete interval.
  if (saved >= 0) {
    std::ifstream before(raw, std::ios::binary);
    std::vector<Vec3> points(n);
    Hash actual{};
    for (int64_t i = 0; i <= saved; i++) {
      CHECK(before.read(reinterpret_cast<char *>(points.data()), row));
      actual = extend(actual, points.data());
    }
    CHECK(actual == prefix);
    before.close();
    std::filesystem::resize_file(raw, (saved + 1) * row);
  }
  std::ofstream out;
  if (!take)
    out.open(raw, std::ios::binary |
                  (saved < 0 ? std::ios::trunc : std::ios::app));
  CHECK(out);
  Callbacks callbacks;
  callbacks.sample = [&](const Generation &frame) {
    if (take) {
      if (frame.tick.k <= published) return true;
      auto sample = vsim::index(frame, catalog, [&](auto &b, auto data) {
        output.write(b, data);
      });
      output.publish(frame.tick.k, sample.json, sample.pack_bytes);
      published = saved = frame.tick.k;
      return true;
    }
    auto data = frame.tables.at("cloth").data(0);
    out.write(static_cast<const char *>(data), row);
    CHECK(out);
    if (!folder.empty())
      prefix = extend(prefix, data);
    saved = frame.tick.k;
    return true;
  };
  while (saved < int64_t(target)) {
    auto stop = folder.empty() ? target : std::min<int64_t>(target, saved + 24);
    CHECK(world.advance(stop, callbacks));
    if (folder.empty())
      break;
    out.flush();
    CHECK(out);
    std::string pack;
    auto json = world.save([&](auto &b, const void *data) {
      dir.write(b, data);
      pack = b.pack;
    });
    auto path = folder / "packs" / (pack + ".pack");
    auto tmp = path;
    tmp += ".tmp";
    std::filesystem::rename(tmp, path);
    std::ofstream file(folder / "checkpoint.tmp");
    file << json;
    file.close();
    CHECK(file);
    std::filesystem::rename(folder / "checkpoint.tmp", index);
  }
  if (!take)
    out.close();
  CHECK(out);
}

void warm(gpu::Device &device) {
  device.warm({"cloth_solve", gpu::embedded::cloth_solve, {64, 1, 1}, 30});
}
} // namespace physika::deformable
