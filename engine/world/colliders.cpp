// SPDX-License-Identifier: MIT OR Apache-2.0
#include "colliders.h"
#include "collider_service.h"
#include "collider_faces.h"
#include <manifold/manifold.h>
#include <cmath>
#include <set>

namespace physika::world {
std::optional<std::array<core::Key,2>> SweptBounds::tiles(float spacing, const core::GridDecl &grid,
                                                         float thickness) const {
  if (!flags) return {};
  std::array<core::Key,2> range;
  for (int a=0; a<3; ++a) {
    // Include the surface band and both samples adjacent to a face.
    double margin = thickness / double(grid.h) + 1;
    double l = std::floor(double(lo[a])*spacing/grid.h - margin);
    double r = std::ceil(double(hi[a])*spacing/grid.h + margin);
    l = std::max(l, double(grid.clip ? (*grid.clip)[0][a] : INT32_MIN));
    r = std::min(r, double(grid.clip ? (*grid.clip)[1][a] : INT32_MAX));
    if (l>r) return {};
    range[0][a] = core::tile_origin(int32_t(l));
    range[1][a] = core::tile_origin(int32_t(r));
  }
  return range;
}
namespace {
using namespace gpu;
using namespace core;
constexpr uint32_t slots = gpu::collider_bindings, threads = 64;
enum Pass : uint32_t { Bake, SweepBounds, Scan, Emit, Pose, Points, Faces, Integrate, Exposure, Stencils, Project, PassCount };
struct Params {
  uint32_t op, base, count, bodies;
  uint32_t starts, ends, knots, samples;
  uint32_t localCount, capacity, pairs, stride;
  float h, seconds, frac, spacing;
  uint32_t offset, pageBase, scanIn, scanOut, leaves, emitterLo, emitterHi, corners, groupFaces;
};
struct Body {
  Id id;
  uint32_t kind, axis, first, triangles, tiles, tileCount;
  Vec3 scale;
  float thickness;
  Vec3 dimensions;
  float radius;
  Vec3 shift;
  float pitch;
  Quat orientation;
  float margin;
  uint32_t compound, emitter, receiver;
};
struct Sample {
  Id id;
  float frac;
  uint32_t first;
};
struct Brick {
  Key key;
  uint32_t body;
};
static_assert(sizeof(Params) == 100 && sizeof(Body) == 112 && sizeof(Sample) == 16 &&
              sizeof(Brick) == 16);

void require(bool ok, const char *reason) {
  if (!ok)
    throw Error("world.colliders", reason, "Check motion, shape and device capacities", "colliders");
}
float norm(Vec3 v) { return std::hypot(v[0], v[1], v[2]); }
float largest(Vec3 v) { return std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])}); }
Page part(Page p, uint64_t off, uint64_t bytes) {
  require(off <= p.bytes && bytes <= p.bytes - off, "Short buffer");
  return {p.buffer, p.offset + off, bytes};
}
Page single(const View &v) {
  require(v.pages.size() == 1, "Random access column exceeds one binding");
  return v.pages.front();
}
const View &view(Step &s, const char *key) { return s.next.at(std::string("colliders/") + key); }

void transfer(Step &s, const View &v, uint64_t skip, Page dst) {
  for (auto p : v.pages) {
    if (skip >= p.bytes) {
      skip -= p.bytes;
      continue;
    }
    while (skip < p.bytes && dst.bytes) {
      auto n = std::min({p.bytes - skip, dst.bytes, uint64_t(1 << 20)});
      s.chunks.push_back(
          {"collider.copy", uint32_t(n), {Copy{part(p, skip, n), part(dst, 0, n)}, Barrier{}}});
      skip += n;
      dst = part(dst, n, dst.bytes - n);
    }
    skip = 0;
  }
  require(!dst.bytes, "Short vertex column");
}

struct Instance {
  Solid solid;
  Hash hash;
  Vec3 scale{1, 1, 1}, shift{};
  Quat rotation{0, 0, 0, 1};
  float margin = 0;
};
Quat multiply(Quat a, Quat b) {
  Quat q{};
  q[3] = a[3] * b[3];
  for (int i = 0; i < 3; ++i) {
    int j = (i + 1) % 3, k = (i + 2) % 3;
    q[i] = a[3] * b[i] + b[3] * a[i] + a[j] * b[k] - a[k] * b[j];
    q[3] -= a[i] * b[i];
  }
  return q;
}

// Traverse disjoint integer boxes. A fully covered region contributes
// its volume in constant time, even if the tile pool is far too small.
// Partition in place, keeping only the triangle ranges and admitted keys.
struct Range {
  Key lo, hi;
};
using Ranges = std::vector<Range>;
void cover(Ranges::iterator begin, Ranges::iterator end, Range box, uint32_t body, uint32_t capacity,
           uint64_t &needed, std::vector<Brick> &bricks) {
  auto active = std::partition(begin, end, [&](const Range &r) {
    for (int k = 0; k < 3; ++k)
      if (r.hi[k] < box.lo[k] || r.lo[k] > box.hi[k]) return false;
    return true;
  });
  if (active == begin) return;
  for (auto it = begin; it != active; ++it) {
    bool full = true;
    for (int k = 0; k < 3; ++k) full &= it->lo[k] <= box.lo[k] && it->hi[k] >= box.hi[k];
    if (!full) continue;
    uint64_t volume = 1;
    for (int k = 0; k < 3; ++k) {
      volume *= box.hi[k] - box.lo[k] + 1;
      require(volume + needed <= UINT32_MAX, "Local tile count overflow");
    }
    needed += volume;
    if (needed <= capacity)
      for (int x = box.lo[0]; x <= box.hi[0]; ++x)
        for (int y = box.lo[1]; y <= box.hi[1]; ++y)
          for (int z = box.lo[2]; z <= box.hi[2]; ++z) bricks.push_back({{8 * x, 8 * y, 8 * z}, body});
    return;
  }
  // Only split at a range boundary. Two long adjacent strips should
  // take one split regardless of how far they extend along the lattice.
  int axis = -1, cut = 0, score = -1;
  for (auto it = begin; it != active; ++it)
    for (int k = 0; k < 3; ++k)
      for (int at : {it->lo[k] - 1, it->hi[k]}) {
        int balance = std::min(at - box.lo[k] + 1, box.hi[k] - at);
        if (balance > 0 && balance > score) {
          axis = k;
          cut = at;
          score = balance;
        }
      }
  require(axis >= 0, "Invalid local tile partition");
  auto left = box;
  left.hi[axis] = cut;
  box.lo[axis] = cut + 1;
  cover(begin, active, left, body, capacity, needed, bricks);
  cover(begin, active, box, body, capacity, needed, bricks);
}
// Compound children carry a margin but no shell flag. Test closure in
// asset space with the same even/odd convention as the device ray test.
// Mesh assets are expanded triangle corners, so compare positions.
bool hasBoundary(const std::vector<float> &xyz) {
  std::set<std::pair<Vec3, Vec3>> edges;
  for (size_t i = 0; i < xyz.size(); i += 9) {
    auto point = [&](int j) {
      auto k = i + 3 * j;
      return Vec3{xyz[k], xyz[k + 1], xyz[k + 2]};
    };
    for (int j = 0; j < 3; ++j) {
      auto a = point(j), b = point((j + 1) % 3);
      if (b < a) std::swap(a, b);
      if (a == b) continue;
      auto result = edges.emplace(a, b);
      if (!result.second) edges.erase(result.first);
    }
  }
  return !edges.empty();
}
struct Asset {
  uint32_t kind, first, vertices;
  float pitch;
};
struct Recording {
  Params p{};
  Pages pages;
};
class Service final : public Colliders {
  const Assets &assets;
  ColliderDemand d;
  Limits limits;
  std::vector<Instance> instances;
  std::vector<Id> receivers_;
  std::map<Hash, Asset> shapes;
  uint32_t vertexCount = 0, leaves = 1;
  uint64_t work = 1, face_work = 1;
  mutable uint32_t localCount = 0;
  mutable Recording current;

  void add(Instance a, unsigned depth = 0) {
    auto it = shapes.find(a.hash);
    if (it == shapes.end()) {
      auto shape = decode_shape(assets.at(a.hash));
      if (shape.kind == "EMPTY") return;
      if (shape.kind == "COMPOUND") {
        require(depth < 63 && a.solid.thickness == 0, "Invalid compound depth or shell");
        for (auto &c : shape.children) {
          // Rigid compound translations and child dimensions are already in
          // metres. Only compose the rigid parent frames, never rescale them.
          const auto &q = a.rotation;
          auto p = multiply(multiply(q, {c.P[0], c.P[1], c.P[2], 0}), {-q[0], -q[1], -q[2], q[3]});
          auto rot = multiply(q, c.orient);
          float length = std::hypot(norm({rot[0], rot[1], rot[2]}), rot[3]);
          require(length > 0 && c.margin >= 0, "Invalid compound transform");
          for (auto &v : rot) v /= length;
          Vec3 offset = a.shift;
          for (int i = 0; i < 3; ++i) {
            require(c.scale[i] != 0, "Invalid compound scale");
            offset[i] += p[i];
          }
          add({a.solid, c.shape, c.scale, offset, rot, c.margin}, depth + 1);
        }
        return;
      }
      uint32_t kind = shape.kind == "BOX"           ? 1
                      : shape.kind == "SPHERE"      ? 2
                      : shape.kind == "CAPSULE"     ? 3
                      : shape.kind == "CYLINDER"    ? 4
                      : shape.kind == "CONVEX_HULL" ? 5
                                                    : 6;
      uint64_t n = kind < 5 ? 0 : shape.data.size() / 3 * (kind == 5 ? 6 : 1);
      require(n <= UINT32_MAX - vertexCount, "Too many mesh vertices");
      it = shapes
               .emplace(a.hash, Asset{kind, vertexCount, uint32_t(n),
                                      d.h / largest(a.solid.scale) / largest(a.scale)})
               .first;
      vertexCount += uint32_t(n);
    }
    auto &asset = it->second;
    asset.pitch = std::min(asset.pitch, d.h / largest(a.solid.scale) / largest(a.scale));
    require(asset.pitch > 0 && std::isfinite(asset.pitch), "Invalid local spacing");
    require(!a.solid.thickness || asset.kind == 6, "Only meshes support shells");
    // EMPTY shapes do not have a load slot. Compound children all use
    // their parent's slot, even if the first child was empty.
    if (receivers_.empty() || receivers_.back()!=a.solid.id) receivers_.push_back(a.solid.id);
    instances.push_back(a);
  }

  Recording record(Step &s) const {
    Recording r;
    r.p.h = d.h;
    r.p.leaves = leaves;
    r.p.bodies = uint32_t(instances.size());
    r.p.capacity = d.swept_tiles;
    r.p.pairs = d.pairs;
    r.p.localCount = localCount;
    r.pages.assign(slots, single(view(s, "dummy")));
    unsigned i = 0;
    for (auto name : {"params", "bodies", "geometry", "bricks", "sdf", "frames", "bounds", "scan",
                      "samples", "vertices"})
      r.pages[i++] = single(view(s, name));
    return r;
  }
  uint32_t group_size(Pass op) const {
    // A workgroup cannot be preempted by slicing the dispatch. Bound its
    // serial triangle traversal too. Each round samples four faces with
    // sixteen lanes each. Powers of two keep groups inside a tile.
    uint32_t n = threads;
    if (op == Faces || op == Integrate)
      while (n > 4 && face_work > 65536 / n) n /= 2;
    return n;
  }
  uint32_t batch(Pass op) const {
    uint32_t count = 262144;
    // Bound triangle traversal while amortizing dispatches over simple solids.
    // Keep workgroups tile-aligned for swept coverage reuse.
    if (op == Faces || op == Integrate) {
      auto cost = uint32_t(std::min<uint64_t>(face_work, 16384));
      count = std::min(count, 134217728u / cost) / threads * threads;
    }
    // Point queries traverse one hierarchy per thread. Bound their worst
    // case triangle work like face queries, which run 16 lanes per face.
    // Deforming meshes can reach every triangle, even on very dense assets.
    if (op == Points || op == Stencils || op == Project) {
      // A stencil can test 32 segments. A pinched centre searches
      // up to 64 samples in four directions with three queries each.
      uint32_t probes=op==Stencils ? 33 : op==Project ? 770 : 1;
      count=uint32_t(std::min<uint64_t>(count,134217728u/work/probes));
      // These queries have no shared-memory dependencies. Partial
      // groups may execute just one active lane for large meshes.
      if(count<threads) return std::max(1u,count);
      count=count/threads*threads;
    }
    if (op == Bake || op == SweepBounds) count /= work;
    return std::min<uint64_t>(uint64_t(limits.groups[0]) * group_size(op), std::max(threads, count));
  }
  void dispatch(Step &s, Recording &r, Pass op, uint32_t count, uint32_t base = 0) const {
    static const char *names[] = {"bake", "bounds", "scan", "emit", "pose", "points", "faces", "integrate", "exposure", "stencils", "project"};
    static_assert(sizeof(names)/sizeof(names[0])==PassCount);
    auto &p = r.p;
    p.op = op;
    p.groupFaces = group_size(op);
    while (count) {
      p.count = std::min(count, batch(op));
      p.base = base;
      s.upload(view(s, "params"), {&p, sizeof p});
      Dispatch cmd{op == Faces || op == Integrate ? "collider_faces" : "collider_service",
                    {(p.count + p.groupFaces - 1) / p.groupFaces, 1, 1}, r.pages};
      s.chunks.push_back({std::string("collider.") + names[op], p.count, {std::move(cmd), Barrier{}}});
      count -= p.count;
      base += p.count;
    }
  }
  Recording at(Step &s, float frac) const {
    require(!current.pages.empty() && frac >= 0 && frac <= 1, "Prepare motion before sampling");
    auto r = current;
    r.p.frac = frac;
    dispatch(s, r, Pose, r.p.bodies);
    return r;
  }

 public:
  Service(const Assets &a, const std::vector<Solid> &list, ColliderDemand demand, const Limits &l)
      : assets(a), d(demand), limits(l) {
    require(d.h > 0 && std::isfinite(d.h) && l.bindings >= slots && l.groups[0],
            "Unsupported collider limits");
    std::set<Id> ids;
    for (auto &x : list) {
      require(x.id && ids.insert(x.id).second && x.thickness >= 0 && std::isfinite(x.thickness),
              "Invalid solid");
      for (auto v : x.scale) require(v != 0 && std::isfinite(v), "Invalid scale");
      add({x, x.shape});
    }
    require(instances.size() <= UINT32_MAX / 2, "Too many solids");
    while (leaves < instances.size()) leaves *= 2;
    for (auto &x : instances) {
      uint64_t triangles = shapes.at(x.hash).vertices / 3;
      work += triangles ? triangles : 1;
      // The 4x4 footprint is parallel within a face. Analytic shapes
      // have constant cost, but each segment can scan the whole mesh.
      face_work += triangles ? 16 * triangles : 1;
    }
    plan();
  }
  Plan plan() const override {
    Plan p;
    auto put = [&](const char *name, uint64_t n, uint32_t stride) {
      Array a{std::string("colliders/") + name, std::max<uint64_t>(1, n), stride};
      require(layout(a, limits, 0).pages == 1, "Collider array exceeds device binding range");
      p.push_back(a);
    };
    put("dummy", 1, 128);
    put("params", 1, sizeof(Params));
    put("bodies", instances.size(), sizeof(Body));
    put("geometry", vertexCount, 12);
    put("bricks", d.local_tiles, sizeof(Brick));
    put("sdf", d.local_tiles, 512 * 4);
    // std430 rounds internal vec3 records up to 16-byte alignment.
    put("frames", instances.size(), 128);
    put("bounds", 2ull * leaves, sizeof(SweptBounds));
    auto flows = std::count_if(instances.begin(), instances.end(), [](auto &a) { return a.solid.emitter; });
    if (d.thermal_surfaces) flows = instances.size();
    if (flows) {
      put("emitters", flows, sizeof(SweptBounds));
      p.back().memory = Memory::readback;
    }
    put("scan", 2 * instances.size(), 8);
    put("samples", d.deformation_samples, sizeof(Sample));
    put("vertices", d.deformation_vertices, 12);
    put("origins", d.swept_tiles, 12);
    put("pairs", d.pairs, 4);
    put("status", 4, 4);
    put("count", 1, 4);
    return p;
  }
  ColliderUploads uploads(uint32_t tiles) const override {
    auto bytes = [&](Pass pass, uint64_t n) {
      return sizeof(Params) * ((n + batch(pass) - 1) / batch(pass));
    };
    uint64_t n = instances.size(), levels = 0;
    for (uint64_t k = 1; k < n; k *= 2) ++levels;
    uint64_t hull = 0;
    for (auto &[hash, a] : shapes)
      if (a.kind == 5) hull += 12ull * a.vertices;
    auto pages = [&](uint64_t rows, uint32_t stride) {
      auto per = std::min<uint64_t>(limits.binding_bytes, UINT32_MAX) / stride;
      return rows ? (rows - 1) / per : 0;
    };
    return {hull + n * sizeof(Body) + uint64_t(d.local_tiles) * sizeof(Brick) +
                bytes(Bake, 512ull * d.local_tiles),
            sizeof(Sample) * uint64_t(d.deformation_samples) + bytes(SweepBounds, n) +
                levels * bytes(Scan, n) + bytes(Emit, std::max(1u, std::min(d.pairs, d.swept_tiles))),
            bytes(Pose, n) + bytes(Points, d.points) +
                sizeof(Params) * (pages(d.points, 12) + pages(d.points, 8) + pages(d.points, 4)),
            bytes(Pose, n) + bytes(Faces, 1728ull * tiles) + sizeof(Params) * pages(tiles, 6912)};
  }
  void bake(Step &, const Views &) const override;
  Sweep prepare(Step &, const Motion &) const override;
  void project(Step &s,float frac,float clearance,uint32_t count,
               Page positions,Page drift,Page offsets,Page normals,Page velocities) const override {
    require(count<=d.points && clearance>0,"Invalid contact projection");
    for(auto p:{positions,drift,offsets,normals,velocities})
      require(p.bytes>=12ull*count,"Invalid projection column");
    require(offsets.bytes>=44ull*count,"Incomplete contact manifold");
    auto r=at(s,frac);
    r.p.spacing=clearance;
    r.p.stride=count;
    r.pages[21]=positions;
    r.pages[23]=drift;
    r.pages[24]=offsets;
    r.pages[25]=normals;
    r.pages[26]=velocities;
    dispatch(s,r,Project,count);
  }
  void stencils(Step &s, float frac, float pitch, Page markers, uint32_t count, Page blocked) const override {
    require(count<=d.points && markers.bytes>=32ull*count && blocked.bytes>=4ull*count && pitch>0,
            "Invalid liquid transfer stencil");
    auto r=at(s,frac);
    r.p.spacing=pitch;
    r.pages[21]=markers;
    r.pages[24]=blocked;
    dispatch(s,r,Stencils,count);
  }
  void points(Step &, float, const View &, uint32_t, const Contacts &) const override;
  const std::vector<Id>& receivers() const override { return receivers_; }
  void integrate(Step &, float, const DeviceGrid &, float, const View &, const View *) const override;
  void faces(Step &, float, const DeviceGrid &, const Walls &) const override;
};

void Service::bake(Step &s, const Views &uploaded) const {
  auto r = record(s);
  std::vector<Body> bodies;
  std::vector<Brick> bricks;
  std::map<Hash, Body> cache;
  std::set<Hash> padded, shells;
  for (const auto &a : instances)
    if (a.margin > 0 && shapes.at(a.hash).kind == 6) padded.insert(a.hash);
  uint64_t needed = 0;
  for (const auto &a : instances) {
    auto &asset = shapes.at(a.hash);
    if (!cache.count(a.hash)) {
      auto shape = decode_shape(assets.at(a.hash));
      if (padded.count(a.hash) && hasBoundary(shape.data)) shells.insert(a.hash);
      Body b{};
      b.kind = asset.kind;
      b.axis = shape.axis;
      b.first = asset.first;
      b.pitch = asset.pitch;
      if (b.kind < 5) {
        std::copy(shape.data.begin(), shape.data.end(), b.dimensions.begin());
        b.radius = norm(b.dimensions);
      } else {
        auto &v = shape.data;
        if (asset.kind == 5) {
          std::vector<manifold::vec3> cloud;
          for (size_t i = 0; i < v.size(); i += 3) cloud.push_back({v[i], v[i + 1], v[i + 2]});
          auto hull = manifold::Manifold::Hull(cloud).GetMeshGL();
          v.clear();
          for (auto i : hull.triVerts)
            for (unsigned k = 0; k < 3; ++k) v.push_back(hull.vertProperties[i * hull.numProp + k]);
          require(!v.empty() && v.size() / 3 <= asset.vertices, "Invalid convex hull");
          View dst{{part(r.pages[2], 12ull * b.first, v.size() * 4)},
                   v.size() / 3,
                   12,
                   uint32_t(v.size() / 3)};
          s.upload(dst, {v.data(), v.size() * 4});
        } else {
          transfer(s, uploaded.at(hex(a.hash)), 40, part(r.pages[2], 12ull * b.first, v.size() * 4));
        }
        b.triangles = uint32_t(v.size() / 9);
        Ranges ranges;
        Range bounds{};
        for (size_t i = 0; i < v.size(); i += 9) {
          Key lo{}, hi{};
          for (int j = 0; j < 3; ++j) {
            for (int axis=0;axis<3;++axis)
              b.dimensions[axis]=std::max(b.dimensions[axis],std::abs(v[i+3*j+axis]));
            b.radius = std::max(b.radius, norm({v[i + 3 * j], v[i + 3 * j + 1], v[i + 3 * j + 2]}));
            auto tile = [&](float x) {
              double t = std::floor(double(x) / b.pitch / 8);
              require(t >= INT32_MIN / 8 && t <= INT32_MAX / 8, "Mesh outside lattice");
              return int(t);
            };
            lo[j] = tile(std::min({v[i + j], v[i + j + 3], v[i + j + 6]}));
            hi[j] = tile(std::max({v[i + j], v[i + j + 3], v[i + j + 6]}));
          }
          if (ranges.empty()) bounds = {lo, hi};
          for (int k = 0; k < 3; ++k) {
            bounds.lo[k] = std::min(bounds.lo[k], lo[k]);
            bounds.hi[k] = std::max(bounds.hi[k], hi[k]);
          }
          ranges.push_back({lo, hi});
        }
        b.tiles = uint32_t(bricks.size());
        cover(ranges.begin(), ranges.end(), bounds, uint32_t(bodies.size()), d.local_tiles, needed,
              bricks);
        if (needed > d.local_tiles) bricks.resize(b.tiles);
        b.tileCount = uint32_t(bricks.size()) - b.tiles;
        std::sort(bricks.begin() + b.tiles, bricks.end(),
                  [](const Brick &x, const Brick &y) { return x.key < y.key; });
      }
      cache.emplace(a.hash, b);
    }
    auto b = cache.at(a.hash);
    b.id = a.solid.id;
    b.receiver = bodies.empty() ? 0 : bodies.back().receiver + (bodies.back().id != b.id);
    b.emitter = a.solid.emitter;
    b.thickness = a.solid.thickness;
    b.scale = a.scale;
    b.shift = a.shift;
    b.orientation = a.rotation;
    b.compound = a.hash != a.solid.shape;
    b.margin = a.margin;
    if (b.margin > 0 && shells.count(a.hash)) {
      b.thickness = 2 * b.margin;
      b.margin = 0;
    }
    b.radius = b.radius * largest(a.scale) + norm(a.shift);
    bodies.push_back(b);
  }
  localCount = uint32_t(needed);
  if (!bodies.empty()) s.upload(view(s, "bodies"), {bodies.data(), bodies.size() * sizeof(Body)});
  if (!bricks.empty()) {
    s.upload(view(s, "bricks"), {bricks.data(), bricks.size() * sizeof(Brick)});
    dispatch(s, r, Bake, uint32_t(bricks.size() * 512));
  }
}

Sweep Service::prepare(Step &s, const Motion &m) const {
  require(m.seconds >= 0 && std::isfinite(m.seconds), "Invalid interval");
  auto r = record(s);
  auto &p = r.p;
  p.seconds = m.seconds;
  p.starts = m.start.pieces.count;
  p.ends = m.end.pieces.count;
  p.knots = m.end.knots.count;
  auto bind = [&](unsigned i, const Batch &b, const char *key) {
    if (b.count) {
      auto &v = b.columns.at(key);
      require(v.capacity >= b.count, "Short pose column");
      r.pages[i] = single(v);
    }
  };
  bind(10, m.start.pieces, "id");
  bind(11, m.start.pieces, "P");
  bind(12, m.start.pieces, "orient");
  bind(13, m.end.pieces, "id");
  bind(14, m.end.pieces, "P");
  bind(15, m.end.pieces, "orient");
  bind(16, m.end.pieces, "jump");
  bind(17, m.end.knots, "id");
  bind(18, m.end.knots, "frac");
  bind(19, m.end.knots, "P");
  bind(20, m.end.knots, "orient");
  bind(28, m.start.pieces, "scale");
  bind(29, m.end.pieces, "scale");
  std::vector<Sample> samples;
  uint32_t first = 0;
  require(m.samples.size() <= d.deformation_samples, "Insufficient deformation samples");
  for (auto &a : m.samples) {
    require(a.frac >= 0 && a.frac <= 1 &&
                (samples.empty() || samples.back().id < a.id ||
                 (samples.back().id == a.id && samples.back().frac < a.frac)),
            "Unordered deformation");
    auto it =
        std::find_if(instances.begin(), instances.end(), [&](auto &b) { return a.id == b.solid.id; });
    require(it != instances.end() && it->solid.shape == it->hash, "Unknown deforming mesh");
    auto &asset = shapes.at(it->hash);
    require(asset.kind == 6 && a.vertices.stride == 12 && a.vertices.capacity >= asset.vertices &&
                asset.vertices <= d.deformation_vertices - first,
            "Invalid deformation vertices");
    samples.push_back({a.id, a.frac, first});
    transfer(s, a.vertices, 0, part(r.pages[9], 12ull * first, 12ull * asset.vertices));
    first += asset.vertices;
  }
  p.samples = uint32_t(samples.size());
  if (p.samples) s.upload(view(s, "samples"), {samples.data(), samples.size() * sizeof(Sample)});
  current = r;
  dispatch(s, r, SweepBounds, p.bodies);
  for (p.stride = 1; p.stride < p.bodies; p.stride *= 2) {
    p.scanOut = p.bodies - p.scanIn;
    dispatch(s, r, Scan, p.bodies);
    p.scanIn = p.scanOut;
  }
  auto origins = view(s, "origins");
  auto status = single(view(s, "status"));
  r.pages[24] = single(origins);
  r.pages[25] = single(view(s, "pairs"));
  r.pages[26] = single(view(s, "count"));
  r.pages[27] = status;
  dispatch(s, r, Emit, std::max(1u, std::min(d.swept_tiles, d.pairs)));
  origins.capacity = d.swept_tiles;
  if (!origins.capacity) origins.pages.clear();
  Sweep sweep{{origins, r.pages[26]}, part(status, 12, 4), part(status, 0, 12), {}};
  sweep.obstacles = std::any_of(instances.begin(), instances.end(),
                                [](const auto &a) { return !a.solid.emitter; });
  // Thermal emitters remain obstacles. Their compact swept bounds seed
  // support even when a burning piece leaves the old gas grid.
  if (s.next.count("colliders/emitters")) {
    auto &out = view(s, "emitters");
    auto *mapped = static_cast<const SweptBounds*>(out.mapped.at(0));
    if (d.thermal_surfaces && !instances.empty()) {
      auto bytes = instances.size()*sizeof(SweptBounds);
      auto src = part(r.pages[6], leaves*sizeof(SweptBounds), bytes);
      s.chunks.push_back({"collider.surfaces",1,{Copy{src,part(single(out),0,bytes)}}});
      for (size_t i=0; i<instances.size(); ++i)
        sweep.emitters.emplace_back(instances[i].solid.id,mapped+i);
    } else for (size_t i=0; i<instances.size(); ++i) {
      auto &solid = instances[i].solid;
      if (!solid.emitter) continue;
      auto row = sweep.emitters.size();
      auto src = part(r.pages[6], (leaves+i)*sizeof(SweptBounds), sizeof(SweptBounds));
      auto dst = part(single(out), row*sizeof(SweptBounds), sizeof(SweptBounds));
      s.chunks.push_back({"collider.emitter",1,{Copy{src,dst}}});
      sweep.emitters.emplace_back(solid.id,mapped+row);
    }
  }
  return sweep;
}

void Service::points(Step &s, float frac, const View &positions, uint32_t count,
                     const Contacts &out) const {
  require(count <= d.points, "Too many contact samples");
  auto r = at(s, frac);
  if (out.weights) {
    require(out.emitter && out.corners && out.corners<=out.weights->capacity, "Invalid flow weights");
    auto it=std::find_if(instances.begin(),instances.end(),[&](auto &b){ return b.solid.id==out.emitter; });
    require(it!=instances.end() && shapes.at(it->hash).vertices==out.corners,"Flow weights do not match mesh");
    r.p.corners=out.corners;
    r.pages[23]=single(*out.weights);
  }
  require(out.reach >= 0 && std::isfinite(out.reach), "Invalid contact reach");
  r.p.spacing = out.reach;
  r.p.emitterLo = uint32_t(out.emitter);
  r.p.emitterHi = uint32_t(out.emitter >> 32);
  for (uint32_t base = 0; base < count;) {
    uint32_t n = count - base;
    auto page = [&](unsigned i, const View &v, uint32_t stride) {
      require(v.capacity >= count && v.stride == stride && v.per_page, "Invalid point column");
      n = std::min(n, v.per_page - base % v.per_page);
      r.pages[i] = v.pages.at(base / v.per_page);
      return base - base % v.per_page;
    };
    r.p.offset = page(21, positions, 12);
    r.p.stride = page(24, out.distance, 4);
    r.p.pageBase = page(25, out.normal, 12);
    require(page(26, out.velocity, 12) == r.p.pageBase, "Inconsistent point pages");
    r.p.scanIn = page(27, out.id, out.emitter ? 12 : 8);
    dispatch(s, r, Points, n, base);
    base += n;
  }
}
void Service::integrate(Step &s, float frac, const DeviceGrid &grid, float dt,
                        const View &loads, const View *temperature) const {
  auto r = at(s, frac);
  auto &dir = grid.directory;
  r.p.spacing = grid.h;
  r.p.seconds = dt;
  r.p.corners = temperature != nullptr;
  r.pages[21] = single(dir.keys);
  r.pages[22] = single(dir.lookup);
  r.pages[23] = dir.size;
  r.pages[24] = single(grid.fields.at("pressure"));
  r.p.scanOut = 0;
  if (temperature) r.pages[25] = single(*temperature);
  if (auto it=grid.fields.find("shear"); it!=grid.fields.end()) {
    require(!temperature && it->second.stride==16*face_slots,"Invalid shear field");
    r.pages[25]=single(it->second);
    r.p.scanOut=1;
  }
  r.pages[26] = single(loads);
  // The free surface supplies a physical column source (1/s), including
  // pressure head. Pose has finished reading the knot fractions.
  r.p.scanIn = 0;
  if (auto it = grid.fields.find("incident_source"); it != grid.fields.end()) {
    r.pages[18] = single(it->second);
    r.p.scanIn = it->second.stride / sizeof(float);
  }
  // Reuse the pose position slots for projected flux during integration.
  auto &flux = grid.fields.at("volume");
  constexpr unsigned slots[] = {11,14,19};
  for (size_t i=0;i<flux.pages.size();++i) r.pages[slots[i]]=flux.pages[i];
  auto &coverage = grid.fields.at("fraction");
  for (uint32_t row = 0; row < dir.keys.capacity;) {
    auto n = std::min<uint32_t>(coverage.per_page, dir.keys.capacity - row);
    r.pages[27] = coverage.pages.at(row / coverage.per_page);
    r.p.offset = r.p.pageBase = row;
    dispatch(s, r, Integrate, n * face_slots);
    row += n;
  }
  if (temperature) dispatch(s, r, Exposure, uint32_t(receivers_.size()));
}

void Service::faces(Step &s, float frac, const DeviceGrid &grid, const Walls &out) const {
  auto r = at(s, frac);
  auto &dir = grid.directory;
  auto tiles = dir.keys.capacity;
  if (!tiles) return;
  require(grid.h >= d.h && tiles <= UINT32_MAX / 512, "Invalid grid");
  r.p.spacing = grid.h;
  r.p.stride = out.substep;
  r.pages[21] = single(dir.keys);
  r.pages[22] = single(dir.lookup);
  r.pages[23] = dir.size;
  auto &a = out.solid_frac;
  auto &b = out.solid_vel;
  require(a.capacity >= tiles && b.capacity >= tiles && a.stride == face_slots * 4 &&
              (b.stride == a.stride || b.stride == 3 * a.stride) && a.per_page && a.per_page == b.per_page,
          "Invalid wall columns");
  for (uint32_t row = 0; row < tiles;) {
    auto n = std::min<uint32_t>(a.per_page, uint32_t(tiles - row));
    r.pages[24] = a.pages.at(row / a.per_page);
    r.pages[25] = b.pages.at(row / a.per_page);
    r.p.offset = r.p.pageBase = row;
    r.p.scanOut = b.stride == a.stride ? 0 : n * face_slots;
    dispatch(s, r, Faces, n * face_slots);
    row += n;
  }
}
}  // namespace
gpu::Kernel Colliders::face_kernel() {
  return {"collider_faces", embedded::collider_faces, {threads, 1, 1}, slots};
}
gpu::Kernel Colliders::kernel() {
  return {"collider_service", embedded::collider_service, {threads, 1, 1}, slots};
}

std::unique_ptr<Colliders> colliders(const Assets &a, const std::vector<Solid> &list, ColliderDemand d,
                                     const Limits &l) {
  return std::make_unique<Service>(a, list, d, l);
}
}  // namespace physika::world
