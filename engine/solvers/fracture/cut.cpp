// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sites.h"
#include "impact.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

namespace physika::fracture {
using namespace manifold;

struct Plane {
  int neighbor;
  vec3 normal;
  double offset;
  double distance(vec3 p) const { return dot(normal, p) - offset; }
};

struct Shard {
  int id;
  double volume;
  MeshGL64 mesh;
};

struct Cell {
  Manifold region;
  std::vector<Plane> cuts;
  std::vector<Shard> shards;
};

// Each cut triangle lies wholly on one opposing component. Its interior
// point is unambiguous even if the two sides triangulate a patch differently.
template<class Visit>
static void section(const MeshGL64& mesh, const Plane& plane, double eps, uint32_t source, Visit visit) {
  for (size_t r = 0; r < mesh.runOriginalID.size(); ++r) {
    if (mesh.runOriginalID[r] == source) continue;
    for (size_t k = mesh.runIndex[r]; k < mesh.runIndex[r + 1]; k += 3) {
      auto vertex = [&](int i) { return mesh.GetVertPos(mesh.triVerts[k + i]); };
      vec3 a = vertex(0), b = vertex(1), c = vertex(2);
      if (std::abs(plane.distance(a)) < eps && std::abs(plane.distance(b)) < eps &&
          std::abs(plane.distance(c)) < eps)
        visit(a, b, c);
    }
  }
}

static int opposite(const Cell& cell, const Plane& plane, vec3 p, double eps, uint32_t source) {
  if (cell.shards.size() == 1) return cell.shards.front().id;
  // The opposite face points along the retained half-space normal.
  for (auto& shard : cell.shards) {
    bool inside = false;
    section(shard.mesh, plane, eps, source, [&](vec3 a, vec3 b, vec3 c) {
      auto left = [&](vec3 u, vec3 v) {
        return dot(cross(v-u, p-u), plane.normal) >= -eps * .001 * length(v-u);
      };
      inside |= left(a,b) && left(b,c) && left(c,a);
    });
    if (inside) return shard.id;
  }
  throw std::runtime_error("unmatched fracture interface");
}

// Construct the convex region against a constant-size enclosing box.
// No source vertices participate in the nearest-neighbor search.
static Cell cell(const Manifold& envelope, const Sites& tree, int i, double eps) {
  auto& sites = tree.points;
  vec3 metric = tree.metric;
  using Candidate = std::pair<double, int>;
  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> near;
  auto enqueue = [&](int index) {
    const auto& box = tree.nodes[index].bounds;
    vec3 p = sites[i] * metric;
    vec3 d = la::max(box.min, la::min(p, box.max)) - p;
    near.emplace(dot(d, d), index);
  };
  enqueue(int(tree.nodes.size()) - 1);
  Manifold piece = envelope;
  MeshGL64 mesh = piece.GetMeshGL64();
  std::vector<Plane> cuts;
  double radius2 = 0;
  auto update = [&]() {
    radius2 = 0;
    for (size_t k = 0; k < mesh.NumVert(); ++k) {
      vec3 d = (mesh.GetVertPos(k) - sites[i]) * metric;
      radius2 = std::max(radius2, dot(d, d));
    }
  };
  update();
  while (!near.empty() && near.top().first <= 4 * radius2) {
    auto& node = tree.nodes[near.top().second];
    near.pop();
    if (node.site < 0) {
      enqueue(node.left);
      enqueue(node.right);
      continue;
    }
    int j = node.site;
    if (i == j) continue;
    vec3 n = normalize((sites[i] - sites[j]) * metric * metric);
    Plane plane{j, n, dot(n, (sites[i] + sites[j]) * .5)};
    bool clip = false;
    for (size_t k = 0; k < mesh.NumVert() && !clip; ++k)
      clip = plane.distance(mesh.GetVertPos(k)) < -eps * .01;
    if (!clip) continue;
    piece = piece.TrimByPlane(n, plane.offset);
    if (piece.Status() != Manifold::Error::NoError) throw std::runtime_error("cell clipping failed");
    if (piece.IsEmpty()) return {};
    mesh = piece.GetMeshGL64();
    update();
    if (i < j) cuts.push_back(plane);
  }
  return {piece, std::move(cuts), {}};
}

// Independent clips can land just across a float rounding boundary. Share
// the original double coordinate before Blender converts either side. Search
// across bin edges, but never snap to the grid or merge a pair within a cell.
struct Corners {
  using Key = std::array<long long, 3>;
  struct Entry {
    vec3 point;
    int last;
  };
  vec3 origin;
  double bin;
  std::multimap<Key, Entry> points;

  using Positions = std::set<std::array<double, 3>>;

  vec3 share(vec3 p, int piece, const Positions& original) {
    const double tolerance = bin * .001;  // one tenth of the clipping threshold
    auto key = [&](vec3 q) {
      Key k;
      for (int i = 0; i < 3; ++i) k[i] = std::llround((q[i] - origin[i]) / bin);
      return k;
    };
    Key lo = key(p - vec3(tolerance)), hi = key(p + vec3(tolerance));
    for (auto x = lo[0]; x <= hi[0]; ++x)
      for (auto y = lo[1]; y <= hi[1]; ++y)
        for (auto z = lo[2]; z <= hi[2]; ++z) {
          auto [first, end] = points.equal_range(Key{x, y, z});
          for (; first != end; ++first) {
            auto& entry = first->second;
            auto q = entry.point;
            // Reserve exact matches before borrowing a nearby coordinate.
            if (entry.last != piece && length(q - p) <= tolerance &&
                (length(q - p) == 0 || !original.count({q.x, q.y, q.z}))) {
              entry.last = piece;
              return entry.point;
            }
          }
        }
    points.emplace(key(p), Entry{p, piece});
    return p;
  }
};

static void emit(const Shard& shard, const Cell& cell, const std::vector<Cell>& cells,
                 double eps, uint32_t source, Corners& corners) {
  auto& mesh = shard.mesh;
  int i = shard.id;
  std::cout << "piece " << i << " " << shard.volume << " " << mesh.NumVert();
  Corners::Positions original;
  for (size_t k = 0; k < mesh.NumVert(); ++k) {
    auto p = mesh.GetVertPos(k);
    original.insert({p.x, p.y, p.z});
  }
  for (size_t k = 0; k < mesh.NumVert(); ++k) {
    auto p = corners.share(mesh.GetVertPos(k), i, original);
    std::cout << " " << p.x << " " << p.y << " " << p.z;
  }
  for (size_t r = 0; r < mesh.runOriginalID.size(); ++r)
    for (size_t k = mesh.runIndex[r]; k < mesh.runIndex[r + 1]; k += 3) {
      int triangle = mesh.runOriginalID[r] == source ? int(mesh.faceID[k / 3]) : -1;
      std::cout << " " << triangle << " " << mesh.triVerts[k] << " " << mesh.triVerts[k + 1] << " "
                << mesh.triVerts[k + 2];
    }
  std::cout << "\n";
  for (auto& p : cell.cuts) {
    struct Patch {
      double area = 0;
      vec3 moment = vec3(0.);
    };
    std::map<int, Patch> patches;
    section(mesh, p, eps, source, [&](vec3 a, vec3 b, vec3 c) {
      double area = length(cross(b - a, c - a)) * .5;
      if (area <= 0) return;
      vec3 center = (a + b + c) / 3.;
      auto& patch = patches[opposite(cells[p.neighbor], p, center, eps, source)];
      patch.area += area;
      patch.moment += area * center;
    });
    for (auto& [j, patch] : patches) {
      if (patch.area <= eps * eps) continue;
      auto center = patch.moment / patch.area;
      std::cout << "bond " << i << " " << j << " " << patch.area << " "
                << center.x << " " << center.y << " " << center.z << "\n";
    }
  }
}

int cut() {
  int count, seed, nv, nt;
  std::string style;
  if (!(std::cin >> style >> count >> seed >> nv >> nt) || count < 2 || count > 50000 || nv < 4 || nt < 4 ||
      nv > 10000000 || nt > 20000000 || (style != "WOOD" && style != "GLASS" && style != "CONCRETE"))
    throw std::runtime_error("invalid fracture request");
  MeshGL64 mesh;
  mesh.vertProperties.resize(3 * nv);
  mesh.triVerts.resize(3 * nt);
  for (auto& x : mesh.vertProperties)
    if (!(std::cin >> x) || !std::isfinite(x)) throw std::runtime_error("invalid vertex");
  for (auto& x : mesh.triVerts)
    if (!(std::cin >> x) || x >= size_t(nv)) throw std::runtime_error("invalid triangle");
  uint32_t source = Manifold::ReserveIDs(1);
  mesh.runIndex = {0, mesh.triVerts.size()};
  mesh.runOriginalID = {source};
  mesh.faceID.resize(nt);
  std::iota(mesh.faceID.begin(), mesh.faceID.end(), 0);
  Manifold solid(mesh);
  if (solid.Status() != Manifold::Error::NoError || !(solid.Volume() > 0) || solid.Decompose().size() != 1)
    throw std::runtime_error("select one closed solid with outward normals");
  auto box = solid.BoundingBox();
  vec3 span = box.Size();
  int longest = 0, thinnest = 0;
  for (int i = 1; i < 3; ++i) {
    if (span[i] > span[longest]) longest = i;
    if (span[i] < span[thinnest]) thinnest = i;
  }
  vec3 metric(1.);
  if (style == "WOOD") metric[longest] = .14;
  if (style == "GLASS") metric[thinnest] = 0;
  std::mt19937 rng(seed);
  auto random = [&]() { return (rng() + .5) / 4294967296.; };
  std::vector<vec3> sites;
  for (int i = 0; i < count; ++i) {
    vec3 u;
    for (int k = 0; k < 3; ++k) u[k] = random();
    if (style == "GLASS") {
      // Through-thickness cracks in the pane, densest near its centre.
      int x = (thinnest + 1) % 3, y = (thinnest + 2) % 3;
      double angle = i * 2.399963229728653 + .4 * u[0], r = .49 * std::pow((i + u[1]) / count, 1.4);
      u[thinnest] = .5;
      u[x] = .5 + r * std::cos(angle);
      u[y] = .5 + r * std::sin(angle);
    }
    sites.push_back(box.min + u * span);
  }
  std::cout << std::setprecision(16);
  Sites tree(sites, metric);
  // Reuse the site hierarchy as a bounds tree over the actual cells.
  // Sibling windows overlap. Pad them so their artificial caps can never
  // contribute a face to a final piece, even for through-pane cuts.
  double eps = length(span) * 1e-8;
  Corners corners{box.min, eps, {}};
  vec3 pad(16 * eps);
  auto envelope = Manifold::Cube(span + 2. * pad).Translate(box.min - pad);
  std::vector<Cell> cells(count);
  // Keep all search bounds in metric space until the last query ends.
  for (int i = 0; i < count; ++i) cells[i] = cell(envelope, tree, i, eps);
  for (auto& node : tree.nodes) {
    if (node.site >= 0) {
      node.bounds = cells[node.site].region.BoundingBox();
    } else {
      node.bounds = tree.nodes[node.left].bounds.Union(tree.nodes[node.right].bounds);
    }
  }
  int next = count;
  std::vector<int> order;
  auto visit = [&](auto&& self, int index, const Manifold& parent) -> void {
    auto& node = tree.nodes[index];
    if (!parent.BoundingBox().DoesOverlap(node.bounds)) return;
    if (node.site >= 0) {
      auto& cell = cells[node.site];
      Manifold clipped = parent ^ cell.region;
      if (clipped.Status() != Manifold::Error::NoError) throw std::runtime_error("source clipping failed");
      cell.region = Manifold();
      if (clipped.Volume() <= 0) return;
      order.push_back(node.site);
      for (auto& part : clipped.Decompose()) {
        if (!(part.Volume() > 0)) throw std::runtime_error("invalid shard volume");
        int id = cell.shards.empty() ? node.site : next++;
        cell.shards.push_back({id, part.Volume(), part.GetMeshGL64()});
      }
      return;
    }
    Manifold local = parent;
    if (parent.NumTri() > 128 && !node.bounds.Contains(parent.BoundingBox())) {
      auto window = Manifold::Cube(node.bounds.Size() + 2. * pad).Translate(node.bounds.min - pad);
      local = parent ^ window;
      if (local.Status() != Manifold::Error::NoError) throw std::runtime_error("source subdivision failed");
      if (local.IsEmpty()) return;
    }
    self(self, node.left, local);
    self(self, node.right, local);
  };
  visit(visit, int(tree.nodes.size()) - 1, solid);
  for (int i : order)
    for (auto& shard : cells[i].shards) emit(shard, cells[i], cells, eps, source, corners);
  return 0;
}

// Use one ID for the input, including previously cut faces. Resolve the
// immediate parent triangle through the provenance table after every clip.
static Manifold manifold_of(const Solid &s, uint32_t id) {
  MeshGL64 m;
  m.vertProperties = s.xyz;
  m.triVerts = s.triangles;
  m.runIndex = {0, m.triVerts.size()};
  m.runOriginalID = {id};
  m.faceID.resize(s.source.size());
  std::iota(m.faceID.begin(), m.faceID.end(), 0);
  return Manifold(m);
}

void validate(const Part &s) {
  size_t nv = s->xyz.size()/3, nt = s->triangles.size()/3;
  if (!(s->minimum > 0 && s->stress >= 0 && s->toughness >= 0) ||
      !std::isfinite(s->minimum + s->stress + s->toughness) ||
      nv < 4 || nt < 4 || nv > 10000000 || nt > 20000000)
    throw std::runtime_error("invalid impact material or mesh size");
  s->source.resize(nt);
  std::iota(s->source.begin(), s->source.end(), 0);
  for (auto x : s->xyz)
    if (!(std::abs(x) <= 1e9)) throw std::runtime_error("invalid impact vertex");
  for (auto i : s->triangles)
    if (i >= nv) throw std::runtime_error("invalid impact triangle");
  auto solid = manifold_of(*s, Manifold::ReserveIDs(1));
  if (solid.Status() != Manifold::Error::NoError || !((s->volume = solid.Volume()) > 0) ||
      solid.Decompose().size() != 1) throw std::runtime_error("impact needs one closed outward solid");
}

bool Solid::fails(double impulse, double energy, double width) const {
  // A narrow striker loads a smaller section. A broad support loads
  // the body's own nominal section, as with a whole slab landing flat.
  double edge = std::min(width, std::cbrt(volume));
  double floor = minimum * minimum * minimum;
  return volume >= 2 * floor && impulse * 240 >= stress * edge * edge &&
         energy > toughness * minimum * minimum + .05 * stress * floor;
}

std::vector<Part> partition(const Solid &s, std::array<double, 3> hit, double energy) {
  double floor = s.minimum * s.minimum * s.minimum;
  // New surface costs work per square metre. Share the budget between
  // the crater skin and radial cuts, stopping at the requested resolution.
  double area = energy / std::max(s.toughness, 1e-20);
  // Crushing also consumes bulk work. Integrate a triangular stress
  // response through 10% compression over a hemispherical damage zone.
  constexpr double pi = 3.141592653589793;
  double skin = std::sqrt(area / (12*pi));
  double bulk = std::cbrt(energy / (2*pi/3 * .05 * std::max(s.stress, 1e-20)));
  double radius = std::max(1.4*s.minimum, std::min(skin, bulk));
  auto id = Manifold::ReserveIDs(1);
  auto solid = manifold_of(s, id);
  auto box = solid.BoundingBox();
  auto span = box.Size();
  double eps = length(span) * 1e-8;
  vec3 pad(16 * eps);
  auto envelope = Manifold::Cube(span + 2. * pad).Translate(box.min - pad);
  std::mt19937 rng(s.seed);
  vec3 center(hit[0],hit[1],hit[2]);
  radius = std::min(radius, 2*length(span) + length(center-box.min));
  auto tool = Manifold::Sphere(radius, 12).Translate(center);
  auto [core, shell] = solid.Split(tool);
  if (core.Status() != Manifold::Error::NoError || shell.Status() != Manifold::Error::NoError)
    throw std::runtime_error("crater clipping failed");
  if (core.Volume() < floor) return {};
  auto rest = shell.Decompose();
  // A near-through cut can isolate tiny corners. Include those in
  // the material to repartition, so a stronger hit cannot leave an
  // otherwise breakable body intact just because of a sliver.
  auto undersize = [&](auto &p){ return p.Volume() < floor; };
  if (!rest.empty() && std::all_of(rest.begin(), rest.end(), undersize)) {
    rest.clear();
    core = solid;
  }
  // Never cut away a viable remnant just to absorb a disconnected
  // sliver. Decline cuts that cannot respect the requested resolution.
  if (std::any_of(rest.begin(), rest.end(), undersize)) return {};
  double extent = std::cbrt(core.Volume());
  int count = int(std::min({24., std::floor(core.Volume()/floor),
                            2. + std::floor(std::sqrt(area)/(2*extent))}));
  std::vector<vec3> sites{center};
  // Sample the actual cut surface so thin walls and hollow objects do
  // not waste most seeds on empty space.
  auto vertices = core.GetMeshGL64().vertProperties;
  for (int i = 1; i < count; ++i) {
    size_t j = 3*(rng() % (vertices.size()/3));
    vec3 p(vertices[j], vertices[j+1], vertices[j+2]);
    sites.push_back(center + (.45 + .55 * (rng()/4294967296.)) * (p-center));
  }
  // Absorb tiny cells by repartitioning just the excavated material.
  // Never discard a chip or leave a hole.
  while (!sites.empty()) {
    Sites tree(sites, vec3(1.));
    std::vector<Part> result;
    struct Face { Solid *owner; vec3 a,b,c; double end; };
    std::vector<Face> faces;
    double exposed = 0;
    double volume = 0;
    for (int i = -1; i < int(sites.size()); ++i) {
      auto clipped = i < 0 ? shell : sites.size() == 1 ? core : core ^ cell(envelope, tree, i, eps).region;
      if (clipped.Status() != Manifold::Error::NoError) throw std::runtime_error("impact clipping failed");
      auto parts = i < 0 ? rest : clipped.Decompose();
      if (i < 0 && parts.empty()) continue;
      if (parts.empty() || std::any_of(parts.begin(), parts.end(), [&](auto &p){ return p.Volume() < floor; })) {
        // Keep the impact anchor. Expand a small contact cell by
        // absorbing its nearest neighbour instead of deleting the anchor.
        if (sites.size() == 1) return {};
        auto discard = sites.begin() + i;
        if (!i) discard = std::min_element(sites.begin()+1, sites.end(), [&](auto a, auto b) {
          return length(a - sites.front()) < length(b - sites.front());
        });
        sites.erase(discard);
        result.clear();
        break;
      }
      for (auto &p : parts) {
        auto child = std::make_shared<Solid>();
        child->remainder = i < 0;
        child->minimum = s.minimum;
        child->stress = s.stress;
        child->toughness = s.toughness;
        child->seed = rng();
        volume += child->volume = p.Volume();
        auto mesh = p.GetMeshGL64();
        for (size_t r = 0; r < mesh.runOriginalID.size(); ++r)
          for (size_t k = mesh.runIndex[r]; k < mesh.runIndex[r+1]; k += 3) {
            bool fresh = mesh.runOriginalID[r] != id;
            child->source.push_back(fresh ? -1 : s.source.at(mesh.faceID[k/3]));
            if (!fresh) continue;  // Excludes inherited cuts on a second strike.
            auto vertex = [&](size_t j) {
              auto p = mesh.vertProperties.data() + 3*mesh.triVerts[j];
              return vec3(p[0],p[1],p[2]);
            };
            auto a = vertex(k), b = vertex(k+1), c = vertex(k+2);
            double da = .5*length(cross(b-a,c-a));
            exposed += da;
            faces.push_back({child.get(),a,b,c,exposed});
          }
        child->xyz = std::move(mesh.vertProperties);
        child->triangles = std::move(mesh.triVerts);
        result.push_back(std::move(child));
      }
    }
    if (result.empty()) continue;
    // Equal-area strata across both sides. Reserve the 32nd source for
    // crushing. A low-discrepancy barycentric pair spreads repeated hits
    // on a large triangle without changing the fracture random stream.
    size_t triangle = 0;
    for (int k=0; exposed>0 && k<31; ++k) {
      while (faces[triangle].end < (k+.5)*exposed/31) ++triangle;
      auto &face = faces[triangle];
      double r=std::sqrt(std::fmod((k+1)*.754877666,1.));
      double t=std::fmod((k+1)*.569840291,1.);
      auto p=face.a+r*((1-t)*(face.b-face.a)+t*(face.c-face.a));
      face.owner->fresh_sites.push_back({p[0],p[1],p[2]});
      face.owner->sample_area=exposed/31;
    }
    if (std::abs(volume - s.volume) > s.volume * 1e-5) throw std::runtime_error("impact volume mismatch");
    return result;
  }
  return {};
}
}  // namespace physika::fracture
