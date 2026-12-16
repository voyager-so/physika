// SPDX-License-Identifier: MIT OR Apache-2.0
#include <manifold/manifold.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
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

// Compute the shared section after all other half spaces have clipped it.
// Only one side of a bisector emits the bond.
static double section(const MeshGL64& mesh, const Plane& plane, double eps, uint32_t source) {
  double area = 0;
  for (size_t r = 0; r < mesh.runOriginalID.size(); ++r) {
    if (mesh.runOriginalID[r] == source) continue;
    for (size_t k = mesh.runIndex[r]; k < mesh.runIndex[r + 1]; k += 3) {
      auto vertex = [&](int i) { return mesh.GetVertPos(mesh.triVerts[k + i]); };
      vec3 a = vertex(0), b = vertex(1), c = vertex(2);
      if (std::abs(plane.distance(a)) < eps && std::abs(plane.distance(b)) < eps &&
          std::abs(plane.distance(c)) < eps)
        area += length(cross(b - a, c - a)) * .5;
    }
  }
  return area;
}

// Visit nearest cells first. As each half-space trims the piece, discard
// entire subtrees whose bisectors can no longer reach its bounding sphere.
struct Sites {
  struct Node {
    Box bounds;
    int left = -1, right = -1, site = -1;
  };
  const std::vector<vec3>& points;
  vec3 metric;
  std::vector<Node> nodes;

  int build(std::vector<int>& order, int first, int last) {
    Node n;
    for (int i = first; i < last; ++i) {
      vec3 p = points[order[i]] * metric;
      n.bounds.min = la::min(n.bounds.min, p);
      n.bounds.max = la::max(n.bounds.max, p);
    }
    if (last - first == 1)
      n.site = order[first];
    else {
      vec3 size = n.bounds.Size();
      int axis = size.y > size.x ? 1 : 0;
      if (size.z > size[axis]) axis = 2;
      int mid = (first + last) / 2;
      std::nth_element(order.begin() + first, order.begin() + mid, order.begin() + last,
                       [&](int a, int b) { return points[a][axis] < points[b][axis]; });
      n.left = build(order, first, mid);
      n.right = build(order, mid, last);
    }
    nodes.push_back(n);
    return int(nodes.size()) - 1;
  }

  Sites(const std::vector<vec3>& p, vec3 m) : points(p), metric(m) {
    std::vector<int> order(p.size());
    std::iota(order.begin(), order.end(), 0);
    build(order, 0, int(order.size()));
  }
};

struct Cell {
  Manifold region;
  std::vector<Plane> cuts;
};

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
  return {piece, std::move(cuts)};
}

static void emit(const Manifold& solid, const Cell& cell, int i, double eps, uint32_t source) {
  Manifold piece = solid ^ cell.region;
  if (piece.Status() != Manifold::Error::NoError) throw std::runtime_error("source clipping failed");
  if (piece.Volume() <= 0) return;
  auto mesh = piece.GetMeshGL64();
  if (piece.Decompose().size() != 1)
    throw std::runtime_error("disconnected cell: separate loose parts or use more sites");
  std::cout << "piece " << i << " " << piece.Volume() << " " << mesh.NumVert();
  for (double x : mesh.vertProperties) std::cout << " " << x;
  for (size_t r = 0; r < mesh.runOriginalID.size(); ++r)
    for (size_t k = mesh.runIndex[r]; k < mesh.runIndex[r + 1]; k += 3) {
      int triangle = mesh.runOriginalID[r] == source ? int(mesh.faceID[k / 3]) : -1;
      std::cout << " " << triangle << " " << mesh.triVerts[k] << " " << mesh.triVerts[k + 1] << " "
                << mesh.triVerts[k + 2];
    }
  std::cout << "\n";
  for (auto& p : cell.cuts) {
    double area = section(mesh, p, eps, source);
    if (area > eps * eps) std::cout << "bond " << i << " " << p.neighbor << " " << area << "\n";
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
  auto visit = [&](auto&& self, int index, const Manifold& parent) -> void {
    auto& node = tree.nodes[index];
    if (!parent.BoundingBox().DoesOverlap(node.bounds)) return;
    if (node.site >= 0) {
      emit(parent, cells[node.site], node.site, eps, source);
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
  return 0;
}
}  // namespace physika::fracture
