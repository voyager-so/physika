// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sites.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace physika::fracture {
namespace {
struct Triangle {
  vec3 a, b, c;

  double distance2(vec3 p) const {
    vec3 n = cross(b-a, c-a);
    double best = INFINITY;
    bool inside = true;
    auto edge = [&](vec3 x, vec3 y) {
      vec3 e = y-x, v = p-x;
      if (dot(cross(e, v), n) < 0) inside = false;
      vec3 d = v - e * (dot(e,e) ? std::clamp(dot(v,e)/dot(e,e), 0., 1.) : 0.);
      best = std::min(best, dot(d,d));
    };
    edge(a,b);
    edge(b,c);
    edge(c,a);
    double h = dot(p-a,n);
    return inside && dot(n,n) ? h*h/dot(n,n) : best;
  }
};

struct Skin {
  std::vector<Triangle> faces;
  std::vector<vec3> centres;
  Sites tree;

  static std::vector<vec3> centroids(const std::vector<Triangle>& faces) {
    std::vector<vec3> result;
    for (auto& t : faces) result.push_back((t.a+t.b+t.c)/3.);
    return result;
  }

  Skin(std::vector<Triangle> mesh) : faces(std::move(mesh)), centres(centroids(faces)), tree(centres, vec3(1.)) {
    for (auto& node : tree.nodes) {
      if (node.site < 0) {
        node.bounds = tree.nodes[node.left].bounds.Union(tree.nodes[node.right].bounds);
      } else {
        auto& t = faces[node.site];
        node.bounds.min = la::min(t.a, la::min(t.b,t.c));
        node.bounds.max = la::max(t.a, la::max(t.b,t.c));
      }
    }
  }

  double distance(vec3 p) const {
    double best = INFINITY;
    auto bound = [&](int i) {
      auto& box = tree.nodes[i].bounds;
      vec3 d = la::max(box.min, la::min(p, box.max)) - p;
      return dot(d,d);
    };
    auto visit = [&](auto&& self, int i) -> void {
      auto& node = tree.nodes[i];
      if (node.site >= 0) {
        best = std::min(best, faces[node.site].distance2(p));
        return;
      }
      int a = node.left, b = node.right;
      if (bound(a) > bound(b)) std::swap(a,b);
      if (bound(a) < best) self(self,a);
      if (bound(b) < best) self(self,b);
    };
    visit(visit, int(tree.nodes.size())-1);
    return std::sqrt(best);
  }
};

// Smooth three-channel value noise in the common rest frame. A lattice
// coordinate's hash is independent of piece order and triangle winding.
vec3 noise(vec3 p) {
  vec3 cell(std::floor(p.x), std::floor(p.y), std::floor(p.z)), f = p-cell;
  f = f*f*(vec3(3.)-2.*f);
  vec3 result(0.);
  for (int i = 0; i < 8; ++i) {
    uint32_t h = 0;
    double weight = 1;
    for (int k = 0; k < 3; ++k) {
      int bit = (i >> k) & 1;
      weight *= bit ? f[k] : 1-f[k];
      h = h*0x9e3779b9u + uint32_t(int64_t(std::fmod(cell[k], 4294967296.))+bit);
    }
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    result += (vec3(h&255, (h>>8)&255, (h>>16)&255)/255. - vec3(.5))*weight;
  }
  return result;
}

struct Field {
  double size, depth, frequency, roughness, grain;
  vec3 centre, axis;
  double half;
  vec3 offset(vec3 p) const {
    vec3 sample = p, ray(0.);
    if (grain == 0) {
      vec3 q = p-centre, z = dot(q,axis)*axis;
      ray = normalize(q-z+(.35*size)*axis);
      sample = ray*size+z;
    } else {
      sample += axis*(dot(p,axis)*(1/grain-1));
    }
    vec3 v(0.);
    double total = 0, weight = 1;
    sample *= frequency/size;
    if (!std::isfinite(dot(sample,sample))) throw std::runtime_error("invalid relief coordinates");
    for (int i = 0; i < 4; ++i) {
      v += noise(sample)*weight;
      total += weight;
      weight *= roughness;
      sample *= 2.;
    }
    v /= total;
    if (grain > 1) v += axis*(.85*std::tanh(12*v.x));
    if (grain == 0) {
      double phase = length(p-centre-axis*half)*6.5/size;
      double crest = 1-std::abs(std::sin(phase));
      v = (cross(ray,axis)+v)*(crest*crest);
    }
    return v*(size*depth);
  }
};

struct Face { int source, a, b, c; };
struct Patch {
  std::vector<vec3> points;
  std::vector<Face> faces;

  void split(bool first) {
    std::unordered_map<uint64_t,int> edges;
    auto key = [](int a, int b) {
      return (uint64_t(std::min(a,b)) << 32) | uint32_t(std::max(a,b));
    };
    auto midpoint = [&](int a, int b) {
      auto [it, fresh] = edges.emplace(key(a,b), int(points.size()));
      if (fresh) points.push_back((points[a]+points[b])*.5);
      return it->second;
    };
    std::vector<Face> next;
    if (faces.size() > size_t(INT32_MAX)/(first ? 6 : 4))
      throw std::runtime_error("render mesh too large, reduce detail");
    next.reserve(faces.size()*(first ? 6 : 4));
    for (auto [s,a,b,c] : faces) {
      if (s >= 0) continue;
      int x = midpoint(a,b), y = midpoint(b,c), z = midpoint(c,a);
      if (first) {
        // A centre sample gives even a single triangle with three pinned
        // edges relief at level one. Matched faces have b and c swapped.
        int m = int(points.size());
        points.push_back((points[a]+(points[b]+points[c]))/3.);
        next.insert(next.end(), {{s,a,x,m},{s,x,b,m},{s,b,y,m},{s,y,c,m},{s,c,z,m},{s,z,a,m}});
      } else {
        next.insert(next.end(), {{s,a,x,z},{s,b,y,x},{s,c,z,y},{s,x,y,z}});
      }
    }
    // Exterior faces stay flat. Split only edges shared with a cut,
    // preserving a closed, indexed mesh without refining the whole skin.
    for (auto face : faces) {
      auto [s,a,b,c] = face;
      if (s < 0) continue;
      int ring[6], n = 0;
      auto add = [&](int x, int y) {
        ring[n++] = x;
        auto it = edges.find(key(x,y));
        if (it != edges.end()) ring[n++] = it->second;
      };
      add(a,b);
      add(b,c);
      add(c,a);
      if (n == 3) next.push_back(face);
      else {
        int m = int(points.size());
        points.push_back((points[a]+points[b]+points[c])/3.);
        for (int j = 0; j < n; ++j) next.push_back({s,ring[j],ring[(j+1)%n],m});
      }
    }
    faces.swap(next);
  }
};

template<class T> std::vector<T> read_array(int n) {
  if (n <= 0 || n > 20000000) throw std::runtime_error("invalid surface size");
  std::vector<T> data(n);
  std::cin.read(reinterpret_cast<char*>(data.data()), n*sizeof(T));
  return data;
}
template<class T> void write_array(const std::vector<T>& data) {
  std::cout.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(T));
}
} // namespace

int surface() {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  static_assert(sizeof(vec3)==24 && sizeof(Triangle)==72 && sizeof(Face)==16 && sizeof(Field)==96);
  std::cin.exceptions(std::ios::failbit | std::ios::badbit);
  std::cout.exceptions(std::ios::failbit | std::ios::badbit);
  auto header = read_array<int>(3);
  int level = header[0];
  if (level < 1 || level > 6 || header[2] < 1 || header[2] > 50000) throw std::runtime_error("invalid surface detail");
  auto field = read_array<Field>(1)[0];
  Skin skin(read_array<Triangle>(header[1]));
  for (int i = 0; i < header[2]; ++i) {
    auto sizes = read_array<int>(2);
    Patch patch{read_array<vec3>(sizes[0]), read_array<Face>(sizes[1])};
    for (auto f : patch.faces)
      if (std::min({f.a,f.b,f.c}) < 0 || std::max({f.a,f.b,f.c}) >= sizes[0])
        throw std::runtime_error("invalid surface index");
    for (int j = 0; j < level; ++j) patch.split(j == 0);
    write_array<int>({int(patch.points.size()), int(patch.faces.size())});
    write_array(patch.points);
    std::vector<bool> pinned(patch.points.size());
    for (auto f : patch.faces)
      if (f.source >= 0) pinned[f.a] = pinned[f.b] = pinned[f.c] = true;
    for (size_t j = 0; j < patch.points.size(); ++j) {
      if (pinned[j]) continue;
      auto& p = patch.points[j];
      vec3 v = field.offset(p);
      double d = skin.distance(p);
      if (d > 0) p += v*(d/(d+length(v)));
    }
    write_array(patch.points);
    write_array(patch.faces);
  }
  return 0;
}
} // namespace physika::fracture
