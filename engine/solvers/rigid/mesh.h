// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "margin_shape.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <map>
#include <manifold/manifold.h>
#include <optional>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>

namespace physika::rigid {
// Integrate the signed tetrahedra between the surface and a nearby origin.
struct Moments {
  double volume = 0, first[3]{}, second[3][3]{};
  void add(DVec3 a, DVec3 b, DVec3 c) {
    double v = a.Dot(b.Cross(c)) / 6;
    DVec3 sum = a + b + c;
    volume += v;
    for (int i = 0; i < 3; ++i) {
      first[i] += v * sum[i] / 4;
      for (int j = 0; j < 3; ++j)
        second[i][j] += v * (sum[i] * sum[j] + a[i] * a[j] + b[i] * b[j] + c[i] * c[j]) / 20;
    }
  }
  MassProperties unit_mass() const {
    MassProperties m;
    m.mMass = 1;
    auto covariance = [&](int i, int j) {
      return second[i][j] / volume - (first[i] / volume) * (first[j] / volume);
    };
    // Sum only transverse variances. Subtracting a large longitudinal
    // variance from the trace can erase the entire axial moment.
    m.mInertia = Mat44::sIdentity();
    for (int i = 0; i < 3; ++i) {
      int j = (i + 1) % 3, k = (i + 2) % 3;
      m.mInertia(i, i) = float(covariance(j, j) + covariance(k, k));
      m.mInertia(i, j) = m.mInertia(j, i) = float(-covariance(i, j));
    }
    return m;
  }
};

struct Crease {
  Vec3 a, b, axis;
};
struct Face {
  Vec3 a, b, c, normal;
};
using Faces = std::vector<Face>;
struct Part {
  Vec3 mid;
  float size, tolerance;
  Array<Vec3> points;
  RefConst<Shape> shape;
};
using Parts = std::vector<Part>;
constexpr size_t max_parts = 4096;

// A bake launches a fresh engine. Keep the normalized leaf point clouds in
// the extension's private session directory. Never deserialize Jolt objects.
// The hash selects a file only; verify all source bytes before reusing it.
static std::filesystem::path cache_path(std::string_view key) {
#ifdef _WIN32
  auto dir = _wgetenv(L"PHYSIKA_MESH_CACHE");
#else
  auto dir = std::getenv("PHYSIKA_MESH_CACHE");
#endif
  if (!dir || !*dir)
    return {};
  return std::filesystem::path(dir) / std::to_string(std::hash<std::string_view>{}(key));
}

static Shape::ShapeResult build_hull(const Array<Vec3> &points, float tolerance) {
  ConvexHullShapeSettings hull(points, .1f);
  hull.mHullTolerance = std::min(.001f, tolerance * .05f);
  return hull.Create();
}

static bool load_parts(const std::filesystem::path &path, std::string_view key, Parts &parts) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    return false;
  std::string source(key.size(), 0);
  if (!file.read(source.data(), source.size()) || source != key)
    return false;
  uint32_t count;
  if (!file.read(reinterpret_cast<char *>(&count), sizeof(count)) || !count || count > max_parts)
    return false;
  Parts loaded;
  for (uint32_t i = 0; i < count; ++i) {
    float info[5];
    uint32_t n;
    if (!file.read(reinterpret_cast<char *>(info), sizeof(info)) ||
        !file.read(reinterpret_cast<char *>(&n), sizeof(n)) || n < 3 || n > key.size())
      return false;
    if (!(info[3] > 0 && info[4] > 0) || !std::all_of(info, info + 5, [](float v) { return std::isfinite(v); }))
      return false;
    Array<Vec3> points(n);
    if (!file.read(reinterpret_cast<char *>(points.data()), sizeof(Vec3) * n))
      return false;
    for (Vec3 p : points)
      if (!(p.Abs().ReduceMax() <= 1.01f))
        return false;
    auto result = build_hull(points, info[4]);
    if (!result.IsValid())
      return false;
    loaded.push_back({Vec3(info[0], info[1], info[2]), info[3], info[4], std::move(points), result.Get()});
  }
  parts = std::move(loaded);
  return true;
}

static void save_parts(const std::filesystem::path &path, std::string_view key, const Parts &parts) {
  std::ofstream file(path, std::ios::binary);
  if (!file)
    return;
  file.write(key.data(), key.size());
  uint32_t count = uint32_t(parts.size());
  file.write(reinterpret_cast<const char *>(&count), sizeof(count));
  for (auto &part : parts) {
    float info[] = {part.mid[0], part.mid[1], part.mid[2], part.size, part.tolerance};
    uint32_t n = uint32_t(part.points.size());
    file.write(reinterpret_cast<const char *>(info), sizeof(info));
    file.write(reinterpret_cast<const char *>(&n), sizeof(n));
    file.write(reinterpret_cast<const char *>(part.points.data()), sizeof(Vec3) * n);
  }
}

// Bisect along the longest principal direction. Test the original surface
// against the hull, not the volume difference (a narrow tooth gap can have
// almost no volume). Clip crossing triangles so both sides share the cut.
// Normalize each cloud to avoid absolute small-triangle limits in Jolt.
static void partition(const Faces &faces, const std::vector<Crease> &creases, float tolerance, Parts &parts,
                      int depth = 0) {
  if (depth > 48 || parts.size() >= max_parts)
    throw std::runtime_error("mesh too complex");
  AABox bounds;
  for (auto &t : faces) {
    bounds.Encapsulate(t.a);
    bounds.Encapsulate(t.b);
    bounds.Encapsulate(t.c);
  }
  Vec3 mid = bounds.GetCenter();
  float size = bounds.GetExtent().ReduceMax();
  // Below the hull construction tolerance a fragment has no resolvable detail.
  if (size < tolerance * .05f)
    return;
  Array<Vec3> points;
  for (auto &t : faces)
    for (auto p : {t.a, t.b, t.c})
      points.push_back((p - mid) / size);
  auto result = build_hull(points, tolerance / size);
  float error = tolerance / size;
  bool convex = true;
  if (result.IsValid()) {
    auto *shape = static_cast<const ConvexHullShape *>(result.Get().GetPtr());
    auto &planes = shape->GetPlanes();
    for (auto &t : faces) {
      if (!convex)
        break;
      for (auto p : {t.a, t.b, t.c, (t.a + t.b + t.c) / 3, (t.a + t.b) / 2, (t.b + t.c) / 2, (t.c + t.a) / 2}) {
        Vec3 q = (p - mid) / size - shape->GetCenterOfMass();
        float depth = FLT_MAX;
        for (auto &plane : planes) {
          // Ray exit along the surface normal. The nearest plane can be a
          // thin plate's top even in the middle of a deep lateral recess.
          float cosine = plane.GetNormal().Dot(t.normal);
          if (cosine > .01f)
            depth = std::min(depth, -plane.SignedDistance(q) / cosine);
          if (depth <= error)
            break;
        }
        if (depth > error) {
          convex = false;
          break;
        }
      }
    }
    if (convex) {
      parts.push_back({mid, size, error, std::move(points), result.Get()});
      return;
    }
  }
  Vec3 axis = Vec3::sZero();
  for (auto p : points) {
    if (p.LengthSq() > axis.LengthSq())
      axis = p;
  }
  for (int i = 0; i < 5; ++i) {
    Vec3 sum = Vec3::sZero();
    for (auto p : points)
      sum += p * p.Dot(axis);
    axis = sum.NormalizedOr(axis);
  }
  axis = axis.Normalized();
  float low = FLT_MAX, high = -FLT_MAX;
  for (auto &t : faces)
    for (auto p : {t.a, t.b, t.c}) {
      low = std::min(low, p.Dot(axis));
      high = std::max(high, p.Dot(axis));
    }
  float cut = (low + high) / 2;
  float best = (high - low) * .15f;
  for (auto &t : faces)
    for (auto p : {t.a, t.b, t.c}) {
      float d = std::abs(p.Dot(axis) - (low + high) / 2);
      if (d < best) {
        best = d;
        cut = p.Dot(axis);
      }
    }
  // Score long creases and balanced cuts highest. On smooth regions
  // retain the principal-axis split snapped to a nearby vertex.
  float best_score = 0;
  for (auto &e : creases) {
    float dist = std::abs((e.a - mid).Dot(e.axis));
    float span = bounds.GetExtent().Dot(e.axis.Abs());
    if (dist >= span * .9f)
      continue;
    float score = (e.b - e.a).LengthSq() * (1 - dist / span);
    if (score > best_score) {
      float below = 0, above = 0;
      for (auto p : points) {
        float d = (p * size + (mid - e.a)).Dot(e.axis);
        below = std::min(below, d);
        above = std::max(above, d);
      }
      if (std::min(-below, above) < .1f * size)
        continue;
      best_score = score;
      cut = e.a.Dot(e.axis);
      axis = e.axis;
    }
  }
  constexpr float eps = 1e-6f;
  auto distance = [&](Vec3 p) {
    float d = p.Dot(axis) - cut;
    return std::abs(d) < eps * size ? 0.f : d;
  };
  std::vector<Crease> edges[2];
  for (auto e : creases) {
    float x = distance(e.a), y = distance(e.b);
    if (x == 0 && y == 0)
      continue;
    if (x * y < 0) {
      Vec3 p = e.a + (e.b - e.a) * (x / (x - y));
      edges[x > 0].push_back({e.a, p, e.axis});
      edges[y > 0].push_back({p, e.b, e.axis});
    } else
      edges[x + y > 0].push_back(e);
  }
  Faces half[2];
  for (auto &t : faces) {
    Vec3 poly[2][4];
    int count[2]{};
    Vec3 prev = t.c;
    float from = distance(prev);
    for (Vec3 p : {t.a, t.b, t.c}) {
      float to = distance(p);
      if (from * to < 0) {
        Vec3 q = prev + (p - prev) * (from / (from - to));
        for (int s : {0, 1})
          poly[s][count[s]++] = q;
      }
      if (to <= 0)
        poly[0][count[0]++] = p;
      if (to >= 0)
        poly[1][count[1]++] = p;
      prev = p;
      from = to;
    }
    for (int s : {0, 1})
      for (int j = 2; j < count[s]; ++j)
        half[s].push_back({poly[s][0], poly[s][j - 1], poly[s][j], t.normal});
  }
  for (int i : {0, 1})
    if (!half[i].empty())
      partition(half[i], edges[i], tolerance, parts, depth + 1);
}

static RefConst<Shape> active_mesh(const PieceSetup &b, float margin, MassProperties &mass, float &material_mass, bool &integrated,
                                  std::string_view key) {
  const auto &v = b.shape->data;
  auto point = [&](size_t i) { return Vec3(v[i] * b.xf.s[0], v[i + 1] * b.xf.s[1], v[i + 2] * b.xf.s[2]); };
  Moments moments;
  DVec3 origin(point(0));
  Faces faces;
  for (size_t i = 0; i < v.size(); i += 9) {
    Vec3 a = point(i), d = point(i + 3), c = point(i + 6);
    Vec3 n = (d - a).Cross(c - a);
    if (n.IsNearZero(0))
      continue;
    faces.push_back({a, d, c, n.Normalized()});
    moments.add(DVec3(a) - origin, DVec3(d) - origin, DVec3(c) - origin);
  }
  if (faces.empty() || !std::isfinite(moments.volume))
    throw std::runtime_error(std::to_string(b.id) + ": active mesh has no usable triangles");
  // Open or non-manifold surfaces have no solid interior to partition.
  // Their triangles are the convex leaves. Keep Blender's origin and
  // GImpact's equal point masses instead of integrating a fictitious solid.
  auto surface = [&]() -> RefConst<Shape> {
    StaticCompoundShapeSettings triangles;
    // Each recovery ray must start inside its own triangle. The outer
    // offset still puts the body's mass frame at the authored origin.
    for (const auto &t : faces) {
      Vec3 p = (t.a + t.b + t.c) / 3;
      triangles.AddShape(p, Quat::sIdentity(), new MarginShape(t.a-p, t.b-p, t.c-p, margin));
    }
    auto result = triangles.Create();
    if (!result.IsValid()) throw std::runtime_error(std::to_string(b.id) + ": invalid active mesh surface");
    auto squared = b.shape->mean_square;
    if (squared[0] < 0) {
      // A plain triangle list has one vertex per corner.
      squared.fill(0);
      for (size_t i = 0; i < v.size(); ++i) squared[i % 3] += Square(double(v[i])) / (v.size() / 3);
    }
    for (int d = 0; d < 3; ++d) squared[d] *= Square(double(b.xf.s[d]));
    integrated = false;
    material_mass = mass.mMass = 1;
    mass.mInertia = Mat44::sIdentity();
    for (int d = 0; d < 3; ++d)
      mass.mInertia(d, d) = float(squared[(d + 1) % 3] + squared[(d + 2) % 3]);
    return new OffsetCenterOfMassShape(result.Get(), -result.Get()->GetCenterOfMass());
  };
  if (!moments.volume) return surface();
  auto &f = moments.first;
  Vec3 center(origin + DVec3(f[0], f[1], f[2]) / moments.volume);
  mass = moments.unit_mass();
  material_mass = float(std::abs(moments.volume) * 1000);
  StaticCompoundShapeSettings compound;
  Parts parts;
  auto path = cache_path(key);
  if (path.empty() || !load_parts(path, key, parts)) {
    // Pair opposite directed edges by position, even across UV seams.
    // At a sharp reentrant edge, splitting along the interior bisector
    // preserves the two flanks without slicing across the recess.
    using Vertex = std::array<float, 3>;
    std::map<std::pair<Vertex, Vertex>, size_t> edges;
    std::vector<std::pair<size_t, Crease>> creases;
    std::vector<size_t> parent(faces.size());
    auto root = [&](size_t i) {
      while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
      }
      return i;
    };
    bool paired = true;
    size_t pairs = 0;
    auto edge = [&](Vec3 p, Vec3 q, size_t i) {
      Vertex a{p[0], p[1], p[2]}, end{q[0], q[1], q[2]};
      auto it = edges.find({end, a});
      if (it == edges.end()) {
        if (!edges.emplace(std::make_pair(a, end), i).second)
          paired = false;
        return;
      }
      if (it->second == faces.size()) { paired = false; return; }
      parent[root(i)] = root(it->second);
      Vec3 other = faces[it->second].normal, n = faces[i].normal;
      it->second = faces.size();
      ++pairs;
      float turn = other.Cross(n).Dot(q - p);
      if ((moments.volume < 0 ? -turn : turn) > .3f * (q - p).Length())
        creases.push_back({i, {p, q, (other - n).Normalized()}});
    };
    for (size_t i = 0; i < faces.size(); ++i) {
      parent[i] = i;
      const auto &t = faces[i];
      edge(t.a, t.b, i);
      edge(t.b, t.c, i);
      edge(t.c, t.a, i);
    }
    if (!paired || pairs != edges.size()) return surface();

    // A large disconnected solid must neither bridge the space between
    // components nor set the error budget for a thinner neighbour.
    struct Component {
      Faces surface;
      std::optional<manifold::Manifold> region;
      std::vector<Crease> creases;
      AABox bounds;
      double volume = 0, area = 0;
    };
    std::map<size_t, Component> components;
    for (size_t i = 0; i < faces.size(); ++i) {
      if (moments.volume < 0)
        faces[i].normal = -faces[i].normal;
      components[root(i)].surface.push_back(faces[i]);
    }
    for (auto &[i, e] : creases)
      components[root(i)].creases.push_back(e);
    for (auto &[id, component] : components) {
      DVec3 ref(faces[id].a);
      for (auto &t : component.surface) {
        for (auto p : {t.a, t.b, t.c})
          component.bounds.Encapsulate(p);
        DVec3 cross = (DVec3(t.b) - DVec3(t.a)).Cross(DVec3(t.c) - DVec3(t.a));
        component.volume += (DVec3(t.a) - ref).Dot(cross) / 6;
        component.area += cross.Length() / 2;
      }
      if (moments.volume < 0)
        component.volume = -component.volume;
      if (!component.volume)
        return surface();
    }
    // Inward shells bound empty space. Pair each with the smallest
    // enclosing outer surface using its signed solid angle at a sample.
    std::vector<Component *> solids;
    for (auto &[id, component] : components)
      if (component.volume > 0)
        solids.push_back(&component);
    if (solids.size() > max_parts)
      throw std::runtime_error(std::to_string(b.id) + ": too many disconnected mesh solids (limit 4096)");
    std::stable_sort(solids.begin(), solids.end(), [](auto a, auto b) { return a->volume < b->volume; });
    // Bound both rejected boxes and expensive solid-angle evaluations.
    size_t budget = max_parts * max_parts;
    auto charge = [&](size_t work) {
      if (work > budget)
        throw std::runtime_error(std::to_string(b.id) + ": mesh component validation exceeds complexity limit");
      budget -= work;
    };
    std::vector<std::pair<Component *, Component *>> cavities;
    for (auto &[id, hole] : components) {
      if (hole.volume > 0)
        continue;
      Component *owner = nullptr;
      DVec3 sample(faces[id].a);
      for (auto *candidate : solids) {
        charge(1);
        auto &outer = *candidate;
        if (!outer.bounds.Contains(hole.bounds))
          continue;
        charge(outer.surface.size());
        double angle = 0;
        for (auto &t : outer.surface) {
          DVec3 a = DVec3(t.a) - sample, b = DVec3(t.b) - sample, c = DVec3(t.c) - sample;
          double x = a.Length(), y = b.Length(), z = c.Length();
          angle += 2 * std::atan2(a.Dot(b.Cross(c)), x * y * z + a.Dot(b) * z + b.Dot(c) * x + c.Dot(a) * y);
        }
        if (std::abs(angle) > 2 * JPH_PI) {
          owner = &outer;
          break;
        }
      }
      if (!owner)
        return surface();
      cavities.emplace_back(owner, &hole);
    }
    // A shared point is not shared volume. Build indexed solids only for
    // candidates whose boxes overlap in all three dimensions, or cavities.
    using manifold::Manifold;
    auto validate = [&](const Manifold &region) {
      if (region.Status() != Manifold::Error::NoError)
        throw std::runtime_error(std::to_string(b.id) + ": non-manifold active mesh component");
    };
    auto region = [&](Component &part) -> Manifold & {
      if (!part.region) {
        manifold::MeshGL64 mesh;
        std::map<Vertex, size_t> indices;
        bool reverse = (part.volume < 0) != (moments.volume < 0);
        for (auto &t : part.surface) {
          for (Vec3 p : {t.a, reverse ? t.c : t.b, reverse ? t.b : t.c}) {
            Vertex vertex{p[0], p[1], p[2]};
            auto [it, inserted] = indices.emplace(vertex, indices.size());
            if (inserted)
              mesh.vertProperties.insert(mesh.vertProperties.end(), vertex.begin(), vertex.end());
            mesh.triVerts.push_back(it->second);
          }
        }
        part.region.emplace(mesh);
        validate(*part.region);
      }
      return *part.region;
    };
    auto require_empty = [&](const Manifold &intersection) {
      validate(intersection);
      if (intersection.Volume() > 0)
        throw std::runtime_error(std::to_string(b.id) + ": non-manifold active mesh with overlapping components");
    };
    // Check the whole cavity, including against previously removed voids.
    for (auto [owner, inner] : cavities) {
      charge(owner->surface.size() + inner->surface.size());
      auto &outer = region(*owner);
      auto &hole = region(*inner);
      require_empty(hole - outer);
      outer -= hole;
      validate(outer);
      owner->surface.insert(owner->surface.end(), inner->surface.begin(), inner->surface.end());
      owner->creases.insert(owner->creases.end(), inner->creases.begin(), inner->creases.end());
      owner->volume += inner->volume;
      owner->area += inner->area;
    }
    for (size_t i = 0; i < solids.size(); ++i)
      for (size_t j = 0; j < i; ++j) {
        auto &a = *solids[i], &other = *solids[j];
        auto lo = Vec3::sMax(a.bounds.mMin, other.bounds.mMin);
        auto hi = Vec3::sMin(a.bounds.mMax, other.bounds.mMax);
        if ((hi - lo).ReduceMin() <= 0) continue;
        charge(a.surface.size() + other.surface.size());
        require_empty(region(a) ^ region(other));
      }
    try {
      for (auto &[id, component] : components) {
        if (component.volume <= 0)
          continue;
        // V/A approaches half the wall thickness for a thin plate.
        float tolerance =
            std::min(component.bounds.GetExtent().ReduceMax() * .02f, float(component.volume / component.area));
        partition(component.surface, component.creases, tolerance, parts);
      }
    } catch (const std::runtime_error &e) {
      throw std::runtime_error(std::to_string(b.id) + ": " + e.what());
    }
    if (!path.empty() && !parts.empty())
      save_parts(path, key, parts);
  }
  if (parts.empty())
    throw std::runtime_error(std::to_string(b.id) + ": no solid mesh pieces");
  for (auto &piece : parts) {
    auto part = piece.shape;
    if (margin > 0)
      part = new MarginShape(static_cast<const ConvexHullShape *>(part.GetPtr()), margin / piece.size);
    compound.AddShape(piece.mid, Quat::sIdentity(), new ScaledShape(part, Vec3::sReplicate(piece.size)));
  }
  auto r = compound.Create();
  if (!r.IsValid())
    throw std::runtime_error(std::to_string(b.id) + ": invalid mesh compound");
  if (!std::isfinite(r.Get()->GetCenterOfMass().Abs().ReduceMax()))
    throw std::runtime_error(std::to_string(b.id) + ": collision compound centre exceeds solver precision");
  return new OffsetCenterOfMassShape(r.Get(), center - r.Get()->GetCenterOfMass());
}
} // namespace physika::rigid
