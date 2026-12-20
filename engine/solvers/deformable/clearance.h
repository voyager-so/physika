// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solve.h"
#include <algorithm>
#include <array>

namespace physika::deformable::clearance {
using Point = std::array<double, 3>;
using Triangle = std::array<Point, 3>;
using Face = std::array<U, 3>;

inline Point delta(Point a, Point b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline Point cross(Point a, Point b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
inline double dot(Point a, Point b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline Triangle middle(const Triangle &a, const Triangle &b) {
  Triangle result;
  for (U i = 0; i < 3; ++i)
    for (U k = 0; k < 3; ++k)
      result[i][k] = (a[i][k] + b[i][k]) * .5;
  return result;
}

// Separation at the start and strict separation at the end certify (0,1].
// This keeps a touch at t=0 legal only when opening. At float time
// resolution refuse an ambiguous touch rather than publishing a crossing.
inline bool overlaps(const Triangle &a, const Triangle &b, const Triangle &x,
                     const Triangle &y, U depth, bool cull = false) {
  auto separated = [&](Point n) {
    auto gap = [&](const Triangle &p, const Triangle &q) {
      double lo = dot(n, delta(p[0], q[0])), hi = 0;
      for (U i = 1; i < 3; ++i) {
        lo = std::min(lo, dot(n, delta(p[i], q[0])));
        hi = std::max(hi, dot(n, delta(q[i], q[0])));
      }
      return lo - hi;
    };
    return (gap(a, b) >= 0 && gap(x, y) > 0) ||
           (gap(b, a) >= 0 && gap(y, x) > 0);
  };
  auto edges = [](const Triangle &t) -> Triangle {
    return {delta(t[1], t[0]), delta(t[2], t[1]), delta(t[0], t[2])};
  };
  auto u = edges(a), v = edges(b);
  auto n = cross(u[0], u[1]), m = cross(v[0], v[1]);
  if (separated(n) || separated(m))
    return false;
  for (auto e : u)
    for (auto f : v)
      if (separated(cross(e, f)))
        return false;
  // Coplanar triangles also need the in-plane edge normals.
  for (U i = 0; i < 3; ++i)
    if (separated(cross(u[i], m)) || separated(cross(v[i], n)) ||
        separated(cross(v[i], m)))
      return false;
  if (!depth && !cull) return true;
  // A fixed axis can fail even for an opening contact if the target
  // tilts at the instant of contact. Each signed volume relative to
  // its moving plane is cubic. In the Bernstein basis a common sign
  // proves separation throughout (0,1]. A monotone increase from the
  // back can only cross in the allowed direction on a one-sided face.
  auto w = edges(y);
  auto finish = cross(w[0], w[1]);
  auto mix = cross(v[0], w[1]), other = cross(w[0], v[1]);
  for (U k = 0; k < 3; ++k) mix[k] += other[k];
  bool front = true, back = true, opening = cull;
  for (U i = 0; i < 3; ++i) {
    auto r = delta(a[i], b[0]), s = delta(x[i], y[0]);
    double h0 = dot(m, r), h3 = dot(finish, s);
    double h1 = (dot(m, s) + dot(mix, r)) / 3;
    double h2 = (dot(finish, r) + dot(mix, s)) / 3;
    front &= h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 > 0;
    back &= h0 <= 0 && h1 <= 0 && h2 <= 0 && h3 < 0;
    opening &= h0 < 0 && h0 <= h1 && h1 <= h2 && h2 <= h3;
  }
  if (front || back || opening) return false;
  if (!depth) return true;
  auto p = middle(a, x), q = middle(b, y);
  return overlaps(a, b, p, q, depth - 1, cull) ||
         overlaps(p, q, x, y, depth - 1, cull);
}

struct Box {
  Vec3 lo, hi;
  void include(const Box &b) {
    for (U k = 0; k < 3; ++k) {
      lo[k] = std::min(lo[k], b.lo[k]);
      hi[k] = std::max(hi[k], b.hi[k]);
    }
  }
};

// Positive X ray. The half-open projected edges count a shared diagonal
// exactly once and a silhouette zero or twice, independent of winding.
inline bool crosses(Point p, Triangle t) {
  for (auto &a : t)
    a = delta(a, p);
  auto area = [](Point a, Point b) { return a[1] * b[2] - a[2] * b[1]; };
  auto n = cross(delta(t[1], t[0]), delta(t[2], t[0]));
  if (!n[0] || dot(n, t[0]) * n[0] <= 0)
    return false;
  if (n[0] < 0)
    std::swap(t[1], t[2]);
  for (U k = 0; k < 3; ++k) {
    auto a = t[k], b = t[(k + 1) % 3];
    auto h = area(a, b);
    if (h < 0 || (h == 0 && (a[2] > b[2] || (a[2] == b[2] && a[1] > b[1]))))
      return false;
  }
  return true;
}

// Refit the same heap order as the device. At rest test whole faces.
// During motion only the convex hull of the hard pins on each face is
// immovable. One pin reduces the triangle to a point, two to an edge.
inline void check(const Model &model, const std::vector<U> &order,
                  const std::vector<Vec3> &x, const float *solved = nullptr) {
  bool initial = !solved;
  const auto &s = model.surface;
  const auto &p = model.points;
  const auto &next = p.position, &y = initial ? x : next;
  const U m = order.size();
  auto face = [&](U i) -> Face {
    return {s.triangles[3 * i], s.triangles[3 * i + 1], s.triangles[3 * i + 2]};
  };
  auto triangle = [](Face f, const auto &pos) {
    Triangle t;
    for (U k = 0; k < 3; ++k)
      std::copy_n(pos[f[k]].begin(), 3, t[k].begin());
    return t;
  };
  auto bounds = [&](Face f) {
    Box b{x[f[0]], x[f[0]]};
    for (U i : f) {
      b.include({x[i], x[i]});
      if (!initial)
        b.include({y[i], y[i]});
    }
    return b;
  };
  std::vector<Box> tree(2 * m);
  for (U i = 0; i < m; ++i)
    tree[m + i] = bounds(face(order[i]));
  for (U i = m - 1; i; --i) {
    tree[i] = tree[2 * i];
    tree[i].include(tree[2 * i + 1]);
  }
  auto visit = [&](auto &self, U i, Box box, auto &&hit) -> void {
    for (U k = 0; k < 3; ++k)
      if (box.lo[k] > tree[i].hi[k] || box.hi[k] < tree[i].lo[k])
        return;
    if (i >= m)
      hit(order[i - m]);
    else {
      self(self, 2 * i, box, hit);
      self(self, 2 * i + 1, box, hit);
    }
  };
  auto ids = [](Face a) {
    std::string result = std::to_string(a[0]);
    if (a[1] != a[0])
      result += ", " + std::to_string(a[1]);
    if (a[2] != a[0] && a[2] != a[1])
      result += ", " + std::to_string(a[2]);
    return result;
  };
  for (U i = 0; i < m; ++i) {
    Face full = face(i), a = full;
    U sheet = p.owner[a[0]];
    if (!model.isCloth(sheet))
      continue;
    bool prescribed = p.pin[a[0]] && p.pin[a[1]] && p.pin[a[2]];
    // Fully prescribed faces of one sheet are collision geometry for
    // the mobile material. They never consume a mutual self response.
    if (prescribed && s.dynamic.size() == 1)
      continue;
    if (!initial) {
      U pin = UINT32_MAX;
      for (U k : a)
        if (p.pin[k])
          pin = k;
      if (pin == UINT32_MAX)
        continue;
      for (U &k : a)
        if (!p.pin[k])
          k = pin;
    }
    // The sweep only constrains the immovable subset. Check the final
    // face too: competing planes or insufficient clearance around a pin
    // can leave an intersection even when the pins themselves are clear.
    Box query = bounds(a);
    Triangle end{};
    if (!initial) {
      for (U k = 0; k < 3; ++k) {
        Vec3 v;
        std::copy_n(solved + 3 * full[k], 3, v.begin());
        std::copy_n(v.begin(), 3, end[k].begin());
        query.include({v, v});
      }
    }
    visit(visit, 1, query, [&](U j) {
      Face b = face(j);
      U other = p.owner[b[0]];
      bool fixed = p.pin[b[0]] && p.pin[b[1]] && p.pin[b[2]];
      if (sheet == other && (prescribed || !s.materials[sheet].selfGap))
        return;
      if (initial && j <= i && model.isCloth(other) &&
          !(sheet == other && fixed))
        return;
      for (U k : b) {
        if (!initial && !p.pin[k])
          return;
        if (std::find(full.begin(), full.end(), k) != full.end())
          return;
      }
      auto start = triangle(b, x), finish = triangle(b, y);
      if (!overlaps(triangle(a, x), start, triangle(a, y), finish,
                    initial ? 0 : 24, !initial && s.materials[other].backfaceCull) &&
          (initial || !overlaps(end, finish, end, finish, 0)))
        return;
      if (!initial)
        throw core::Error(
            "cloth.pin_conflict",
            "Pin conflict at cloth vertex IDs " + ids(a) +
                " with prescribed face " + ids(b),
            "Move the pins or collider apart, or release these pins.");
      // Exactly coplanar layers have no side unless authored motion
      // unambiguously opens them. A stationary floor gives no such cue.
      auto t = triangle(a, x);
      auto n = cross(delta(t[1], t[0]), delta(t[2], t[0]));
      bool planar = true, above = true, below = true;
      for (auto v : triangle(b, x))
        planar &= dot(n, delta(v, t[0])) == 0;
      for (U u : a)
        for (U v : b) {
          auto d = sub(p.pin[u] ? next[u] : x[u], p.pin[v] ? next[v] : x[v]);
          double opening = dot(n, {d[0], d[1], d[2]});
          above &= opening > 0;
          below &= opening < 0;
        }
      if (planar && (above || below))
        return;
      throw core::Error("cloth.overlap",
                        "Initial overlap between vertices " + ids(a) + " and " +
                            ids(b),
                        "Separate the intersecting faces before baking.");
    });
  }
  if (!initial || s.patches.empty())
    return;
  // With no surface crossings, containment is constant on each connected
  // cloth patch. Keep parity separate for disconnected solid components.
  std::vector<bool> inside(x.size());
  std::vector<U> touched;
  for (U i : s.patches) {
    Box ray{x[i], x[i]};
    ray.hi[0] = tree[1].hi[0];
    auto origin = x[i];
    visit(visit, 1, ray, [&](U j) {
      auto b = face(j);
      U solid = s.closed[b[0]];
      if (solid != UINT32_MAX && !model.isCloth(p.owner[b[0]]) &&
          crosses({origin[0], origin[1], origin[2]}, triangle(b, x))) {
        inside[solid] = !inside[solid];
        touched.push_back(solid);
      }
    });
    for (U j : touched)
      if (inside[j])
        throw core::Error(
            "cloth.overlap",
            "Initial cloth vertex " + std::to_string(i) +
                " is inside the closed collider containing vertex " +
                std::to_string(j),
            "Move the cloth outside the solid before baking.");
    touched.clear();
  }
}
} // namespace physika::deformable::clearance
