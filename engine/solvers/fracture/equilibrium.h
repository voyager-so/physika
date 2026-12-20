// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <Jolt/Jolt.h>
#include <array>
#include <stdexcept>
#include <map>
#include <queue>
#include <vector>

namespace physika::fracture {
// Small-displacement elasticity on the intact graph. Each node has a
// translation and rotation at its joint centroid. B maps those to the joint.
// Minimize strain energy sum k |Ba ua - Bb ub|² / 2 minus external work,
// with angular components weighted by the section radius of gyration.
// The resulting section forces balance both force and moment on every node.
struct Equilibrium {
  using Vector = std::array<double, 6>;
  struct Block {
    Vector m[6]{};
    void add_product(const Block& a, const Block& b, double sign) {
      // Accumulate one row locally so the six independent columns stay
      // in registers without changing the summation order within a column.
      for (int i = 0; i < 6; ++i) {
        Vector row = m[i];
        for (int k = 0; k < 6; ++k) {
          double scale = sign * a.m[i][k];
          for (int j = 0; j < 6; ++j) row[j] += scale * b.m[k][j];
        }
        m[i] = row;
      }
    }
    Block transpose() const {
      Block t;
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) t.m[i][j] = m[j][i];
      return t;
    }
    Vector apply(const Vector& x) const {
      Vector y{};
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) y[i] += m[i][j] * x[j];
      return y;
    }
    Block inverse() const {
      Block a = *this, inv;
      for (int i = 0; i < 6; ++i) inv.m[i][i] = 1;
      for (int k = 0; k < 6; ++k) {
        // A point with coincident anchors has no rotational stiffness.
        // Project out exactly absent angular rows before inversion. A
        // nonzero row that loses its pivot still signals poor conditioning.
        if (k >= 3 && m[k][k] == 0) {
          bool absent = true;
          for (int j = 0; j < 6; ++j) absent &= m[k][j] == 0 && m[j][k] == 0;
          if (absent) {
            inv.m[k][k] = 0;
            continue;
          }
        }
        if (!(a.m[k][k] > 0))
          throw std::runtime_error("Ill-conditioned bond network, check joint positions and strength ratios");
        double scale = 1 / a.m[k][k];
        for (int j = 0; j < 6; ++j) {
          a.m[k][j] *= scale;
          inv.m[k][j] *= scale;
        }
        for (int i = 0; i < 6; ++i) if (i != k) {
          double v = a.m[i][k];
          for (int j = 0; j < 6; ++j) {
            a.m[i][j] -= v * a.m[k][j];
            inv.m[i][j] -= v * inv.m[k][j];
          }
        }
      }
      return inv;
    }
  };
  struct Link { unsigned i; Block weight; };
  struct Row { unsigned i; Block inverse; size_t begin, end; };
  std::vector<Link> links;
  std::vector<Row> rows;
  using Graph = std::vector<std::map<unsigned, Block>>;

  static Block arm(JPH::Vec3 r) {
    Block b;
    for (int i = 0; i < 6; ++i) b.m[i][i] = 1;
    for (int i = 0; i < 3; ++i) {
      b.m[i][3+(i+1)%3] = r[(i+2)%3];
      b.m[i][3+(i+2)%3] = -r[(i+1)%3];
    }
    return b;
  }
  static void connect(Graph& g, unsigned a, unsigned b, JPH::Vec3 ra, JPH::Vec3 rb,
                      double k, double radius2) {
    Block x = arm(ra), y = arm(rb);
    auto side = [&](unsigned i, unsigned j, const Block& p, const Block& q) {
      if (i == g.size()) return;
      Block t = p.transpose();
      for (auto& row : t.m)
        for (int c = 0; c < 6; ++c) row[c] *= c < 3 ? k : k * radius2;
      g[i][i].add_product(t, p, 1);
      if (j < g.size()) g[i][j].add_product(t, q, -1);
    };
    side(a,b,x,y);
    side(b,a,y,x);
  }

  // Static condensation, smallest degree first to limit fill. Cache the
  // block LDLᵀ factors for subsequent substeps until connectivity changes.
  void factor(Graph& g) {
    using Key = std::pair<size_t, unsigned>;
    std::priority_queue<Key, std::vector<Key>, std::greater<Key>> queue;
    for (unsigned i = 0; i < g.size(); ++i) queue.emplace(g[i].size(), i);
    while (!queue.empty()) {
      auto [degree, i] = queue.top();
      queue.pop();
      auto& star = g[i];
      if (degree != star.size() || star.empty()) continue;
      Block inv = star.at(i).inverse();
      star.erase(i);
      rows.push_back({i, inv, links.size(), links.size() + star.size()});
      for (auto& [j, k] : star) {
        Block weight;
        weight.add_product(inv, k, -1);
        links.push_back({j, weight});
        g[j].erase(i);
        Block t = weight.transpose();
        for (auto& [l, w] : star) g[j][l].add_product(t, w, 1);
        queue.emplace(g[j].size(), j);
      }
      star.clear();
    }
  }

  void solve(std::vector<Vector>& x) const {
    for (auto& row : rows) {
      auto& v = x[row.i];
      for (size_t k = row.begin; k < row.end; ++k) {
        auto& l = links[k];
        auto& y = x[l.i];
        for (int i = 0; i < 6; ++i)
          for (int j = 0; j < 6; ++j) y[j] += v[i] * l.weight.m[i][j];
      }
      v = row.inverse.apply(v);
    }
    x.back() = {};
    for (auto it = rows.rbegin(); it != rows.rend(); ++it)
      for (size_t k = it->begin; k < it->end; ++k) {
        auto& l = links[k];
        Vector y = l.weight.apply(x[l.i]);
        for (int j = 0; j < 6; ++j) x[it->i][j] += y[j];
      }
  }
};
}  // namespace physika::fracture
