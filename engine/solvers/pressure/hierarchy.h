// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/sparse.h"
#include <algorithm>
#include <numeric>
#include <unordered_map>

namespace physika::pressure {
using core::absent;
using core::Key;
using Index = uint32_t;
struct Edge {
  Index to;
  float weight;
};
struct Row {
  Index begin, end;
  float diagonal;
  Index parent, first, count;
};
struct Level {
  Index base, size;
  std::vector<Index> colors;
};
struct Hash {
  size_t operator()(const Key &p) const {
    return uint32_t(p[0]) * 73856093u ^ uint32_t(p[1]) * 19349663u ^
           uint32_t(p[2]) * 83492791u;
  }
};
using Map = std::unordered_map<Key, Index, Hash>;
inline Key half(Key p) {
  for (auto &x : p)
    x = (x - int(uint32_t(x) & 1)) / 2;
  return p;
}
struct Hierarchy {
  std::vector<Row> rows;
  std::vector<Edge> edges;
  std::vector<Index> order, children;
  Index rooms = 0;
  std::vector<Level> levels;
  std::vector<std::vector<Index>> sealed;
  // Neighbour tile indices in -x,+x,-y,+y,-z,+z order.
  std::vector<Index> adjacent;
  // Six 8x8 seam planes per tile, including closed faces (moving walls
  // still contribute flux). Shell slots carry the sign in their top bit.
  std::vector<Index> seam, shell;

  void color(Index base, const std::vector<Key> &positions, Index fine) {
    Level l{base, Index(positions.size()), {}};
    for (Index c = 0; c < (fine < positions.size() ? 4u : 2u); ++c) {
      l.colors.push_back(Index(order.size()));
      for (Index i = 0; i < positions.size(); ++i) {
        auto p = positions[i];
        if ((((p[0] ^ p[1] ^ p[2]) & 1) + (i >= fine ? 2u : 0u)) == c)
          order.push_back(base + i);
      }
    }
    l.colors.push_back(Index(order.size()));
    levels.push_back(l);
  }

  // Only positive-to-positive aperture changes preserve component membership
  // and aggregate indices. Recompute each affected row in construction order.
  std::vector<Index> reweight(const float *a, const std::vector<Index> &tiles) {
    Index fine = Index(adjacent.size() / 6) * 512;
    std::vector<Index> dirty;
    auto update = [&](Index i, Index e, float w) {
      if (edges[e].weight == w)
        return;
      edges[e].weight = w;
      dirty.push_back(i);
    };
    for (auto t : tiles) {
      for (Index k = 0; k < 512; ++k) {
        Index i = t * 512 + k, e = rows[i].begin;
        for (Index d = 0; d < 6; ++d) {
          auto axis = d / 2;
          auto face =
              d & 1 ? core::positive_face(t, axis, k, adjacent[6 * t + d])
                    : std::array<Index, 2>{t, core::negative_face(axis, k)};
          float w = a[face[0] * 1728 + face[1]];
          if (w <= 0)
            continue;
          auto other = edges[e].to;
          if (other >= fine && other != absent)
            w *= 2.f / 3;
          if (edges[e].weight != w) {
            update(i, e, w);
            if (other != absent) {
              for (auto f = rows[other].begin; f < rows[other].end; ++f)
                if (edges[f].to == i) {
                  update(other, f, w);
                  break;
                }
            }
          }
          ++e;
        }
      }
    }
    auto unique = [](auto &list) {
      std::sort(list.begin(), list.end());
      list.erase(std::unique(list.begin(), list.end()), list.end());
    };
    unique(dirty);
    std::vector<Index> changed;
    for (size_t l = 0; l < levels.size() && !dirty.empty(); ++l) {
      std::vector<Index> parents;
      for (auto i : dirty) {
        auto &r = rows[i];
        if (l) {
          for (auto e = r.begin; e < r.end; ++e)
            edges[e].weight = 0;
          aggregate(i, l == 1 ? fine : absent, .5f);
        }
        r.diagonal = 0;
        for (auto e = r.begin; e < r.end; ++e)
          r.diagonal += edges[e].weight;
        if (l + 1 < levels.size() && r.parent != absent)
          parents.push_back(r.parent);
      }
      changed.insert(changed.end(), dirty.begin(), dirty.end());
      unique(parents);
      dirty.swap(parents);
    }
    return changed;
  }

  void aggregate(Index i, Index fine, float scale) {
    auto &r = rows[i];
    for (Index k = 0; k < r.count; ++k) {
      auto &child = rows[children[r.first + k]];
      for (auto e = child.begin; e < child.end; ++e) {
        auto j = edges[e].to;
        if (j != absent)
          j = rows[j].parent;
        if (j == i)
          continue;
        auto f = r.begin;
        while (f < r.end && edges[f].to != j)
          ++f;
        if (f == r.end) {
          edges.push_back({j, 0});
          ++r.end;
        }
        float factor = scale;
        if (children[r.first + k] >= fine)
          factor = (edges[e].to == absent || edges[e].to >= fine)
                       ? 1.f
                       : (1 + scale) * .5f;
        else if (edges[e].to != absent && edges[e].to >= fine)
          factor = (1 + scale) * .5f;
        edges[f].weight += edges[e].weight * factor;
      }
    }
  }

  void components() {
    std::vector<bool> seen(rows.size());
    std::vector<Index> queue;
    // Aggregation contracts only connected sets. Exterior reachability
    // therefore survives every contraction, including the 2h air shell.
    // Flood the small bottom graph and propagate open labels down. A
    // parentless component lost its final crossing edge and is sealed.
    for (Index i = levels.back().base; i < rows.size(); ++i)
      for (auto e = rows[i].begin; e < rows[i].end; ++e)
        if (edges[e].to == absent) {
          seen[i] = true;
          queue.push_back(i);
          break;
        }
    for (size_t k = 0; k < queue.size(); ++k) {
      auto &r = rows[queue[k]];
      for (auto e = r.begin; e < r.end; ++e) {
        auto j = edges[e].to;
        if (j != absent && !seen[j]) {
          seen[j] = true;
          queue.push_back(j);
        }
      }
    }
    for (Index i = levels.back().base; i-- > 0;) {
      auto parent = rows[i].parent;
      seen[i] = parent != absent && seen[parent];
    }
    // Preserve the fine BFS order for compensated sealed-room means.
    for (Index i = 0; i < levels.front().size; ++i)
      if (!seen[i] && rows[i].diagonal > 0) {
        bool open = false;
        queue.clear();
        queue.push_back(i);
        seen[i] = true;
        for (size_t k = 0; k < queue.size(); ++k) {
          auto r = rows[queue[k]];
          for (auto e = r.begin; e < r.end; ++e) {
            auto j = edges[e].to;
            if (j == absent)
              open = true;
            else if (!seen[j]) {
              seen[j] = true;
              queue.push_back(j);
            }
          }
        }
        if (!open)
          sealed.push_back(queue);
      }
  }

  // Outside the allocated tiles, solve one shell of 2h control volumes.
  // A fine/coarse interface has centre distance 1.5h and area h^2.
  Hierarchy(const Key *keys, Index tiles, const float *aperture,
            bool exterior = true, float scale = .5f) {
    const Index fine = tiles * 512;
    Map directory, air;
    std::vector<Key> pos(fine);
    for (Index t = 0; t < tiles; ++t)
      directory.emplace(keys[t], t);
    adjacent.resize(tiles * 6);
    seam.resize(tiles * 384, absent);
    auto add = [&](Index j, float w) {
      if (w > 0) {
        edges.push_back({j, w});
        rows.back().diagonal += w;
      }
    };
    std::vector<std::vector<Edge>> back;
    std::vector<std::vector<Index>> slots;
    rows.reserve(fine);
    edges.reserve(size_t(fine) * 7);
    for (Index t = 0; t < tiles; ++t) {
      for (int d = 0; d < 6; ++d) {
        auto p = keys[t];
        auto v = int64_t(p[d / 2]) + ((d & 1) ? 8 : -8);
        if (v < INT32_MIN || v > INT32_MAX) {
          adjacent[t * 6 + d] = absent;
          continue;
        }
        p[d / 2] = int32_t(v);
        auto it = directory.find(p);
        adjacent[6 * t + d] = it == directory.end() ? absent : it->second;
      }
      for (Index k = 0; k < 512; ++k) {
        auto i = t * 512 + k;
        auto p = keys[t];
        for (int a = 0; a < 3; ++a)
          p[a] += int((k >> (3 * a)) & 7);
        pos[i] = p;
        rows.push_back({Index(edges.size()), 0, 0, 0, 0, 0});
        for (Index d = 0; d < 6; ++d) {
          auto a = d / 2, s = 1u << (3 * a);
          bool high = d & 1, border = (k & (7 * s)) == (high ? 7 * s : 0);
          auto other = adjacent[t * 6 + d];
          auto face = high ? core::positive_face(t, a, k, other)
                           : std::array<Index, 2>{t, core::negative_face(a, k)};
          Index plane = (6 * t + d) * 64 + ((k >> (a ? 0 : 3)) & 7) +
                        8 * ((k >> (a == 2 ? 3 : 6)) & 7);
          if (border && other != absent)
            seam[plane] = other * 512 + (k ^ (7 * s));
          float w = aperture[face[0] * 1728 + face[1]];
          if (w <= 0)
            continue;
          if (!border)
            add(high ? i + s : i - s, w);
          else if (other != absent)
            add(other * 512 + (k ^ (7 * s)), w);
          else if (!exterior || (high ? p[a] == INT32_MAX : p[a] == INT32_MIN))
            add(absent, w);
          else {
            auto q = p;
            q[a] += high ? 1 : -1;
            q = half(q);
            auto [it, fresh] = air.emplace(q, Index(pos.size()));
            if (fresh) {
              pos.push_back(q);
              back.emplace_back();
              slots.emplace_back();
            }
            seam[plane] = it->second;
            slots[it->second - fine].push_back((high ? 0x80000000u : 0) |
                                               (face[0] * 1728 + face[1]));
            add(it->second, w * (2.f / 3));
            back[it->second - fine].push_back({i, w * (2.f / 3)});
          }
        }
        rows.back().end = Index(edges.size());
      }
    }
    shell.resize(slots.size() + 1);
    for (Index i = 0; i < slots.size(); ++i) {
      shell[i] = Index(shell.size());
      shell.insert(shell.end(), slots[i].begin(), slots[i].end());
    }
    shell[slots.size()] = Index(shell.size());
    for (Index i = fine; i < pos.size(); ++i) {
      rows.push_back({Index(edges.size()), 0, 0, 0, 0, 0});
      for (auto e : back[i - fine])
        add(e.to, e.weight);
      for (int d = 0; d < 6; ++d) {
        auto q = pos[i];
        q[d / 2] += (d & 1) ? 1 : -1;
        auto it = air.find(q);
        if (it != air.end())
          add(it->second, 2);
        else {
          Key origin = q;
          bool outside = false;
          for (auto &x : origin) {
            if (x < INT32_MIN / 2 || x > INT32_MAX / 2)
              outside = true;
            else
              x = core::tile_origin(2 * x);
          }
          if (outside || !directory.count(origin))
            add(absent, 2);
        }
      }
      rows.back().end = Index(edges.size());
    }
    color(0, pos, fine);
    // Constant prolongation, transpose restriction. Summing crossing
    // conductances gives P^T A P. Area averaging with doubled spacing
    // instead halves this sum in integrated-flux units.
    while (pos.size() > 64 && levels.size() < 12) {
      auto base = levels.back().base, next = Index(rows.size());
      // Children separated by a closed face must not short-circuit
      // through a common coarse pressure, even within a single tile.
      std::vector<Key> coarse;
      for (Index i = base; i < next; ++i) {
        rows[i].parent = absent;
        if (base || i < fine)
          pos[i - base] = half(pos[i - base]);
      }
      std::vector<Index> todo;
      for (Index i = base; i < next; ++i)
        // An isolated solid has no pressure equation. Carrying it up as
        // a singleton at every level would exhaust the hierarchy budget.
        if (rows[i].diagonal > 0 && rows[i].parent == absent) {
          Index parent = next + Index(coarse.size());
          auto q = pos[i - base];
          coarse.push_back(q);
          rows[i].parent = parent;
          todo.clear();
          todo.push_back(i);
          for (size_t k = 0; k < todo.size(); ++k) {
            auto r = rows[todo[k]];
            for (auto e = r.begin; e < r.end; ++e) {
              auto j = edges[e].to;
              if (j != absent && rows[j].parent == absent &&
                  pos[j - base] == q) {
                rows[j].parent = parent;
                todo.push_back(j);
              }
            }
          }
        }
      if (coarse.empty() || coarse.size() == pos.size() ||
          next + coarse.size() > 2ull * fine)
        break;
      rows.resize(next + coarse.size());
      for (Index i = base; i < next; ++i)
        if (rows[i].parent != absent)
          ++rows[rows[i].parent].count;
      for (Index i = next; i < rows.size(); ++i) {
        auto &r = rows[i];
        r.first = Index(children.size());
        children.resize(children.size() + r.count);
        r.count = 0;
      }
      for (Index i = base; i < next; ++i) {
        if (rows[i].parent == absent)
          continue;
        auto &r = rows[rows[i].parent];
        children[r.first + r.count++] = i;
      }
      for (Index i = next; i < rows.size(); ++i) {
        auto &r = rows[i];
        r.begin = Index(edges.size());
        r.end = r.begin;
        aggregate(i, base ? absent : fine, scale);
        for (auto e = r.begin; e < r.end; ++e)
          r.diagonal += edges[e].weight;
      }
      color(next, coarse, Index(coarse.size()));
      pos.swap(coarse);
    }
    components();
    rooms = Index(children.size());
    children.resize(rooms + 2 * sealed.size());
    for (Index k = 0; k < sealed.size(); ++k) {
      children[rooms + 2 * k] = Index(children.size());
      children[rooms + 2 * k + 1] = Index(sealed[k].size());
      children.insert(children.end(), sealed[k].begin(), sealed[k].end());
    }
  }
};
} // namespace physika::pressure
