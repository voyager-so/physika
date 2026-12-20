// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solve.h"
#include <algorithm>
#include <map>

namespace physika::deformable {
// Traverse face neighbours only. Sewing edges cannot seal a boundary or
// exchange gas. A single ring around each point rules out pinched shells.
void buildChambers(Model &model, const std::vector<Pressure> &settings,
                   const std::vector<U> &diagonal) {
  auto &x = model.points.position;
  auto &owner = model.points.owner;
  auto &nodes = model.points.nodes;
  auto &s = model.surface;
  auto &rows = model.chambers;
  auto fail = [] {
    throw core::Error("cloth.chamber", "Cloth pressure requires closed manifold shells.",
                      "Seal open edges, split pinches and recalculate normals.");
  };
  std::vector<U> vertices, faces;
  if (std::none_of(settings.begin(), settings.end(), [](auto &p) { return p.enabled; })) return;
  std::vector<std::vector<U>> corners(x.size());
  for (U root = 0; root < x.size(); ++root) {
    auto &load = settings[owner[root]];
    if (!load.enabled || nodes[root].chamber) continue;
    vertices.clear();
    faces.clear();
    vertices.push_back(root);
    U id = U(rows.size()) + 1;
    nodes[root].chamber = id;
    for (size_t k = 0; k < vertices.size(); ++k) {
      U i = vertices[k];
      std::map<U, U> ring;
      for (U j = s.offsets[i]; j < s.offsets[i + 1]; ++j) {
        U t = s.incident[j];
        auto f = &s.triangles[3 * t];
        U a = f[0] == i ? 0 : f[1] == i ? 1 : 2;
        U b = f[(a + 1) % 3], c = f[(a + 2) % 3];
        if (!ring.emplace(b, c).second) fail();
        if (!a) faces.push_back(t);
        if (!nodes[b].chamber) {
          nodes[b].chamber = id;
          vertices.push_back(b);
        }
      }
      if (ring.empty()) fail();
      U start = ring.begin()->first, v = start;
      do {
        auto it = ring.find(v);
        if (it == ring.end()) fail();
        v = it->second;
        ring.erase(it);
      } while (v != start);
      if (!ring.empty()) fail();
    }
    std::sort(faces.begin(), faces.end());
    // Average both triangulations of each quad. A single diagonal
    // gives two corners twice the load of the others on a flat panel.
    U begin = s.incident.size();
    double volume = 0;
    auto triangle = [&](U i, U j, U k, U weight) {
      if (load.density != 0) {
        U t = s.incident.size();
        s.incident.insert(s.incident.end(), {i, j, k, weight});
        for (U v : {i, j, k}) corners[v].push_back(t);
      }
      auto a = sub(x[i], x[root]), b = sub(x[j], x[root]), c = sub(x[k], x[root]);
      for (U d = 0; d < 3; ++d) {
        U u = (d + 1) % 3, v = (d + 2) % 3;
        volume += weight * a[d] * (double(b[u]) * c[v] - double(b[v]) * c[u]);
      }
    };
    for (size_t k = 0; k < faces.size(); ++k) {
      U t = faces[k];
      auto f = &s.triangles[3 * t];
      if (diagonal[t] == x.size()) {
        triangle(f[0], f[1], f[2], 2);
        if (load.density == 0)
          for (U j = 0; j < 3; ++j) {
            U b = f[(j + 1) % 3], c = f[(j + 2) % 3];
            corners[f[j]].insert(corners[f[j]].end(), {b, c, c});
          }
      } else {
        if (++k == faces.size() || faces[k] != t + 1) fail();
        U quad[] = {f[0], f[1], f[2], f[5]};
        for (U j = 0; j < 4; ++j) {
          U a = quad[j], b = quad[(j + 1) % 4], c = quad[(j + 2) % 4];
          triangle(a, b, c, 1);
          if (load.density == 0)
            corners[a].insert(corners[a].end(), {b, c, quad[(j + 3) % 4]});
        }
      }
    }
    volume /= 12;
    if (!std::isfinite(float(volume)) || !float(volume)) fail();
    U triangles = (s.incident.size() - begin) / 4;
    U points = s.incident.size();
    s.incident.insert(s.incident.end(), vertices.begin(), vertices.end());
    // Imported material has equal vertex masses. A pin's contribution
    // to mean acceleration is prescribed, independent of chamber load.
    // Estimate the pressure kick dt² P / areal density. Limit it to
    // 1% of the shortest free link, reserving at least one ambient
    // unit for feedback. Include a larger initial custom-volume load.
    float target = load.target < 0 ? float(std::abs(volume)) : load.target;
    const auto &mat = s.materials[owner[root]];
    double feedback = target > 1e-6f ? std::max(1., target / std::abs(volume) - 1.) : 0.;
    double pressure = load.scale * (std::abs(mat.pressure) +
                                    std::min(feedback, std::abs(mat.pressure) + 200.));
    U free = 0;
    for (U i : vertices) {
      if (!model.points.pin[i]) {
        ++free;
        double bound = .01 * mat.density * model.points.spacing[i] * model.fps * model.fps;
        // Unlike the material clock this bound gives a rate directly.
        // Round once, then let the scheduler align it with the sweeps.
        double steps = std::ceil(std::sqrt(pressure / bound));
        // This estimate includes unused feedback even at equilibrium.
        // Saturate it at capacity. Actual inversion still fails the bake.
        model.baseSteps = std::max(model.baseSteps, U(std::min(512., steps)));
      }
      nodes[i].first = s.incident.size();
      s.incident.insert(s.incident.end(), corners[i].begin(), corners[i].end());
      nodes[i].end = s.incident.size();
    }
    U first = model.blocks.size();
    // A uniform load only needs the volume gradient at each point.
    // A density gradient also needs per-triangle hydrostatic moments.
    U width = load.density == 0 ? 16 : 128;
    for (U j = 0; j < std::max(triangles, U(vertices.size())); j += width) {
      U pointCount = j < vertices.size() ? std::min(width, U(vertices.size()) - j) : 0;
      model.blocks.push_back({root, begin + 4 * j, j < triangles ? std::min(width, triangles - j) : 0,
                              points + j, pointCount});
    }
    rows.push_back({root, first, U(model.blocks.size()) - first, U(vertices.size()),
                    target,
                    volume < 0 ? -1.f : 1.f, load.scale, load.density,
                    float(free) / vertices.size()});
  }
}
} // namespace physika::deformable
