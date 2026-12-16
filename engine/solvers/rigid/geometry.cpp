// SPDX-License-Identifier: MIT OR Apache-2.0
#include "setup.h"
#include <algorithm>

namespace physika {
float minimum_half_extent(const std::vector<PieceSetup> &bodies) {
  float thinnest = 1e9f;
  auto measure = [&](const PieceSetup &b) {
    if (b.shape->kind == "BOX") thinnest = std::min({thinnest, b.shape->data[0] * b.xf.s[0], b.shape->data[1] * b.xf.s[1], b.shape->data[2] * b.xf.s[2]});
    else if (b.shape->kind == "SPHERE") thinnest = std::min(thinnest, b.radius());
    else if (b.shape->kind == "CAPSULE" || b.shape->kind == "CYLINDER")
      thinnest = std::min({thinnest, b.radius(), b.half_height()});
    else if (b.shape->kind == "CONVEX_HULL") {
      float lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
      for (int k = 0; k < (int)b.shape->data[0]; ++k)
        for (int d = 0; d < 3; ++d) { float v = b.shape->data[1 + 3 * k + d] * b.xf.s[d]; lo[d] = std::min(lo[d], v); hi[d] = std::max(hi[d], v); }
      // Planar hulls have no solid thickness to constrain global tolerances.
      float width = std::min({hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]});
      if (width > 0) thinnest = std::min(thinnest, .5f * width);
    }
  };
  for (auto &b : bodies) if (b.recorded()) {
    if (!b.children) measure(b);
    else for (auto &child : *b.children) measure(child);
  }
  return thinnest;
}
}  // namespace physika
