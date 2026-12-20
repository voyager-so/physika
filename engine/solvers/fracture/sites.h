// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <manifold/manifold.h>
#include <algorithm>
#include <numeric>
#include <vector>

namespace physika::fracture {
using namespace manifold;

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

} // namespace physika::fracture
