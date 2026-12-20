// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once

#include <Jolt/Physics/Collision/Shape/ConvexShape.h>

JPH_NAMESPACE_BEGIN

// Both inset and outward-rounded hulls own their support points.
// Search four vertices at once,
// retaining the order and dot-product association of Jolt's scalar scan.
class HullSupport final : public ConvexShape::Support {
  struct Block { Vec4 x, y, z; };
  Array<Block> blocks;
  float radius = 0;
  uint vertices = 0;

 public:
  void reset(uint count, float r) {
    vertices = count;
    radius = r;
    blocks.resize((count + 3) / 4);
  }

  void set(uint i, Vec3Arg p) {
    Block &b = blocks[i / 4];
    uint lane = i % 4;
    // Pad a partial block with its first vertex. Ties use the lowest index.
    if (lane == 0)
      b = {Vec4::sReplicate(p.GetX()), Vec4::sReplicate(p.GetY()), Vec4::sReplicate(p.GetZ())};
    else {
      b.x[lane] = p.GetX();
      b.y[lane] = p.GetY();
      b.z[lane] = p.GetZ();
    }
  }

  Vec3 point(uint i) const {
    const Block &b = blocks[i / 4];
    return Vec3(b.x[i % 4], b.y[i % 4], b.z[i % 4]);
  }

  Vec3 GetSupport(Vec3Arg d) const override {
    Vec4 best = Vec4::sReplicate(-FLT_MAX);
    UVec4 index = UVec4::sZero(), lanes(0, 1, 2, 3);
    for (uint i = 0; i < blocks.size(); ++i) {
      const Block &b = blocks[i];
      Vec4 dot = b.x * d.GetX() + b.y * d.GetY() + b.z * d.GetZ();
      auto higher = Vec4::sGreater(dot, best);
      index = UVec4::sSelect(index, lanes, higher);
      best = Vec4::sMax(best, dot);
      lanes += UVec4::sReplicate(4);
    }
    // Reduce the original indices of the tied maxima, not lane numbers.
    auto tied = Vec4::sEquals(best, Vec4::sReplicate(best.ReduceMax()));
    index = UVec4::sSelect(UVec4::sReplicate(~0u), index, tied);
    index = UVec4::sMin(index, index.Swizzle<2, 3, 0, 1>());
    return point(min(index.GetX(), index.GetY()));
  }

  float GetConvexRadius() const override { return radius; }
  uint size() const { return vertices; }
  size_t bytes() const { return blocks.capacity() * sizeof(Block); }
};

JPH_NAMESPACE_END
