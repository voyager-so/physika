// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <Jolt/Jolt.h>
#include <cmath>
#include <cfloat>
#include <Jolt/Physics/Collision/Shape/Shape.h>
#include <Jolt/Math/Vec3.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>

namespace physika::dust {
// Hollow casts exclude fraction zero. At large coordinates even the
// separation can round away, so advance at least one representable step.
inline JPH::Vec3 separated(JPH::Vec3 p, JPH::Vec3 n, float distance) {
  JPH::Vec3 target = p + distance * n;
  int axis = n.Abs().GetHighestComponentIndex();
  if (target[axis] == p[axis])
    target.SetComponent(axis, std::nextafter(p[axis], std::copysign(FLT_MAX, n[axis])));
  return target;
}

// Ignore initial overlaps before they can shorten the collector's ray.
struct Crossing final : JPH::ClosestHitCollisionCollector<JPH::CastRayCollector> {
  void AddHit(const JPH::RayCastResult &hit) override {
    if (hit.mFraction > 0) ClosestHitCollisionCollector::AddHit(hit);
  }
};
struct Hit {
  size_t body;
  float fraction;
  JPH::Vec3 point, normal;
};
}
