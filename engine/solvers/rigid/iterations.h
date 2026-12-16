// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>

namespace physika::rigid {
inline unsigned velocity_override(const JPH::Shape *shape, unsigned iterations) {
  // Allow contact impulses on thin sheets to converge across a stack.
  return iterations < 20 && shape->GetLocalBounds().GetExtent().ReduceMax() > 50 * shape->GetInnerRadius() ? 20 : 0;
}
}  // namespace physika::rigid
