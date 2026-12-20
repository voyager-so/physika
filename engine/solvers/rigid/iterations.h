// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Collision/Shape/Shape.h>

namespace physika::rigid {
// Zero selects the island's wide step budget. Keep authored counts
// explicit even for sleepers that wake during collision detection.
inline unsigned iteration_override(unsigned iterations) {
  return iterations < 256 ? iterations : 0;
}

inline unsigned velocity_override(const JPH::Shape *shape, unsigned iterations) {
  // Allow contact impulses on thin sheets to converge across a stack.
  if (iterations < 20 && shape->GetLocalBounds().GetExtent().ReduceMax() > 50 * shape->GetInnerRadius()) return 20;
  return iteration_override(iterations);
}
}  // namespace physika::rigid
