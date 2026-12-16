// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Body/MotionProperties.h>

namespace physika::rigid {
// Bullet leaves a zero principal moment locked. Jolt otherwise takes
// its reciprocal or replaces an all-zero tensor with a sphere.
inline void set_principal(JPH::MotionProperties *motion, float mass, JPH::Vec3 diagonal, JPH::Quat rotation) {
  motion->SetInverseMass(1 / mass);
  for (int d = 0; d < 3; ++d)
    diagonal.SetComponent(d, diagonal[d] > 0 ? 1 / diagonal[d] : 0);
  motion->SetInverseInertia(diagonal, rotation);
}

// Set the world-space DOFs on every transition. Use a nonsingular
// temporary tensor while Jolt installs the mask, then supply the exact
// inverse moments for a point or line.
inline void set_mass(JPH::MotionProperties *motion, const JPH::MassProperties &mass, JPH::EAllowedDOFs allowed) {
  auto diagonal = mass.mInertia.GetDiagonal3();
  if (diagonal.ReduceMin() == 0 && (int(allowed) & 0x38)) {
    auto setup = mass;
    setup.mInertia = JPH::Mat44::sIdentity();
    motion->SetMassProperties(allowed, setup);
    set_principal(motion, mass.mMass, diagonal, JPH::Quat::sIdentity());
  } else {
    motion->SetMassProperties(allowed, mass);
  }
}
}  // namespace physika::rigid
