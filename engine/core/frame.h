// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "grid.h"

namespace physika::core {
enum class Up { Y, Z };
using Quat = std::array<float, 4>;
struct Frame {
  Up from, to;
  Vec3 vector(Vec3) const;
  std::array<double, 3> origin(std::array<double, 3>) const;
  Vec3 scale(Vec3) const;
  Quat rotation(Quat) const;
  Key voxel(Key) const;
  std::array<float, 9> tensor(std::array<float, 9>) const;
  std::array<Vec3, 2> limits(Vec3 lower, Vec3 upper) const;
};
} // namespace physika::core
