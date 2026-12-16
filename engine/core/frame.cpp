// SPDX-License-Identifier: MIT OR Apache-2.0
#include "intent.h"

namespace physika::core {
namespace {
template<class T> T rotate(Frame f, T a) {
  if (f.from != f.to) {
    std::swap(a[1], a[2]);
    auto &v = a[f.from == Up::Z ? 2 : 1];
    v = -v;
  }
  return a;
}
}

Vec3 Frame::vector(Vec3 a) const { return rotate(*this, a); }
std::array<double,3> Frame::origin(std::array<double,3> a) const { return rotate(*this, a); }
Quat Frame::rotation(Quat a) const { return rotate(*this, a); }
Key Frame::voxel(Key a) const {
  if (from != to && a[from == Up::Z ? 1 : 2] == INT32_MIN)
    throw Error("core.coordinate", "Voxel reflection overflows", "Move the world origin closer");
  return rotate(*this, a);
}
Vec3 Frame::scale(Vec3 a) const {
  if (from != to) std::swap(a[1], a[2]);
  return a;
}
std::array<float,9> Frame::tensor(std::array<float,9> a) const {
  // R A R^T. Apply the same signed permutation down columns and across rows.
  for (int step : {1,3})
    for (int i = 0; i < 3; ++i) {
      auto p = &a[i*(3/step)];
      auto v = vector({p[0],p[step],p[2*step]});
      for (int j = 0; j < 3; ++j) p[j*step] = v[j];
    }
  return a;
}
std::array<Vec3,2> Frame::limits(Vec3 lo, Vec3 hi) const {
  lo = vector(lo);
  hi = vector(hi);
  if (from != to) {
    int i = from == Up::Z ? 2 : 1;
    std::swap(lo[i], hi[i]);
  }
  return {lo,hi};
}
} // namespace physika::core
