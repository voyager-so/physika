// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <Jolt/Jolt.h>
#include <Jolt/Math/DVec3.h>
#include <cfloat>
#include <cmath>

// Match Jolt's treatment of the optimizer's inlining decisions.
JPH_SUPPRESS_WARNING_PUSH
JPH_MSVC_SUPPRESS_WARNING(4710)
namespace physika::rigid {
// Signed volume (x-o) x (y-o) . (z-w). All inputs are binary32.
// Use the same oriented volume for edge sides and distance to the plane.
inline double volume(JPH::DVec3 x, JPH::DVec3 y, JPH::DVec3 o, JPH::DVec3 z, JPH::DVec3 w) {
  using JPH::DVec3;
  DVec3 a = x - o, b = y - o, c = z - w;
  double value = a.Cross(b).Dot(c);
  DVec3 u = a.Abs(), v = b.Abs();
  DVec3 magnitude(u.GetY() * v.GetZ() + u.GetZ() * v.GetY(),
                  u.GetZ() * v.GetX() + u.GetX() * v.GetZ(),
                  u.GetX() * v.GetY() + u.GetY() * v.GetX());
  // At most eight roundings per term, each at half epsilon. Allow
  // for rounding of the bound itself. Zero magnitude is exact.
  double scale = magnitude.Dot(c.Abs());
  if (scale == 0 || std::abs(value) > 5 * DBL_EPSILON * scale) return value;

  // Cancellation can hide a crossing or invent one. Accumulate the
  // unshifted products in a nonoverlapping expansion, low parts first.
  // Six determinants, six products each, two doubles per product.
  double parts[72];
  int count = 0;
  auto add = [&](double term) {
    int out = 0;
    for (int i = 0; i < count; ++i) {
      // Error-free TwoSum, retaining the roundoff for the next term.
      double sum = term + parts[i];
      double hi = sum - term;
      double lo = (term - (sum - hi)) + (parts[i] - hi);
      if (lo != 0) parts[out++] = lo;
      term = sum;
    }
    if (term != 0) parts[out++] = term;
    count = out;
  };
  auto product = [&](double pair, double factor) {
    // The product of two original floats is exact in double.
    double high = pair * factor;
    add(std::fma(pair, factor, -high));
    add(high);
  };
  auto triple = [&](DVec3 p, DVec3 q, DVec3 r) {
    for (JPH::uint i = 0; i < 3; ++i) {
      JPH::uint j = (i + 1) % 3, k = (i + 2) % 3;
      product(p[j] * q[k], r[i]);
      product(p[k] * q[j], -r[i]);
    }
  };
  // (x-o) x (y-o) = x x y + y x o + o x x.
  triple(x, y, z);
  triple(y, o, z);
  triple(o, x, z);
  triple(y, x, w);
  triple(o, y, w);
  triple(x, o, w);
  double result = 0;
  for (int i = 0; i < count; ++i) result += parts[i];
  return result;
}

// Each shared edge uses only its endpoints. Reversing it reverses
// the sign. For an interior hit the three volumes have the same sign,
// so their sum gives the plane denominator without cancellation.
inline float mesh_ray(JPH::Vec3 origin, JPH::Vec3 direction, JPH::Vec3 v0, JPH::Vec3 v1, JPH::Vec3 v2) {
  using JPH::DVec3;
  DVec3 o(origin), d(direction), a(v0), b(v1), c(v2);
  auto edge = [&](DVec3 x, DVec3 y) { return volume(x, y, o, d, DVec3::sZero()); };
  double ab = edge(a, b), bc = edge(b, c), ca = edge(c, a);
  bool negative = ab < 0 || bc < 0 || ca < 0;
  bool positive = ab > 0 || bc > 0 || ca > 0;
  if (negative == positive) return FLT_MAX;
  double t = volume(b, c, a, a, o) / (ab + bc + ca);
  return t < 0 ? FLT_MAX : float(t);
}
} // namespace physika::rigid
JPH_SUPPRESS_WARNING_POP
