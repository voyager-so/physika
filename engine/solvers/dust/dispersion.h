// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "event.h"

namespace physika::dust {
// Orient the random lobes and shear waves with gravity. The transverse
// reference fixes their phase. With no gravity, there is no upward bias.
struct Dispersion {
  XYZ x{1,0,0}, y{0,1,0}, z{0,0,1}, lift{};
  static float dot(XYZ a, XYZ b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
  static XYZ cross(XYZ a, XYZ b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
  }
  explicit Dispersion(const float *gravity) {
    float g = std::hypot(gravity[0], gravity[1], gravity[2]);
    if (!g) return;
    for (int i=0; i<3; ++i) lift[i] = z[i] = -gravity[i]/g;
    y = cross(z, std::abs(z[0]) < .99f ? x : y);
    float n = std::sqrt(dot(y,y));
    for (float &a : y) a /= n;
    x = cross(y,z);
  }
  XYZ local(XYZ v) const { return {dot(v,x), dot(v,y), dot(v,z)}; }
  XYZ world(XYZ v) const {
    XYZ r;
    for (int i=0; i<3; ++i) r[i] = x[i]*v[0]+y[i]*v[1]+z[i]*v[2];
    return r;
  }
};
}
