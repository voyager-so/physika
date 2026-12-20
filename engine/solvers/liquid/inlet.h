// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/intent.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace physika::liquid {
using Marker = std::array<float,8>;

struct Section {
  core::Vec3 center;
  float radius;
};

// The longitudinal acceleration stretches a free jet. Scale transverse
// offsets by the inverse square root of the end-to-start speed ratio.
// For a finite aperture the strain time cannot be shorter than the
// time to cross its radius. Blend the two squared time scales so the
// imposed lateral velocity vanishes continuously at stagnation.
inline void flight(Marker &m,core::Vec3 start,Section section,core::Vec3 g,float t) {
  float speed=std::hypot(m[4],m[5],m[6]);
  core::Vec3 dir{};
  float along=0,axial=0;
  for(int a=0;a<3;++a) {
    dir[a]=m[4+a]/speed;
    along+=dir[a]*g[a];
    axial+=dir[a]*(start[a]-section.center[a]);
  }
  double a=std::max(0.f,along),v2=double(speed)*speed;
  double head=a*section.radius;
  float strain=float(a*speed*v2/(v2*v2+head*head));
  // Contraction can lift one side of an oblique jet. Its cost in
  // squared speed is at most |g.radial| * strain * t. Free-flight
  // speed squared is at least 2 * speed * (|g| + along) * t.
  // Bound the rate on both sides of the axis before moving the parcel.
  double lift=0;
  for(int d=0;d<3;++d)
    lift+=double(g[d])*(start[d]-section.center[d]-dir[d]*axial);
  if(lift!=0)
    strain=std::min(strain,float(2.*speed*(std::hypot(g[0],g[1],g[2])+a)/std::abs(lift)));
  float stretch=1+strain*t;
  float scale=1/std::sqrt(stretch);
  double head2=v2, kinetic=0;
  for(int d=0;d<3;++d) {
    float radial=start[d]-section.center[d]-dir[d]*axial;
    float ds=(m[4+d]+.5f*g[d]*t)*t+(scale-1)*radial;
    m[d]=start[d]+ds;
    head2+=2.*g[d]*ds;
    m[4+d]+=g[d]*t-.5f*scale*radial*strain/stretch;
    kinetic+=double(m[4+d])*m[4+d];
  }
  // Convergence redirects the jet. Resolve the tangent speed from
  // Bernoulli head so radial motion spends the same energy as axial flow.
  if(kinetic>0 && strain>0) {
    float factor=float(std::sqrt(std::max(0.,head2)/kinetic));
    for(int d=0;d<3;++d) m[4+d]*=factor;
  }
}
}
