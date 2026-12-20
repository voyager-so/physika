// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace physika::smoke::seam {
using V = std::array<float,3>;
inline V minus(V a,V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
inline V cross(V a,V b) {
  return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
inline float dot(V a,V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline float length(V a) { return std::hypot(a[0],a[1],a[2]); }
inline V blend(V a,V b,float t) {
  for (int k=0;k<3;++k) a[k]+=(b[k]-a[k])*t;
  return a;
}

// Split the longest world-space edge. Each centroid carries its triangle's
// share of the measured cut area. Adjacent Gaussian footprints overlap even
// on long, thin cuts. Interpolate both local coordinates with the same weights.
struct Vertex { V rest, a, b; };
inline Vertex mix(Vertex x,Vertex y,float t) {
  return {blend(x.rest,y.rest,t),blend(x.a,y.a,t),blend(x.b,y.b,t)};
}
template<class Emit>
bool subdivide(Vertex a,Vertex b,Vertex c,float area,float h,const Emit& emit) {
  auto ab=length(minus(a.rest,b.rest)), bc=length(minus(b.rest,c.rest)), ca=length(minus(c.rest,a.rest));
  if (std::max({ab,bc,ca})<=2*h) {
    emit(a,b,c,area);
    return true;
  }
  if (bc>ab && bc>=ca) std::swap(a,c);
  else if (ca>ab && ca>bc) std::swap(b,c);
  auto m=mix(a,b,.5f);
  if (m.rest==a.rest || m.rest==b.rest) return false;
  return subdivide(a,m,c,area*.5f,h,emit) && subdivide(m,b,c,area*.5f,h,emit);
}
inline Vertex centroid(Vertex a,Vertex b,Vertex c) {
  return mix(mix(a,b,.5f),c,1.f/3);
}
template<class Emit>
bool sample(Vertex a,Vertex b,Vertex c,float area,float h,const Emit& emit) {
  return subdivide(a,b,c,area,h,[&](Vertex x,Vertex y,Vertex z,float share) {
    emit(centroid(x,y,z),share);
  });
}
// Distances to a union of triangular prisms. The plane tests normal
// separation, the edges catch tangential exposure including internal holes.
struct Face {
  struct Triangle { V corner[3], outward[3]; };
  V normal{};
  std::vector<Triangle> triangles;
  void add(V a,V b,V c) {
    auto n=cross(minus(b,a),minus(c,a));
    auto magnitude=length(n);
    if (!(magnitude>0)) return;
    for (auto& x:n) x/=magnitude;
    if (triangles.empty()) normal=n;
    Triangle t{{a,b,c},{}};
    for (int i=0;i<3;++i) {
      auto edge=cross(minus(t.corner[(i+1)%3],t.corner[i]),n);
      auto size=length(edge);
      if (!(size>0)) return;
      for (auto& x:edge) x/=size;
      t.outward[i]=edge;
    }
    triangles.push_back(t);
  }
  float gap(V point) const {
    float height=dot(minus(point,triangles.front().corner[0]),normal);
    float distance=INFINITY;
    for (auto& t:triangles) {
      float d=std::max(0.f,height);
      for (int i=0;i<3;++i) d=std::max(d,dot(minus(point,t.corner[i]),t.outward[i]));
      distance=std::min(distance,d);
      if (distance<=std::max(0.f,height)) break;
    }
    return distance;
  }
};
// Clear the two 0.25 mm damaged layers as the faces separate.
// Only the running maximum uncovers new material, including on reclosure.
inline constexpr float clearance=.0005f;
inline float release(float gap,float& exposed) {
  float before=exposed;
  exposed=std::max(before,std::min(1.f,gap/clearance));
  return exposed-before;
}
}
