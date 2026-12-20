// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "inlet.h"
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <numeric>

namespace physika::liquid {
using core::Vec3;
using Source=core::Record::LiquidBox;

// Threaded bounding tree. Internal entries jump past an entire subtree
// on a miss. Leaves retain their original order-independent source keys.
struct Region {
  Vec3 lo,hi,uncertainty;
  uint32_t key,skip;
};
inline Region region(Vec3 center,Vec3 size,uint32_t key) {
  Region r{{},{},{},key,0};
  for(int a=0;a<3;++a) {
    // Both operands were rounded before reconstructing the face.
    // Cancellation near zero can dwarf the endpoint's own ulp.
    r.uncertainty[a]=FLT_EPSILON*(std::abs(center[a])+.5f*size[a]);
    r.lo[a]=center[a]-.5f*size[a];
    r.hi[a]=center[a]+.5f*size[a];
  }
  return r;
}
inline void index_regions(std::vector<Region> &tree,Region *r,size_t n) {
  if (!n) return;
  auto node=*r;
  size_t first=tree.size();
  tree.push_back(node);
  if (n==1) return;
  for(size_t j=1;j<n;++j) for(int a=0;a<3;++a) {
    node.uncertainty[a]=std::max(node.uncertainty[a],r[j].uncertainty[a]);
    node.lo[a]=std::min(node.lo[a],r[j].lo[a]);
    node.hi[a]=std::max(node.hi[a],r[j].hi[a]);
  }
  int axis=0;
  for(int a=1;a<3;++a)
    if(node.hi[a]-node.lo[a]>node.hi[axis]-node.lo[axis]) axis=a;
  std::nth_element(r,r+n/2,r+n,[axis](const Region &u,const Region &v) {
    float x=u.lo[axis]+u.hi[axis],y=v.lo[axis]+v.hi[axis];
    return x==y ? u.key<v.key : x<y;
  });
  index_regions(tree,r,n/2);
  index_regions(tree,r+n/2,n-n/2);
  node.skip=uint32_t(tree.size());
  tree[first]=node;
}

// Subtract contacting rectangles from each upstream face. This also
// removes internal steps introduced by clipping ownership or winding
// columns. Only face-connected volumes with the same boundary data
// share a jet cross section.
template<class Emit>
void ports(const std::vector<Source> &boxes, Emit emit) {
  std::vector<Region> spans,tree;
  std::vector<uint32_t> parent(boxes.size());
  std::iota(parent.begin(),parent.end(),0);
  auto root=[&](uint32_t i) {
    while (parent[i]!=i) { parent[i]=parent[parent[i]]; i=parent[i]; }
    return i;
  };
  for(uint32_t i=0;i<boxes.size();++i) {
    auto &b=boxes[i];
    if(b.behavior=="REFILL" || b.behavior=="RESERVOIR" || b.behavior=="INFLOW")
      spans.push_back(region(b.center,b.size,i));
  }
  index_regions(tree,spans.data(),spans.size());
  struct Patch { Source box; int axis; uint32_t key; };
  std::vector<Patch> patches;
  for(auto &r:spans) {
    auto &b=boxes[r.key];
    if(b.behavior=="RESERVOIR") { emit(b,-1,Section{b.center,0}); continue; }
    for(int a=0;a<3;++a) {
      int u=(a+1)%3,v=(a+2)%3;
      std::vector<Region> parts{r};
      for(size_t j=0;j<tree.size();) {
        auto &o=tree[j++];
        bool overlap=true;
        Vec3 eps{};
        for(int d=0;d<3;++d) {
          eps[d]=r.uncertainty[d]+o.uncertainty[d];
          overlap &= r.lo[d]<=o.hi[d]+eps[d] && r.hi[d]>=o.lo[d]-eps[d];
        }
        if(!overlap) { if(o.skip) j=o.skip; continue; }
        if(o.skip || o.key==r.key) continue;
        float low=std::abs(r.lo[a]-o.hi[a]),high=std::abs(r.hi[a]-o.lo[a]);
        if(std::min(low,high)>eps[a]) continue;
        if(std::min(r.hi[u],o.hi[u])-std::max(r.lo[u],o.lo[u])<=0 ||
           std::min(r.hi[v],o.hi[v])-std::max(r.lo[v],o.lo[v])<=0) continue;
        if(b.velocity==boxes[o.key].velocity) parent[root(o.key)]=root(r.key);
        if((b.velocity[a]>0)!=(low<high)) continue;
        std::vector<Region> next;
        for(auto part:parts) {
          if(part.hi[u]<=o.lo[u] || part.lo[u]>=o.hi[u] ||
             part.hi[v]<=o.lo[v] || part.lo[v]>=o.hi[v]) { next.push_back(part); continue; }
          for(int d:{u,v}) {
            if(part.lo[d]<o.lo[d]) {
              auto left=part; left.hi[d]=part.lo[d]=o.lo[d]; next.push_back(left);
            }
            if(part.hi[d]>o.hi[d]) {
              auto right=part; right.lo[d]=part.hi[d]=o.hi[d]; next.push_back(right);
            }
          }
        }
        parts.swap(next);
      }
      if(!b.velocity[a]) continue;
      for(auto &part:parts) {
        Source patch=b;
        for(int d:{u,v}) {
          if(part.lo[d]==r.lo[d] && part.hi[d]==r.hi[d]) continue;
          patch.center[d]=.5f*(part.lo[d]+part.hi[d]);
          patch.size[d]=part.hi[d]-part.lo[d];
        }
        patches.push_back({patch,a,r.key});
      }
    }
  }
  std::vector<std::array<double,4>> moment(boxes.size());
  for(auto &p:patches) {
    auto &s=moment[root(p.key)];
    auto &b=p.box;
    int a=p.axis;
    double q=std::abs(double(b.velocity[a]))*b.size[(a+1)%3]*b.size[(a+2)%3];
    for(int d=0;d<3;++d) s[d]+=q*b.center[d];
    s[a]-=q*std::copysign(.5*b.size[a],b.velocity[a]);
    s[3]+=q;
  }
  for(auto &p:patches) {
    auto &s=moment[root(p.key)];
    Vec3 center{};
    for(int d=0;d<3;++d) center[d]=float(s[d]/s[3]);
    auto &v=p.box.velocity;
    double area=s[3]/std::hypot(double(v[0]),v[1],v[2]);
    emit(p.box,p.axis,Section{center,float(std::sqrt(area/3.141592653589793))});
  }
}
}
