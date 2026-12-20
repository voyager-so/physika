// SPDX-License-Identifier: MIT OR Apache-2.0
#include <initializer_list>
#include <cmath>
#include "smoke_front.cpp"

int main() {
  Vector<float,4> field[1024]{};
  float aperture[3456]{}, front[1024]{};
  int keys[]={0,0,0,8,0,0};
  Vector<uint32_t,2> lookup[]={{0,0},{73856093,1}};
  uint32_t size[]={2,1};
  Params_0 p{};
  p.items_0=1;
  p.highX_0=15;
  p.soot_0=3;
  p.heat_0=2000;
  p.premix_0=.08f;
  GlobalParams_0 globals{{&p,1},{keys,6},{lookup,2},{size,2},
                         {{field,1024}},{{aperture,3456}},{front,1024}};
  ComputeVaryingInput range{};
  range.endGroupID={1,1,1};
  auto step=[&](int i) {
    p.base_0=i;
    smoke_front(&range,nullptr,&globals);
    return front[i];
  };
  for (int i : {3,7}) {
    int next=i==7 ? 512 : i+1;
    aperture[i]=aperture[i==7 ? 1728 : next]=1;
    field[i-1]={0,.08f,1400,0};
    field[next]={3,0,1400,0};
    field[i]={1.5f,.04f,1400,0};
    if (step(i)!=0) return 1;
    field[i].w=.1f;
    float peak=step(i);
    if (!(peak>.1f && peak<=1)) return 2;
    if (i==7 && peak!=front[3]) return 3;
    aperture[i]=aperture[i==7 ? 1728 : next]=0;
    if (step(i)!=.1f) return 4;
    // Padding beyond an open outlet is not a cold reaction sample.
    p.highX_0=i;
    aperture[i==7 ? 1728 : next]=1;
    field[next]={0,0,0,0};
    if (step(i)!=.1f) return 5;
    field[i].z=700-293;
    if (std::abs(step(i)-.1f/16)>1e-6f) return 6;
    p.highX_0=15;
    front[i]=peak;
  }
}
