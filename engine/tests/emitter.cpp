// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solvers/smoke/emitter.h"
#include <algorithm>
#include <cstring>
#include <array>
#include <cmath>
#include "smoke_samples.cpp"

int main() {
  using physika::smoke::EmitterSample;
  EmitterSample src[] = {
      {{-8,0,0},1,{2,0,0},.25f,.75f,4,2,393,1,.5f,0,1},
      {{-8,0,0},1,{0,0,0},.5f,.5f,2,0,293,0,1,1,1},
      {{-8,0,0},1,{0,0,0},.5f,1,0,0,293,0,.5f,2,1}};
  std::array<float,48> data;
  std::memcpy(data.data(),src,sizeof(src));
  int keys[] = {-8,0,0};
  unsigned offsets[] = {0,3}, indices[] = {0,1,2};
  Vector<float,4> q[512]{}, inlet[512]{};
  float mac[1728]{}, mixed[512]{};
  float heating[512]{}, before[512]{}, sink[512]{};
  unsigned high=7;
  Window_0 w{1,0,.5f,1,0,0,1};
  Vector<uint32_t,2> lookup[1]{{0,0xffffffffu}};
  unsigned size[2]{1,0};
  GlobalParams_0 args{{&w,1},{keys,3},{offsets,2},{indices,3},{data.data(),48},
                      {q,512},{mac,1728},{&high,1},{lookup,1},{size,2},{mixed,512},{heating,512},{before,512},{inlet,512},{},{sink,512}};
  ComputeVaryingInput range{};
  range.endGroupID = {8,1,1};
  smoke_samples(&range,nullptr,&args);
  if (q[0].x!=.5f || q[1].x!=0 || mac[0]<=0 || mac[1]!=mac[0]) return 1;
  // Inlet velocity is an authored face speed even on a partial
  // interval. Faster gas moving with the jet is left alone.
  if (mac[0]!=.5625f) return 20;
  auto initial=q[0];
  mac[0]=3;
  mac[1]=-.25f;
  smoke_samples(&range,nullptr,&args);
  if (mac[0]!=3 || mac[1]!=.3125f) return 21;
  q[0]=initial;
  w = {1,.5f,1,1};
  w.premixed_0=.5f;
  smoke_samples(&range,nullptr,&args);
  if (q[0].x!=3 || q[0].z!=50.f || q[0].y!=.5f || q[0].w!=.25f) return 2;
  if (mixed[0]!=.125f) return 10;
  if (mac[0]!=3 || mac[1]!=.3125f) return 22;
  w = {1,1,2,1};
  smoke_samples(&range,nullptr,&args);
  if (q[0].x!=3) return 3;
  offsets[0]=2;
  // A half mask removes half per second. A longer bake, a CFL
  // subdivision or splitting a sample at the batch edge must agree.
  auto exposure=[&](float start,float end,float horizon,float initial) {
    sink[0]=0;
    q[0].x=initial;
    data[2*16+8]=horizon;
    w={1,start,end,1};
    smoke_samples(&range,nullptr,&args);
    return q[0].x*std::exp(sink[0]*(end-start));
  };
  float whole=exposure(.5f,1.5f,1.5f,1);
  if (std::abs(whole-.5f)>1e-6f || exposure(.5f,1.5f,10,1)!=whole) return 4;
  float half=exposure(0,1,10,1);
  if (std::abs(exposure(1,1.5f,10,half)-whole)>1e-6f) return 5;
  float first=exposure(.5f,1,1,1);
  data[2*16+7]=1;
  if (std::abs(exposure(1,1.5f,1.5f,first)-whole)>1e-6f || sink[0]>=0) return 25;
  // A new parcel arriving late sees only its own half second.
  if (std::abs(exposure(1,1.5f,10,1)-std::sqrt(.5f))>1e-6f) return 26;
  data[2*16+13]=1;
  smoke_samples(&range,nullptr,&args);
  if (q[0].x!=0 || sink[0]!=1 || mac[0]!=3) return 23;
  offsets[0]=0;
  offsets[1]=1;
  data[0]=-1;
  w={1,0,.5f,1,0,0,1};
  smoke_samples(&range,nullptr,&args);
  if (mac[1536]<=0 || mac[1536]!=mac[7]) return 6;
  high=6;
  mac[1536]=0;
  smoke_samples(&range,nullptr,&args);
  if (mac[1536]!=0) return 7;
  data[3]=3;
  data[15]=.01f;
  w={1,0,.5f,1,0,1,0};
  q[7].x=0;
  mac[7]=.75f;
  smoke_samples(&range,nullptr,&args);
  if (q[7].x!=2 || mac[7]!=.75f) return 8;
  // Continuous chimney, unit weight. Consume the scratch increment as
  // emit does, without transport, projection or radiative losses.
  EmitterSample chimney{{-8,0,0},1,{},0,5.f/120,3.5f,0,293,0,1,0,1};
  std::memcpy(data.data(),&chimney,sizeof(chimney));
  auto run=[&](int n,float power,float rate,float initial) {
    q[0]={0,0,initial,0};
    for(int j=0;j<n;++j) {
      before[0]=q[0].z;
      heating[0]=0;
      w={1,j*chimney.end/n,(j+1)*chimney.end/n,1,0,0,0,0,power,rate};
      smoke_samples(&range,nullptr,&args);
      q[0].z+=heating[0];
    }
    return q[0].z;
  };
  for(int n:{5,20,40}) {
    float rise=run(n,0,1100,0);
    if(std::abs(rise-1100*chimney.end)>1e-4f ||
       std::abs(q[0].x-3.5f*chimney.end)>1e-6f || run(n,0,1100,0)!=rise) return 11;
    // Explicit substeps use the same 293/T carrier mass as combustion.
    double expected=586*std::pow(1.+120000.*chimney.end/(1200*293*n),n)-293;
    if(std::abs(run(n,120000,0,293)-expected)>2e-4) return 12;
  }
  // All sources use the same initial carrier, including when another
  // inlet sets a temperature target earlier in the same substep.
  before[0]=0;
  w={1,0,.01f,1,0,0,0,0,120000,0};
  for(float target:{293.f,586.f}) {
    data[11]=target;
    q[0]={};
    heating[0]=0;
    smoke_samples(&range,nullptr,&args);
    if(heating[0]!=1) return 13;
  }
  // The same jet traverses either a thin or a thick absolute nozzle.
  // Its entry is on the upstream side even when moving with the mesh.
  std::array<float,16*512> lattice{};
  keys[0]=0;
  lookup[0]={0,0};
  float color[1536]{}, tint[1536]{};
  GlobalParams_0 mesh{{&w,1},{keys,3},{offsets,2},{indices,3},{lattice.data(),lattice.size()},
                      {q,512},{mac,1728},{&high,1},{lookup,1},{size,2},{mixed,512},
                      {heating,512},{before,512},{inlet,512},{color,1536},{sink,512},{tint,1536}};
  for (int width:{1,4}) for (float speed:{-2.f,0.f,2.f}) {
    w={1,0,.5f,1,1,1,1};
    w.jet_0[0]=speed;
    w.colored_0=1;
    w.tint_0[0]=.75f;
    lattice.fill(0);
    std::fill_n(inlet,512,Vector<float,4>{});
    for(int x=1;x<=width;++x) {
      EmitterSample cell{{float(x),0,0},1,{speed+3,0,0},.25f,1,2,.08f,400,0,1,0,1};
      std::memcpy(lattice.data()+16*x,&cell,sizeof(cell));
    }
    smoke_samples(&range,nullptr,&mesh);
    for(int x=0;x<8;++x) {
      float volume=(x==(speed>0 ? 1 : width)) ? .25f*std::abs(speed) : 0;
      if(inlet[x].w!=volume || inlet[x].x!=2*volume || inlet[x].y!=.08f*volume ||
         inlet[x].z!=volume/400) return 22;
      if (volume && tint[3*x]!=.75f) return 25;
    }
  }
  // An opposite inlet cancels the existing contrast even if its
  // magnitude is smaller. Replenishing the same sign is idempotent.
  w={1,0,.5f,1,1,1,0};
  w.flameLow_0=150;
  for(float contrast:{-100.f,50.f}) {
    lattice.fill(0);
    EmitterSample sample{{0,0,0},1,{0,0,0},0,1,0,.08f,293+contrast,0,.25f,0,1};
    std::memcpy(lattice.data(),&sample,sizeof(sample));
    before[0]=-50-contrast;
    // The previous flow already modified the same parcel.
    q[0]={0,0,500,0};
    smoke_samples(&range,nullptr,&mesh);
    if(q[0].z!=-50 || q[0].y!=.02f) return 23;
    before[0]=q[0].z=contrast;
    smoke_samples(&range,nullptr,&mesh);
    if(q[0].z!=contrast) return 24;
  }
  return 0;
}
