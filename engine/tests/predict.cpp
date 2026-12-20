// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/sparse.h"
#include <limits>
#include <cstring>
#include "smoke_predict.cpp"

int main() {
  using namespace physika::core;
  Grid grid({"transport",1.f,{},2});
  grid.resize(2);
  auto keys = grid.keys.get<int32_t>("keys",3);
  std::fill_n(keys,6,0);
  keys[0] = -8;
  grid.rebuild();
  uint32_t size[] = {2,grid.lookup.count()-1};
  auto raw = grid.lookup.get<uint32_t>("lookup",2);
  std::vector<Vector<uint32_t,2>> lookup(size[1]+1);
  for (unsigned i=0;i<lookup.size();++i) lookup[i]={raw[2*i],raw[2*i+1]};
  Vector<float,4> old[1024]{}, predicted[1024]{}, alternate[1024]{};
  float mac[3456]{}, faces[3456]{}, aperture[3456];
  std::fill_n(aperture,3456,1.f);
  uint32_t status[6]{}, tick[3]{};
  Params_0 p{};
  p.lowX_0=-8;
  p.highX_0=p.highY_0=p.highZ_0=7;
  p.h_0=1;
  p.dt_0=.5f;
  p.items_0=1024;
  GlobalParams_0 globals{{&p,1},{keys,6},{lookup.data(),lookup.size()},{size,2},
                         {{old,1024}},{{mac,3456}},{{aperture,3456}},{{mac,3456}},{{predicted,1024}},
                         {{faces,3456}},{status,6},{{alternate,1024}},{tick,3}};
  ComputeVaryingInput range{};
  range.endGroupID={16,1,1};
  auto run=[&] {
    status[0]=0;
    status[2]=1;
    std::memcpy(status+4,&p.dt_0,4);
    smoke_predict(&range,nullptr,&globals);
    return status[0];
  };
  // A fast face at the tile seam. Only its open area transports gas.
  auto i=cell(-1,3,3), j=512+cell(0,3,3);
  auto f=face_slots+cell(0,3,3);
  mac[f]=16;
  if (run()) return 1;
  old[i]={1,1,1,0};
  aperture[f]=0;
  if (run() || predicted[i].x!=1 || predicted[j].x!=0) return 2;
  aperture[f]=1.f/16;
  if (run() || predicted[i].x!=.5f || predicted[j].x!=.5f) return 3;
  aperture[f]=.125f;
  if (run() || predicted[i].x!=0 || predicted[j].x!=1) return 4;
  // Settling through a second face overdraws the same donor.
  p.upZ_0=1;
  p.settling_0=.25f;
  if (run()!=2) return 5;
  p.settling_0=0;
  aperture[f]=1;
  if (run()!=2) return 6;
  // Scalar retries retain the full velocity predictor.
  p.sweep_0=1;
  faces[f]=7;
  if (!run() || faces[f]!=7) return 8;
  p.dt_0=1.f/16;
  if (run() || predicted[j].x!=1 || faces[f]!=7) return 9;
  p.sweep_0=0;
  p.dt_0=.5f;
  // Reject a donor twice, accept two quarter intervals and rejoin
  // the remaining aligned half. The carrier is corrected exactly once.
  auto control=[&](unsigned op) {
    p.sweep_0=op;
    p.items_0=1;
    smoke_predict(&range,nullptr,&globals);
    p.items_0=1024;
  };
  control(3);
  for(int k=0;k<2;++k) { status[0]=2; control(4); }
  if(status[2]!=4 || status[4]!=0x3e000000 || status[5]) return 11;
  control(4);
  if(status[2]!=3 || status[5]!=1) return 12;
  control(4);
  if(status[2]!=1 || status[4]!=0x3e800000 || status[5]!=2) return 13;
  control(5);
  if(tick[0] || status[2] || status[5]!=1) return 14;
  alternate[i].x=3;
  p.sweep_0=2;
  smoke_predict(&range,nullptr,&globals);
  if(old[i].x!=3) return 16;
  control(3);
  status[0]=2;
  control(5);
  if(tick[0]!=4 || status[2]!=2) return 15;
  control(3);
  p.sweep_0=0;
  // A full lattice span must sample background without wrapping.
  old[i]={};
  mac[f]=8589934592.f;
  if (run() || faces[f]!=0) return 7;
  mac[f]=std::numeric_limits<float>::quiet_NaN();
  if (!run() || !status[0]) return 10;
}
