// SPDX-License-Identifier: MIT OR Apache-2.0
#include "smoke_voxelize.cpp"

int main() {
  Flow_0 flow{1,2,4,1,.25f,.75f,.5f,2};
  float src[16]{0,0,0,1, 1,0,0,0, 1,2,3,400, 0,1,0,1};
  float p[12]{0,1,2}, d[4]{0,-2,2,0}, n[12]{0,1,0}, v[12]{4,0,2};
  unsigned ids[12]{1,2,0x3f000000,1,2,0x3f800000,1,2,0x3f800000,1,3,0x3f800000};
  float masks[4]{1,1,1,1}, out[64]{};
  GlobalParams_0 args{{&flow,1},{src,16},{p,12},{d,4},{n,12},{v,12},{ids,12},{masks,4},{out,64}};
  ComputeVaryingInput range{};
  range.endGroupID={1,1,1};
  smoke_voxelize(&range,nullptr,&args);
  if (out[13]!=.375f || out[29]!=.75f || out[45]!=0 || out[61]!=0) return 1;
  if (out[4]!=3 || out[5]!=2 || out[6]!=1 || out[2]!=2 || out[11]!=400) return 2;
  flow.volume_0=0;
  smoke_voxelize(&range,nullptr,&args);
  if (out[13]!=.25f || out[29]!=0) return 3;
  ids[5]=0;
  flow.volume_0=1;
  smoke_voxelize(&range,nullptr,&args);
  if (out[29]!=1) return 4;
  flow.volume_0=0;
  src[14]=2;
  smoke_voxelize(&range,nullptr,&args);
  return out[29]!=1 || out[13]!=1;
}
