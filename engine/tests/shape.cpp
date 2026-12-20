// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstring>
#include "smoke_shape.cpp"

int main() {
  using Q = Vector<float,4>;
  Q field[512]{}, impulse[512]{}, output[512]{};
  float aperture[1728]{}, heat[512]{}, expansion[512]{};
  int keys[3]{};
  Vector<uint32_t,2> lookup[2]={{0,0},{0,~0u}};
  uint32_t size[]={1,1};
  constexpr int i=3+3*8+3*64;
  Params_0 p{};
  p.items_0=1;
  p.base_0=i;
  p.dt_0=.02f;
  p.h_0=.05f;
  p.upZ_0=1;
  p.gravityZ_0=-9.81f;
  p.swirlSize_0=.4f;
  GlobalParams_0 globals{{&p,1},{keys,3},{lookup,2},{size,2},
                         {{field,512}},{{impulse,512}},{{output,512}},{{aperture,1728}},{},{},{},{heat,512},{expansion,512}};
  ComputeVaryingInput range{};
  range.endGroupID={1,1,1};
  auto step=[&]() {
    smoke_shape(&range,nullptr,&globals);
    return output[i];
  };
  p.turbulence_0=1;
  p.disturbance_0=2;
  p.sharpening_0=10;
  p.shredding_0=3;
  impulse[i].x=1;
  field[i+1]={2,0,1200,0};
  auto air=step();
  if (air.x!=1 || air.y!=0 || air.z!=0 || air.w!=0) return 1;
  field[i].x=1;
  p.turbulence_0=0;
  field[i-1].x=.5f;
  aperture[i-1]=aperture[i]=aperture[i+1]=1;
  auto edge=step();
  if (!(edge.w>1 && edge.w<=2 && (edge.x!=1 || edge.y!=0 || edge.z!=0))) return 2;
  p.base_0=i-1;
  smoke_shape(&range,nullptr,&globals);
  if (std::abs(edge.w+output[i-1].w-1.5f)>1e-6f || output[i-1].w>=.5f) return 6;
  p.base_0=i;
  aperture[i]=0;
  if (step().w!=1) return 7;
  aperture[i]=1;
  aperture[i+1]=0;
  if (step().w!=1) return 8;
  aperture[i+1]=1;
  p.disturbance_0=0;
  field[i].z=900;
  auto hot=step();
  if (hot.w!=1 || hot.y!=0) return 3;
  // A previous substep burned here, but current activity is zero.
  field[i].w=1;
  if (step().y!=0) return 4;
  impulse[i].w=1;
  auto flame=step();
  if (!(flame.y<0 && flame.x==1 && flame.z==0)) return 5;
  // A clean reaction front still receives disturbance. A uniform hot
  // interior and a front with no current reaction do not.
  field[i-1].x=field[i].x=field[i+1].x=0;
  p.shredding_0=0;
  p.disturbance_0=8;
  auto clean=step();
  if (clean.x==1 && clean.y==0 && clean.z==0) return 9;
  impulse[i].w=0;
  auto quiet=step();
  if (quiet.x!=1 || quiet.y!=0 || quiet.z!=0) return 10;
  impulse[i].w=1;
  field[i-1].z=field[i+1].z;
  quiet=step();
  if (quiet.x!=1 || quiet.y!=0 || quiet.z!=0) return 11;
  field[i-1].z=field[i].z;
  field[i+1]={5,0,1800,0};
  aperture[i+1]=0;
  p.shredding_0=3;
  quiet=step();
  if (quiet.x!=1 || quiet.y!=0 || quiet.z!=0) return 12;
  // Wind acts only in smoke. A half-weight 10-unit wind gives a 1 m/s
  // impulse per 25 Hz frame, split over two equal pressure steps here.
  p.disturbance_0=p.shredding_0=p.sharpening_0=0;
  p.fieldCount_0=1;
  uint32_t records[32]={2}, payload[5]{};
  auto bits=[](float x) {
    uint32_t word;
    std::memcpy(&word,&x,4);
    return word;
  };
  records[8]=payload[4]=bits(25);
  records[9]=bits(.5f);
  records[10]=bits(10);
  records[18]=payload[3]=bits(1);
  records[22]=bits(-1);
  globals.records_0={records,32};
  globals.payload_0={payload,5};
  globals.incoming_0={{aperture,1728}};
  field[i]={};
  impulse[i]={};
  if (step().x!=0) return 13;
  // Unburned fuel receives wind even before ignition or soot production.
  field[i].y=1;
  if (std::abs(step().x-.5f)>1.e-5f) return 24;
  field[i].y=0;
  field[i].w=1;
  if (step().x!=0) return 27; // Stored flame is not fuel.
  p.premixed_0=1;
  if (std::abs(step().x-.5f)>1.e-5f) return 28;
  p.premixed_0=0;
  field[i].w=0;
  field[i].x=1;
  if (std::abs(step().x-.5f)>1.e-5f) return 14;
  records[10]=bits(-10000);
  if (std::abs(step().x+12.5f)>1.e-5f) return 15;
  records[22]=bits(.1f);
  if (step().x!=0) return 16;
  // A moving guide just inside its outer band overlaps a stationary
  // guide. Even an override must fade continuously at the edge.
  uint32_t guides[64]{}, triangles[41]{};
  triangles[3]=bits(1);
  triangles[4]=bits(25);
  for (int j=0;j<2;++j) {
    auto r=guides+32*j;
    r[0]=10; r[1]=7; r[8]=bits(25); r[9]=bits(50); r[13]=bits(1);
    r[28]=5+18*j; r[29]=6;
    auto t=triangles+r[28];
    t[3]=t[7]=bits(1);
    for (int k=0;k<3;++k) {
      t[3*k+2]=bits(j ? 1.149f : .15f);
      t[9+3*k]=bits(j ? 10 : 0);
    }
  }
  p.fieldCount_0=2;
  globals.records_0={guides,64};
  globals.payload_0={triangles,41};
  std::memset(aperture,0,sizeof(aperture));
  for (int mode=0;mode<4;++mode) {
    guides[43]=bits(float(mode));
    if (!(std::abs(step().x)<.001f)) return 17;
  }
  guides[43]=bits(1);
  for (int k=0;k<3;++k) triangles[25+3*k]=bits(.15f);
  if (std::abs(step().x-10*(1-std::exp(-1.f)))>1.e-4f) return 18;
  // A one-cell parent covers its full volume, including the half
  // cells between its centre and each boundary.
  p.fieldCount_0=1;
  guides[0]=13; guides[1]=0;
  guides[15]=guides[16]=guides[17]=bits(.5f);
  triangles[5]=triangles[6]=triangles[7]=bits(1);
  triangles[8]=bits(10);
  if (std::abs(step().x-10*(1-std::exp(-1.f)))>1.e-4f) return 19;
  guides[15]=bits(.7f);
  if (step().x!=0) return 20;
  // Large Flow damps a moving cell to rest without reversing it.
  for (auto &face:aperture) face=1;
  globals.records_0={records,32};
  globals.payload_0={payload,5};
  records[10]=0;
  records[12]=bits(100);
  records[22]=bits(-1);
  if (std::abs(step().x+1)>1.e-5f) return 21;
  // Unit incoming speed is the terminal speed of this wind. The
  // damping time is shorter than dt, but the net impulse must be zero.
  records[12]=bits(2);
  records[10]=bits(50);
  if (std::abs(step().x)>1.e-5f) return 22;
  records[22]=bits(.1f);
  if (step().x!=0) return 23;
  p.fieldCount_0=0;
  std::fill_n(aperture,1728,0.f);
  // A cold cell must receive the same enthalpy its neighbour loses.
  // Only the shared face is open. Halving pitch quadruples exchange.
  p.burn_0=5;
  p.highX_0=p.highY_0=p.highZ_0=7;
  field[i]={};
  field[i+1]={0,0,879,0};
  aperture[i]=aperture[i-1]=0;
  p.dt_0=.005f;
  for (float h : {.01f,.005f,.0001f}) {
    p.h_0=h;
    for (float open : {0.f,.5f,1.f}) {
      aperture[i+1]=open;
      expansion[i]=expansion[i+1]=2;
      p.base_0=i;
      step();
      p.base_0=i+1;
      step();
      float k=.02624f*std::pow(1465.f/600,.78f);
      float transfer=open*std::min(.125f,3*k*p.dt_0/(1200*h*h));
      if (std::abs(heat[i]-(1-std::exp(-transfer)))>1e-6f ||
          std::abs(heat[i+1]-(1-.25f*std::exp(transfer)))>1e-6f) return 25;
      if (std::abs((expansion[i]-2)*p.dt_0-transfer)>1e-6f ||
          std::abs((expansion[i+1]-2)*p.dt_0+transfer)>1e-6f) return 26;
    }
  }
  return 0;
}
