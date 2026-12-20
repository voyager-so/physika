// SPDX-License-Identifier: MIT OR Apache-2.0
#include <algorithm>
#include <cmath>
#include "smoke_emit.cpp"

// A clipped stationary segment in open air. The inlet displaces the
// requested volume and supplies unit-concentration fuel regardless of
// the downstream air/fuel ratio.
int main() {
  using Q = Vector<float,4>;
  Q field[512]{}, result[512]{}, dv[512]{};
  float mac[1728]{}, aperture[1728], before[512]{};
  std::fill_n(aperture,1728,1.f);
  int keys[3]{};
  Vector<uint32_t,2> lookup[2]={{0,0},{0,~0u}};
  uint32_t size[]={1,1}, bins[]={1,0,0,0,6,8,0,1};
  constexpr int i=3+3*8+3*64;
  constexpr float h=.125f;
  float source[14]={3*h,3*h,3*h,.0003f,0,0,0,0,0,1,0,0,0,1};
  Params_0 p{};
  p.items_0=p.sources_0=1;
  p.highX_0=p.highY_0=p.highZ_0=7;
  p.base_0=i;
  p.h_0=h;
  p.end_0=.25f;
  p.dt_0=.01f;
  p.burn_0=5;
  p.outletSigma_0=.65f;
  p.premix_0=.08f;
  float mixed[512]{}, heating[512]{};
  float color[1536]{}, tint[1536]{}, sink[512]{};
  GlobalParams_0 globals{{&p,1},{keys,3},{lookup,2},{size,2},{{field,512}},
                         {{mac,1728}},{{aperture,1728}},{source,14},{{result,512}},
                         {{dv,512}},{before,512},{bins,8},{mixed,512},{heating,512},{color,1536},{tint,1536},{sink,512}};
  ComputeVaryingInput range{};
  range.endGroupID={1,1,1};
  auto emit=[&](Q inlet=Q{}) {
    dv[i]=inlet;
    smoke_emit(&range,nullptr,&globals);
  };
  // Through-flow supplies three parts blue to one part red already
  // in the cell. The absolute source may have added no local fill.
  p.colored_0=1;
  field[i].x=1;
  color[3*i]=tint[3*i+2]=1;
  emit({3,0,1.f/293,1});
  if(color[3*i]!=.25f || color[3*i+2]!=.75f) return 30;
  p.sinks_0=1;
  sink[i]=1;
  emit({3,0,1.f/293,1});
  if (result[i].x!=0 || result[i].y!=0 || dv[i].w!=0) return 31;
  p.sinks_0=0;
  p.colored_0=0;
  field[i]={};
  mixed[i]=before[i]=0;
  float fraction=.25f*source[3]/(15.74961f*std::pow(.65f*h,3));
  for (int trial=0;trial<2;++trial) {
    emit();
    if (std::abs(dv[i].w-fraction*((293+result[i].z)/293))>1e-6f) return 1;
    if (std::abs(result[i].y-fraction)>1e-6f) return 2;
    if (std::abs(result[i].z-900*(1-std::exp(-fraction/.01f)))>1e-3f) return 3;
    p.premix_0*=2;
  }
  // Doubling each axis spreads the same flow over eight times the
  // volume without diluting the pilot at the outlet centre.
  p.outletSigma_0=1.3f;
  emit();
  if (std::abs(result[i].y-fraction/8)>1e-6f ||
      std::abs(result[i].z-900*(1-std::exp(-fraction/.01f)))>1e-3f) return 12;
  p.outletSigma_0=.65f;
  // Throttling the open face area does not throttle an imposed mass flow.
  std::fill_n(aperture,1728,.25f);
  p.premixed_0=.6f;
  emit();
  if (std::abs(mixed[i]-.6f*fraction)>1e-6f) return 4;
  if (std::abs(dv[i].w-fraction*(1+.6f/p.premix_0+.4f*result[i].z/293))>1e-6f) return 5;
  if (std::abs(result[i].y-fraction)>1e-6f) return 6;
  std::fill_n(aperture,1728,0.f);
  emit();
  if (result[i].y!=0 || dv[i].w!=0) return 11;
  std::fill_n(aperture,1728,1.f);
  // Both cells are open, but a sealed face separates them.
  source[0]=2*h;
  aperture[i]=0;
  p.obstacles_0=1;
  emit();
  if (result[i].y!=0 || result[i].z!=0 || dv[i].w!=0) return 13;
  // The near side receives the surviving fraction's inverse weight.
  source[0]=3*h;
  source[13]=2;
  emit();
  if (std::abs(result[i].y-2*fraction)>1e-6f) return 14;
  source[13]=1;
  aperture[i]=1;
  p.obstacles_0=0;
  source[0]=3*h;
  source[3]=0;
  p.heatRate_0=120000;
  heating[i]=2;
  emit();
  if (result[i].y!=0 || std::abs(result[i].z-3)>1e-5f ||
      std::abs(std::exp(dv[i].w)-296.f/293)>1e-6f) return 7;
  // A cold fuel-bearing inlet skips react until it crosses ambient.
  field[i]={0,.01f,-93,0};
  p.heatRate_0=0;
  heating[i]=10;
  emit();
  if(result[i].z!=-83 || std::abs(std::exp(dv[i].w)-1.05f)>1e-6f) return 8;
  heating[i]=100;
  emit();
  if(result[i].z!=7 || before[i]!=0 || std::abs(std::exp(dv[i].w)-293.f/200)>1e-6f) return 9;
  // Cooling before the heater must not open extra chemical headroom.
  before[i]=1800-293;
  field[i].z=1400-293;
  heating[i]=550;
  emit();
  if(before[i]!=1800-293 || std::abs(std::exp(dv[i].w)-1800.f/1400)>1e-6f) return 10;
  // A quarter volume of hot gas mixes by carrier mass. Reaction will
  // add log(Tmix/Told) later, so count only the remaining volume here.
  field[i]={};
  before[i]=heating[i]=0;
  mixed[i]=0;
  Q supply{.25f,.02f,.25f/586,.25f};
  emit(supply);
  float ratio=1.25f/1.125f;
  if(result[i].x!=.25f || result[i].y!=.02f || std::abs(mixed[i]-.012f)>1e-6f ||
     std::abs(result[i].z-293*(ratio-1))>5e-5f ||
     std::abs(dv[i].w+std::log(ratio)-.25f)>1e-6f) return 15;
  // Starting at 250 K, an overlapping inlet warms the reservoir to
  // 350 K. A volume of 210 K gas then mixes it back below ambient.
  field[i]={0,.01f,57,0};
  before[i]=-43;
  Q cold{0,.02f,1.f/210,1};
  emit(cold);
  float credit=1+std::log(350.f/250);
  if(result[i].z>=0 || std::abs(dv[i].w-credit)>1e-6f) return 17;
  heating[i]=100;
  emit(cold);
  float finalK=293+result[i].z;
  if(finalK<=293 || std::abs(dv[i].w+std::log(finalK/250)-credit-
                           std::log(finalK/262.5f))>1e-6f) return 18;
  // A point pilot alone can reopen the same warm gate.
  source[3]=.0003f;
  heating[i]=0;
  p.premixed_0=0;
  emit(cold);
  finalK=293+result[i].z;
  if(finalK<=293 || std::abs(dv[i].w-fraction*finalK/293+std::log(finalK/250)-
                             credit-std::log(finalK/262.5f))>1e-6f) return 19;
  // A 300 K mixture already took the warm credit. Dissolving its
  // last 7 K before the pilot must not debit the cold interval again.
  p.fade_0=8;
  emit(Q{0,.02f,1.f/262.5f,1});
  finalK=293+result[i].z;
  if(finalK<=293 || std::abs(dv[i].w-fraction*finalK/293-1-
                             std::log(350.f/300))>1e-6f) return 20;
  p.fade_0=0;
  source[3]=0;
  field[i]={};
  before[i]=heating[i]=0;
  std::fill_n(aperture,1728,0.f);
  emit(supply);
  if(result[i].x!=0 || result[i].y!=0 || result[i].z!=0 || dv[i].w!=0) return 16;
  return 0;
}
