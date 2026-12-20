// SPDX-License-Identifier: MIT OR Apache-2.0
#include <cmath>
#include <initializer_list>
#include <memory>
#include "smoke_combustion.cpp"

// Exercise the production Slang entry with single parcels, without a GPU.
int main() {
  using Q = Vector<float,4>;
  Params_0 p{};
  p.items_0=1;
  p.lifetime_0=1e30f; // Isolate chemical consumption in the parcel tests.
  p.dt_0=.01f;
  p.end_0=1;
  p.premix_0=.08f;
  p.burn_0=5;
  p.heatLift_0=1;
  p.burnLimit_0=1e30f;
  p.ignition_0=650;
  p.heat_0=2100;
  p.soot_0=2;
  p.cooling_0=.8f;
  p.gravityY_0=-9.81f;
  float div, mixed=0;
  Q q, dv;
  GlobalParams_0 globals{{&p,1},{{&q,1}},{{&dv,1}},{&div,1},{&mixed,1}};
  ComputeVaryingInput range{};
  range.endGroupID={1,1,1};
  auto step=[&](Q input) {
    q=input;
    div=input.z;
    dv={};
    smoke_combustion(&range,nullptr,&globals);
  };
  step({0,2,0,0});
  if (q.y!=2 || q.w!=0 || div!=0 || dv.y!=0) return 1;
  step({0,2,357,0});
  if (q.w!=0 || !(div<0 && q.z<357)) return 2;
  step({0,20,800,0});
  float volume=std::exp(div*p.dt_0);
  if (!(q.x>0 && q.z>800 && q.w==1 && dv.y>0 && dv.x==0 && dv.z==0)) return 3;
  if (std::abs(volume-(293+q.z)/1093)>1e-5f ||
      std::abs(q.y+p.premix_0*p.burn_0*p.dt_0-20)>1e-5f) return 4;
  // Equal energy per current volume produces the same fractional
  // expansion at two initial temperatures, before cooling.
  for (float start : {850.f,1093.f}) {
    step({0,20,start-293,0});
    float hot=start*(1+(p.heat_0-293)*p.burn_0*p.dt_0/293);
    float loss=5.6703744e-8f*(std::pow(hot,4)-std::pow(293.f,4)) /
               ((hot-293)*1200*293/hot);
    float expected=(hot-293)*std::exp(-p.dt_0*(1/p.cooling_0+loss));
    if (std::abs(q.z-expected)>1e-3f) return 18;
  }
  // First ignition in an ambient parcel includes the inlet heat.
  q={0,20,800,0};
  div=0;
  dv={};
  smoke_combustion(&range,nullptr,&globals);
  if (std::abs(std::exp(div*p.dt_0)-(293+q.z)/293)>1e-5f) return 13;
  q={0,20,800,0};
  div=-100;
  dv={};
  smoke_combustion(&range,nullptr,&globals);
  if (std::abs(std::exp(div*p.dt_0)-(293+q.z)/193)>1e-5f) return 14;
  // Inlet displacement adds to thermal dilation and is consumed once,
  // even if the parcel has stopped burning.
  for (float dt : {.01f,.005f}) {
    p.dt_0=dt;
    step({0,0,900,0});
    float thermal=div;
    q={0,0,900,0};
    div=q.z;
    dv={0,0,0,2*dt};
    smoke_combustion(&range,nullptr,&globals);
    if (std::abs(div-thermal-2)>1e-5f || dv.w!=0) return 15;
  }
  p.dt_0=.01f;
  // At the ceiling, clipping heat alone would destroy fuel and
  // publish flame and soot without any corresponding heat release.
  step({0,1,p.heat_0-293,0});
  if (q.y!=1 || q.w!=0 || dv.w!=0 || q.x!=0 || !(div<0)) return 16;
  step({0,1,p.heat_0-293-10,0});
  float progress=10/(p.heat_0-293)*(293/(p.heat_0-10));
  if (std::abs(q.y-(1-p.premix_0*progress))>1e-6f ||
      std::abs(q.w*p.burn_0*p.dt_0-progress)>1e-6f) return 17;
  // A continuous source restores the ignition floor every substep.
  // Only the heat it replaced is available at or above the ceiling.
  for (float inlet : {p.heat_0,p.heat_0+50}) {
    float prior=inlet-5;
    for (int i=0;i<4;++i) {
      q={0,1,inlet-293,0};
      div=prior-293;
      dv={};
      smoke_combustion(&range,nullptr,&globals);
      float used=(1-q.y)/p.premix_0;
      float room=(inlet-prior)*293/((p.heat_0-293)*inlet);
      if (!(used>0 && q.x>0 && q.w>0) ||
          std::abs(used-std::min(room,p.burn_0*p.dt_0))>1e-6f) return 19;
      prior=293+q.z;
    }
  }
  p.burnLimit_0=.2f;
  step({0,20,800,0});
  if (std::abs(q.w-.5f)>1e-6f || std::abs(q.y-19.998f)>2e-6f) return 11;
  p.burnLimit_0=1e30f;
  step({0,0,-50,0});
  if (dv.y>=0 || q.z!=-50 || div!=0) return 12;
  // At constant pressure, local inertia is rhoAmbient * 293 / T.
  // Check both heating and cooling against the post-reaction temperature.
  for (float contrast : {-50.f,100.f,1500.f}) {
    step({0,0,contrast,0});
    if (std::abs(dv.y-9.81f*p.dt_0*q.z/293)>1e-6f) return 29;
  }
  p.gravityY_0=0;
  step({1,0,500,.5f});
  if (dv.y!=0 || dv.w!=0 || q.w!=.5f) return 7;
  float cool=q.z/500;
  if (q.x!=1) return 5;
  step({1,0,1800,0});
  if (!(q.z/1800<cool && q.x<1 && q.w==0)) return 6;
  p.heat_0=200;
  step({0,20,800,0});
  float excess=q.z;
  step({0,0,800,0});
  if (q.z!=excess) return 8;
  // An ignited, rich parcel with premixed fuel can exceed the local
  // air supply rate. The carrier heat budget still bounds both populations.
  p.heat_0=2100;
  p.premixed_0=1;
  p.dt_0=.001f;
  for (float ready : {0.f,.1f,.2f}) {
    mixed=ready;
    step({0,.2f,550,0});
    float fraction=1-std::exp(-p.burn_0*p.dt_0*(843.f/293.f));
    float entrained=1-std::exp(-p.burn_0*p.dt_0);
    float expected=ready*fraction+std::min((.2f-ready)*entrained,.08f*.005f);
    if (std::abs(.2f-q.y-q.w-expected)>1e-6f ||
        std::abs(q.w-ready*(1-fraction))>1e-6f) return 20;
  }
  // Identical dilute vapour and mixing time give identical consumption
  // despite different carrier heat capacities.
  for (float kelvin : {850.f,1300.f}) {
    mixed=0;
    step({0,.001f,kelvin-293,0});
    if (std::abs(q.y-.001f*std::exp(-p.burn_0*p.dt_0))>1e-9f) return 30;
  }
  // Appended wood vapour mixes even on an otherwise premixed record.
  p.mixingRate_0=10;
  mixed=.1f;
  step({0,.2f,550,0});
  if (std::abs(q.w-.1f*std::exp(-.005f*843/293))>1e-6f ||
      std::abs(q.y-(.1f-.08f*.015f))>1e-6f) return 27;
  // This parcel is all wood vapour even on a premixed record.
  mixed=0;
  step({0,.2f,550,0});
  if (std::abs(mixed-1)>1e-6f) return 28;
  p.mixingRate_0=0;
  mixed=.2f;
  step({0,.2f,0,0});
  if (q.y!=0 || q.w!=.2f || mixed!=0) return 21;
  mixed=.2f;
  step({0,.2f,p.heat_0-293,0});
  if (q.y!=0 || q.w!=.2f || mixed!=0) return 22;
  p.lifetime_0=.01f;
  // At the ceiling, waiting for fresh air consumes no chemical energy.
  mixed=.075f;
  step({0,.2f,p.heat_0-293,0});
  if (std::abs(q.y-.125f)>1e-6f || q.w!=.075f || mixed!=0) return 25;
  mixed=.075f;
  step({0,.2f,0,0});
  float retained=std::exp(-p.dt_0/p.lifetime_0);
  if (std::abs(q.y-.125f*retained)>1e-6f || std::abs(q.w-.075f*retained)>1e-6f ||
      q.x!=0 || mixed!=0 || div!=0) return 23;
  p.premixed_0=0;
  step({0,.2f,0,0});
  if (std::abs(q.y-.2f*retained)>1e-6f) return 24;
  p.lifetime_0=1e30f;
  p.dt_0=.01f;
  // Address the first parcel of each 256 MiB packed page. Expansion
  // remains one contiguous float column with the same global cell index.
  constexpr unsigned stride=(256u<<20)/sizeof(Q);
  std::unique_ptr<float[]> expansion(new float[3*stride+1]);
  Q fields[4]{}, impulses[4]{};
  GlobalParams_0 pages{{&p,1},
      {{fields,1},{fields+1,1},{fields+2,1},{fields+3,1}},
      {{impulses,1},{impulses+1,1},{impulses+2,1},{impulses+3,1}},
      {expansion.get(),3*stride+1}};
  p.heat_0=2100;
  for (unsigned page=0;page<4;++page) {
    p.base_0=page*stride;
    fields[page]={0,20,800,0};
    expansion[p.base_0]=0;
    smoke_combustion(&range,nullptr,&pages);
    if (fields[page].w!=1 || impulses[page].w!=1 || !(expansion[p.base_0]>0)) return 9;
  }
  // Imported reaction is dimensionless. Half a charge at 2.5 charges/s
  // loses half its fuel in 100 ms, even with an ambient inlet.
  p.base_0=0;
  p.flameLow_0=100;
  p.heat_0=593;
  p.soot_0=2;
  p.burnLimit_0=.2f;
  p.premixed_0=1;
  p.dt_0=.1f;
  mixed=.5f;
  step({0,.04f,0,0});
  if (std::abs(q.y-.02f)>1e-6f || std::abs(q.w-.25f)>1e-6f ||
      std::abs(q.x-.0375f)>1e-6f || std::abs(q.z-200)>1e-4f || div!=0) return 30;
  mixed=q.w;
  step(q);
  if (q.y!=0 || q.w!=0 || std::abs(q.z-200)>1e-4f) return 31;
  p.decay_0=2;
  step({.5f,0,-100,0});
  if (std::abs(q.x-.4f)>1e-6f || q.z!=-80) return 32;
  p.decay_0=0;
  p.fade_0=1;
  step({.5f,0,100,0});
  if (std::abs(q.x-.4f)>1e-6f || q.z!=90) return 33;
  // Smoke-only Noise at 2x doubles inlet density, with lift already
  // expressed per two density units. Only a fuel domain clamps it.
  p.fade_0=0;
  p.premixed_0=0;
  step({2,0,100,0});
  if (q.x!=2 || q.z!=100) return 34;
  step({0,.04f,0,0});
  if (std::abs(q.y-.02f)>1e-6f || std::abs(q.x-.0375f)>1e-6f || q.w!=0) return 36;
  p.premixed_0=1;
  step({2,0,100,0});
  if (q.x!=1) return 35;
  return 0;
}
