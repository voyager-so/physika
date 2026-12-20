// SPDX-License-Identifier: MIT OR Apache-2.0
// Small shot harness. Each input frame carries new markers and linear box tracks.
#include "core/grid.h"
#include "gpu/device.h"
#include "motion.h"
#include "gpu/frame_storage.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>

using namespace physika;
using namespace physika::gpu;
using namespace physika::core;

using liquid::Box;
#include "solve.h"
static void advance(Device &device, FrameStorage &scratch, std::vector<Marker> &points, const std::vector<Box> &walls,
             float h, float viscosity, float duration, float density, uint32_t tick, std::vector<uint64_t> &ids,const liquid::FlowBudget &flow) {
  for (auto &b : walls) {
    for (float x:b)
      if (!std::isfinite(x) || std::abs(x)>100000) throw Error("liquid.input","Invalid liquid collider",
          "Check collider coordinates and velocities.");
    for (int a=0;a<3;++a)
      if (b[4+a]<=0) throw Error("liquid.input","Empty liquid collider",
          "Give each box a positive size on every axis.");

  }
  std::vector<std::unique_ptr<Buffer>> buffers;
  Chunks chunks;
  auto alloc=[&](size_t bytes, Memory m=Memory::device) -> Buffer& {
    return *buffers.emplace_back(device.allocate({bytes,m}));
  };
  auto upload=[&](const void *data,size_t bytes) {
    auto &b=alloc(bytes,Memory::upload);
    std::memcpy(b.mapped(),data,bytes);
    auto dst=alloc(bytes).view();
    chunks.push_back({"liquid.upload",1,{Copy{b.view(),dst},Barrier{}}});
    return dst;
  };
  uint32_t samples=liquid::markerLimit;
  liquid::Interval interval(device,walls,h,duration,samples);
  auto &service=*interval.service;
  world::Storage storage(device,service.plan(),0);
  auto views=storage.views(0,0);
  Step step{views,views,chunks,[&](const View &v,ByteView src) {
    auto dst=v.pages.at(0);
    if (src.size>dst.bytes) throw Error("liquid.input","Incomplete liquid collider data",
          "Re-export the liquid colliders.");
    dst.bytes=src.size;
    auto &b=alloc(src.size,Memory::upload);
    std::memcpy(b.mapped(),src.data,src.size);
    chunks.push_back({"liquid.upload",1,{Copy{b.view(),dst},Barrier{}}});
  }};
  Views shapes;
  for (auto &[hash,bytes]:interval.assets.all())
    shapes[hex(hash)]={{upload(bytes.data(),bytes.size())},bytes.size(),1,uint32_t(bytes.size())};
  service.bake(step,shapes);
  auto sweep=service.prepare(step,{interval.start,interval.end,duration,{}});
  auto &status=alloc(16,Memory::readback);
  auto required=sweep.required;
  required.bytes=16;
  chunks.push_back({"liquid.status",1,{Barrier{},Copy{required,status.view()},Barrier{}}});
  auto ready=device.executor().run(chunks,interval.end.ready,0,{});
  device.wait(ready.signal);
  device.executor().collect();
  chunks.clear();
  auto needs=static_cast<uint32_t*>(status.mapped());
  if (needs[0] || needs[1]>65536 || needs[2]>65536 || needs[3]>128)
    throw Error("liquid.capacity","Liquid study exceeds collider capacity",
                "Use fewer colliders or reduce collider travel per frame.");
  auto flush=[&] {
    auto r=device.executor().run(chunks,device.completed(),0,{});
    device.wait(r.signal);
    device.executor().collect();
    chunks.clear();
  };
  std::vector<liquid::Load> loads(service.receivers().size());
  liquid::ParticleIds previous{ids.data(),ids.size()};
  liquid::Projection report{};
  auto rows=liquid::advance(scratch,points,step,service,flush,h,viscosity,duration,{0,0,-9.81f},needs[3],density,loads,tick,previous,{},{},nullptr,&report,flow);
  for (auto &load:loads) {
    std::cout<<"TRACTION "<<tick;
    for (auto v:load.linear) std::cout<<" "<<v*0x1p-32;
    for (auto v:load.angular) std::cout<<" "<<v*0x1p-32;
    std::cout<<"\n";
  }
  std::cout<<"PROJECTION "<<tick<<" "<<report.residual<<" "<<report.discarded<<"\n";
  std::vector<uint64_t> next;
  next.reserve(rows.size());
  for (auto row:rows) next.push_back(previous.at(tick,row));
  ids.swap(next);
}
void physika::liquid::study(const std::filesystem::path &input, const std::filesystem::path &output,
                            gpu::Session *session) {
  std::ifstream in(input,std::ios::binary);
  std::ofstream out(output,std::ios::binary);
  in.exceptions(std::ios::failbit|std::ios::badbit);
  out.exceptions(std::ios::failbit|std::ios::badbit);
  auto device=gpu::acquire(session);
  gpu::FrameStorage storage(*device), scratch(*device);
  liquid::warm_liquid(storage);
  std::vector<Marker> points;
  std::vector<uint64_t> ids;
  uint32_t tick=0;
  while (in.peek()!=EOF) {
    float params[4];
    uint32_t counts[2];
    in.read(reinterpret_cast<char*>(params),sizeof(params));
    in.read(reinterpret_cast<char*>(counts),sizeof(counts));
    auto [h,nu,dt,density]=params;
    if (!(h>=.01f && h<=1 && nu>=0 && nu<=1 && dt>0 && dt<=.1f && std::isfinite(density) && density>0)
        || !counts[1] || counts[1]>1024 || points.size()+counts[0]>liquid::markerLimit)
      throw Error("liquid.input","Invalid liquid study frame",
          "Check voxel size, density, frame interval and marker count.");
    auto first=points.size();
    points.resize(first+counts[0]);
    if (points.empty()) throw Error("liquid.input","Empty liquid study",
          "Add a liquid source at the start of the bake.");
    std::vector<Box> walls(counts[1]);
    in.read(reinterpret_cast<char*>(points.data()+first),counts[0]*sizeof(Marker));
    in.read(reinterpret_cast<char*>(walls.data()),walls.size()*sizeof(Box));
    // The study format encodes a planar port as a swept slab. Collapse
    // its time strata onto their common normal plane before integration.
    FlowBudget flow;
    if(first<points.size() && points[first][7]>0) {
      auto &m=points[first];
      float speed=std::hypot(m[4],m[5],m[6]);
      if(!(speed>0)) throw stateError("Empty study inlet velocity");
      Vec3 direction{m[4]/speed,m[5]/speed,m[6]/speed};
      std::array<double,4> sum{};
      for(size_t i=first;i<points.size();++i) {
        auto &p=points[i];
        if(!(p[3]>0)) throw stateError("Invalid study inlet weight");
        for(int a=0;a<3;++a) sum[a]+=double(p[a])*p[3];
        sum[3]+=p[3];
      }
      auto &center=flow.plane.center;
      for(int a=0;a<3;++a) center[a]=float(sum[a]/sum[3]);
      double area=sum[3]*.125*h*h*h/(dt*speed);
      flow.plane.radius=float(std::sqrt(area/3.141592653589793));
      std::map<Vec3,float> rate;
      for(size_t i=first;i<points.size();++i) {
        auto &p=points[i];
        float offset=0;
        for(int a=0;a<3;++a) offset+=(p[a]-center[a])*direction[a];
        Vec3 start{};
        for(int a=0;a<3;++a) start[a]=p[a]-offset*direction[a];
        rate[start]+=p[3]/dt;
      }
      for(auto &[x,q]:rate)
        flow.prescribed.push_back({x[0],x[1],x[2],q,m[4],m[5],m[6],0});
      flow.rate=2*speed/h;
      points.resize(first);
    }
    ++tick;
    storage.begin_frame();
    scratch.begin_frame();
    ::advance(storage,scratch,points,walls,h,nu,dt,density,tick,ids,flow);
    uint32_t count=uint32_t(points.size());
    out.write(reinterpret_cast<char*>(&count),4);
    out.write(reinterpret_cast<char*>(points.data()),count*sizeof(Marker));
  }
  out.close();
}
