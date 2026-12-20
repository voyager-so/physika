// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "world/colliders.h"
#include "world/storage.h"
#include <cstring>

namespace physika::liquid {
using Box = std::array<float,12>;

// One linear segment from the study track. The world owns both endpoint slots
// until the collider queries for this interval have completed.
struct Interval {
  world::PoseDemand demand;
  world::Storage slots;
  std::unique_ptr<world::PoseRing> ring;
  core::Assets assets;
  std::unique_ptr<world::Colliders> service;
  world::Poses start, end;

  Interval(gpu::Device &device, const std::vector<Box> &boxes, float h, float dt, uint32_t samples)
      : demand{h,uint32_t(boxes.size()),0,1,1},
        slots(device,world::pose_plan(demand,2,device.limits()),0),
        ring(world::pose_ring(demand,2,device,slots.views(0,0))) {
    using namespace core;
    Generation g{};
    g.knot_h=h;
    for (auto &schema : world::pose_schema(demand))
      g.tables.try_emplace(schema.name,schema);
    auto &t=g.tables.at("pieces");
    t.resize(demand.pieces);
    for (auto &col:t.schema().columns)
      std::memset(t.data(t.index(col.name)),0,col.stride()*t.count());
    std::vector<world::Solid> solids;
    for (uint32_t i=0;i<t.count();i++) {
      auto &b=boxes[i];
      auto hash=assets.insert(encode_shape({"BOX",2,{b[4],b[5],b[6]}}));
      solids.push_back({i+1,hash,{1,1,1},0});
      t.get<Id>("id")[i]=i+1;
      t.get<uint32_t>("flags")[i]=alive;
      t.get<float>("orient",4)[4*i+3]=1;
      std::fill_n(t.get<float>("scale",3)+3*i,3,1.f);
      std::copy_n(b.data(),3,t.get<float>("P",3)+3*i);
      std::copy_n(b.data()+8,3,t.get<float>("v",3)+3*i);
    }
    start=ring->seed(g,device.executor());
    g.tick.k=1;
    for (uint32_t i=0;i<3*t.count();i++) t.get<float>("P",3)[i]+=dt*t.get<float>("v",3)[i];
    end=ring->publish(g,device.executor(),{}).value();
    service=world::colliders(assets,solids,{h,0,65536,65536,samples},device.limits());
    service->warm(device);
  }
};
}
