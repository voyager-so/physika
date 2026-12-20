// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world/storage.h"
#include "world/poses.h"
#include <cstring>
#include <cmath>
#include <fstream>
#include <iterator>

using namespace physika;
using namespace gpu;
using namespace world;
using namespace core;
static void check(bool value) {
  if (!value) throw std::runtime_error("Pose invariant failed");
}
struct BlockBuffer : Buffer {
  Bytes bytes;
  explicit BlockBuffer(size_t n) : bytes(n) {}
  Page view() const override { return {uintptr_t(bytes.data()),0,bytes.size()}; }
  void *mapped() override { return bytes.data(); }
};
struct TestDevice : Device, Executor {
  Limits caps{};
  Cost allocated{};
  Value done = 0, signal = 0;
  TestDevice(bool unified) { caps.unified = unified; caps.binding_bytes = 16; }
  const Limits &limits() const override { return caps; }
  Cost overhead() const override { return {}; }
  Cost cost(Allocation a) const override {
    return a.memory == Memory::device ? Cost{0,a.bytes+8} : Cost{a.bytes+8,0};
  }
  std::unique_ptr<Buffer> allocate(Allocation a) override {
    allocated.host += cost(a).host;
    allocated.device += cost(a).device;
    return std::make_unique<BlockBuffer>(a.bytes);
  }
  void warm_group(const std::vector<Kernel> &) override {}
  void *timeline() const override { return nullptr; }
  Value completed() const override { return done; }
  void wait(Value v) override { done = std::max(done,v); }
  void wait_host(Value) override { check(false); }
  Executor &executor() override { return *this; }
  std::vector<Timing> collect() override { return {}; }
  Receipt run(const Chunks &chunks, Value, Value, const std::function<bool(Progress)> &cb) override {
    size_t n = 0;
    for (auto &chunk : chunks) {
      for (auto &cmd : chunk.commands)
        if (auto c = std::get_if<Copy>(&cmd))
          std::memcpy(reinterpret_cast<void *>(c->dst.buffer+c->dst.offset),
                      reinterpret_cast<void *>(c->src.buffer+c->src.offset), c->src.bytes);
      ++n;
      if (cb && !cb({n,chunks.size(),++signal})) return {signal,n,true};
    }
    return {++signal,n,false};
  }
};
static void exercise(bool unified) {
  auto read = [](const char *name) {
    std::ifstream file(name);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  vsim::Directory dir{"."};
  auto in = vsim::load(read("manifest.json"), read("scene.json"), [&](auto &b, void *p){dir.read(b,p);});
  Generation g{};
  g.tables.emplace("pieces",std::move(in.initial.at("pieces")));
  for (auto name : {"knots","events","event_sites"}) g.tables.try_emplace(name,in.schemas.at(name));
  TestDevice dev(unified);
  PoseDemand d{1,2,2,1,1};
  auto plan = pose_plan(d,2,dev.caps);
  plan.push_back({"grid/vel",3,12,BOTH});
  plan.push_back({"grid/state",3,12,STATE});
  auto cost = estimate(dev,plan,1);
  Storage storage(dev,plan,1);
  check(cost.host == dev.allocated.host && cost.device == dev.allocated.device);
  auto v = storage.views(0,1), next = storage.views(2,3);
  check(v.at("grid/vel").pages[0].buffer != next.at("grid/vel").pages[0].buffer);
  check(v.at("grid/state").pages[0].buffer == next.at("grid/state").pages[0].buffer);
  auto ring = pose_ring(d,2,dev,v);
  auto &p = g.tables.at("pieces");
  p.reserve(3);
  p.resize(3);
  auto ids = p.get<Id>("id");
  ids[2] = 1;
  auto flags = p.get<uint32_t>("flags");
  flags[0] = flags[1] = alive;
  flags[2] = 0;
  std::fill_n(p.get<float>("orient",4)+8,4,0.f);
  auto x = p.get<float>("P",3);
  auto original = *x;
  *x = NAN;
  try { ring->publish(g,dev,{}); check(false); } catch (const Error &e) { check(e.code=="world.poses"); }
  *x = original;
  if (ids[0] < ids[1]) std::swap(ids[0],ids[1]);
  {
    auto& reports = g.tables.at("events");
    reports.reserve(2);
    reports.resize(2);
    std::fill_n(reports.get<uint32_t>("site_first"), 2, 0u);
    std::fill_n(reports.get<uint32_t>("site_count"), 2, 0u);
    auto motion = pose_ring({1,2,2},2,dev,v);
    Chunks uploads;
    auto signal = dev.signal;
    auto batch = motion->publish(g,dev,{},&uploads);
    check(dev.signal == signal && uploads.empty() == unified);
    if (!unified) {
      check(std::holds_alternative<Barrier>(uploads.back().commands.back()));
      dev.run(uploads,0,0,{});
    }
    check(batch && *reinterpret_cast<Id *>(batch->pieces.columns.at("id").pages[0].buffer)==ids[1]);
    check(batch && batch->pieces.count == 2 && !batch->events.count && batch->events.columns.empty());
    try { ring->publish(g,dev,{}); check(false); } catch (const Error &e) { check(e.code=="world.poses"); }
    reports.resize(0);
  }
  auto start = ring->publish(g,dev,{});
  check(start && *reinterpret_cast<Id *>(start->pieces.columns.at("id").pages[0].buffer)==ids[1]);
  g.tick = in.clock.at(1);
  try { ring->publish(g,dev,{}); check(false); } catch (const Error &e) { check(e.code=="world.poses"); }
  g.knot_h = 0;
  auto &t = g.tables.at("knots");
  t.reserve(2);
  t.resize(2);
  for (unsigned i = 0; i < 2; ++i) {
    t.get<Id>("id")[i] = ids[1-i];
    t.get<float>("frac")[i] = .5f;
    std::copy_n(p.get<float>("P",3)+3*(1-i),3,t.get<float>("P",3)+3*i);
    std::copy_n(p.get<float>("orient",4)+4*(1-i),4,t.get<float>("orient",4)+4*i);
  }
  t.get<float>("P",3)[0] += 1;
  if (!unified) check(!ring->publish(g,dev,[](Progress){return false;}));
  auto end = ring->publish(g,dev,{});
  check(end && end->knots.count == 1 && bool(end->ready) != unified);
  ring->retire(0,1000);
  g.tick = in.clock.at(2);
  t.get<float>("orient",4)[4] = 1;
  t.get<float>("orient",4)[7] = 0;
  check(ring->publish(g,dev,{})->knots.count == 2 && dev.done == 1000);
  ring->retire(2,0);
  flags[1] = 0;
  auto retired = ring->publish(g,dev,{});
  check(retired && retired->pieces.count == 1 && retired->knots.count == 1);
  ring->retire(1,0);
  g.tick.k = 3;
  flags[1] = alive;
  auto born = ring->publish(g,dev,{});
  check(born && born->pieces.count == 2 && born->knots.count == 1);
  auto jumps = reinterpret_cast<uint32_t *>(born->pieces.columns.at("jump").pages[0].buffer);
  check(jumps[0] == 1 && jumps[1] == 0);
}
int main() { exercise(true); exercise(false); }
