// SPDX-License-Identifier: MIT OR Apache-2.0
#include "gpu/backend.h"
#include "capi/cli.h"
#include "sample_volume.h"
#include "world/module.h"
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace physika;
static void check(bool ok) {
  if (!ok) throw std::runtime_error("Device world invariant failed");
}
struct Host {
  vs_world *world;
  uint64_t lease = 0, first = 0, ready = 0;
  int samples = 0;
  bool cancel = true;
};
static int sample(void *ctx, const vs_sample *s) {
  auto &h = *static_cast<Host *>(ctx);
  check(s->tick==h.samples && s->generation==uint64_t(h.samples+1));
  bool found = false;
  for (size_t i=0;i<s->count;++i) {
    auto &c = s->columns[i];
    if (std::strcmp(c.table,"pieces") || std::strcmp(c.name,"P")) continue;
    found = true;
    check(!c.host && c.n_pages==1 && c.pages[0].bytes==24 && c.ready>h.ready);
    h.ready = c.ready;
    if (!h.samples) {
      h.first = c.pages[0].buffer;
      vs_error error{};
      check(vs_lease(h.world,s->generation,&h.lease,&error)==VS_OK);
      uint64_t extra;
      check(vs_lease(h.world,s->generation,&extra,&error)==VS_ERROR && error.code==VS_LEASE);
    } else check(h.first!=c.pages[0].buffer);
  }
  check(found);
  ++h.samples;
  return 0;
}
static int progress(void *ctx, const char *json) {
  auto &h = *static_cast<Host *>(ctx);
  if (h.samples==1 && h.cancel && std::strstr(json,"submitted")) {
    h.cancel=false;
    return 1;
  }
  return 0;
}
struct Reader final : world::Module {
  int attempts = 0;
  core::Id mesh = 0;
  world::Declaration declare(const core::Intent &, const world::WorldInfo &) const override {
    world::Declaration d;
    d.where = world::Residency::gpu;
    d.reads = {{"pieces","P"}};
    d.demand.poses = {.25f,2,4,32,32};
    d.demand.colliders = {.25f,256,1024,1024,0};
    d.demand.arrays = {{"test/count",1,4}};
    d.demand.uploads = 4;
    return d;
  }
  void init(world::Context &ctx) override { check(ctx.gpu && !ctx.gpu->motion); }
  world::StepResult step(world::Context &ctx, const core::Tick &t) override {
    auto &gpu = *ctx.gpu;
    check(gpu.motion && gpu.motion->end.tick==t.k && gpu.motion->start.tick==t.k-1);
    check(gpu.colliders && gpu.sweep && ctx.subdivisions);
    if (mesh) {
      auto &samples=gpu.motion->samples;
      check(samples.size()==2 && samples[0].id==mesh && samples[1].id==mesh);
      check(samples[0].frac==0 && samples[1].frac==1);
      check(samples[0].vertices.capacity==3 && samples[1].vertices.capacity==3);
      check(samples[0].vertices.pages[0].buffer!=samples[1].vertices.pages[0].buffer);
    }
    ctx.next.warnings.push_back("read");
    gpu.step.upload(gpu.step.next.at("test/count"),{&ctx.subdivisions,4});
    if (++attempts==1) return {world::StepResult::refine,{}};
    return {};
  }
  void checkpoint(core::Checkpoint&, world::Context*) override {}
};
int main() try {
  auto device = gpu::open();
  auto borrowed = static_cast<gpu::Backend &>(*device).borrow();
  auto read = [](const char *name) {
    std::ifstream f(name);
    return std::string(std::istreambuf_iterator<char>(f), {});
  };
  auto m=read("manifest.json"), s=read("scene.json");
  auto block = [](void *, const vs_ref *r, void *data) {
    std::ifstream file("packs/scene.pack",std::ios::binary);
    file.seekg(r->offset);
    return file.read(static_cast<char *>(data),r->bytes) ? 0 : 1;
  };
  for (auto budget : {1ull,128ull<<20}) {
    vs_open_info options{VS_ABI,1,0,budget,0,1,&borrowed};
    vs_world_info out{};
    vs_error error{};
    Host host{vs_open(&options,&out,&error)};
    check(host.world && out.timeline && out.timeline!=borrowed.host_timeline);
    vs_usage usage{"pieces","P",VS_VERTEX};
    int status=vs_load(host.world,m.data(),m.size(),s.data(),s.size(),&usage,1,block,nullptr,&error);
    if (budget==1) check(status==VS_ERROR && error.code==VS_BUDGET);
    else {
      check(status==VS_OK);
      vs_callbacks cb{&host,sample,progress};
      check(vs_advance(host.world,2,&cb,&error)==VS_CANCELLED && host.samples==1);
      check(vs_advance(host.world,2,&cb,&error)==VS_OK && host.samples==3);
      auto r=device->executor().run({{"host",1,{gpu::Barrier{}}}},0,0,{});
      // Close first: the lease keeps the device pages, and the final release
      // frees the world after the host timeline reaches r.signal.
      vs_close(host.world);
      vs_release(host.world,host.lease,r.signal);
      continue;
    }
    vs_close(host.world);
  }
  auto &limits = device->limits();
  if (limits.software || !gpu::supports_smoke(limits.bindings, limits.binding_bytes)) return 77;
  // A renderer lends its device and receives live sparse pages through ABI 2.
  // Import the returned ranges into the host executor for a shader dispatch.
  {
    auto manifest = m;
    manifest.replace(manifest.find("\"intent\":[]"), 11, R"("intent":[{"kind":"smoke","name":"cloud",
      "targets":["A"],"material":"concrete_dust","solver":"smoke","amount":1,"voxel":0.25,
      "turbulence":0.68,"profile":{"area":0.18,"life":2.6,"fall":0.16}}])");
    manifest.replace(manifest.find("\"grids\":{}"), 10, R"("grids":{"dust.0":{"h":0.25,"clip":null,"fields":[
      {"name":"density","type":"f32","unit":"1/m","class":"fog","roles":3,"background":[0]},
      {"name":"vel","type":"f32x3","unit":"m/s","class":"vector","roles":3,"background":[0,0,0]}]}})");
    vs_open_info cpu{VS_ABI,1,0,0,0,0,nullptr};
    vs_world_info plain{};
    vs_error failure{};
    gpu::Session recovery;
    std::unique_ptr<vs_world, decltype(&vs_close)> reader(vs_open(&cpu,&plain,&failure),vs_close);
    check(reader && !plain.timeline);
    if (vs_load(reader.get(),manifest.data(),manifest.size(),s.data(),s.size(),nullptr,0,block,nullptr,&failure))
      throw std::runtime_error(failure.json);
    struct Readback {
      bool visible = false;
      std::vector<std::string> indexes;
    } result;
    vs_callbacks readback{};
    readback.ctx = &result;
    readback.read = block;
    readback.sample = [](void *ctx, const vs_sample *sample) {
      auto &output = *static_cast<Readback *>(ctx);
      output.indexes.emplace_back(sample->index_json);
      for (size_t i=0; i<sample->count; ++i) {
        auto &c = sample->columns[i];
        if (std::strcmp(c.table,"dust.0") || std::strcmp(c.name,"density") || !c.count) continue;
        check(c.host && !c.n_pages && !c.ready);
        auto data = static_cast<const float *>(c.host);
        output.visible |= std::any_of(data,data+c.count,[](float d) { return d>0; });
      }
      return 0;
    };
    if (vs_advance(reader.get(),2,&readback,&failure)) throw std::runtime_error(failure.json);
    check(result.visible && result.indexes.size() == 3);
    // Recover the committed prefix without calling the output sink or
    // publishing duplicate samples. The next tick must reproduce exactly.
    check(cli::replay(*reader, 1, &recovery, manifest, s, {}, 1, readback, &failure) == VS_OK);
    check(result.indexes.size() == 3);
    check(vs_advance(reader.get(), 2, &readback, &failure) == VS_OK);
    check(result.indexes.size() == 4 && result.indexes[2] == result.indexes[3]);
    reader.reset();

    vs_open_info config{VS_ABI,1,0,0,0,1,&borrowed};
    vs_world_info out{};
    vs_error error{};
    std::unique_ptr<vs_world, decltype(&vs_close)> plume(vs_open(&config,&out,&error),vs_close);
    check(plume && out.timeline);
    vs_usage usage{"dust.0","density",VS_STORAGE};
    if (vs_load(plume.get(),manifest.data(),manifest.size(),s.data(),s.size(),&usage,1,block,nullptr,&error))
      throw std::runtime_error(error.json);
    auto host = borrowed;
    host.host_timeline = out.timeline;
    auto consumer = gpu::open(&host);
    consumer->warm({"sample_volume",gpu::embedded::sample_volume,{1,1,1},5});
    struct Probe { gpu::Backend &gpu; bool positive = false; } probe{static_cast<gpu::Backend &>(*consumer)};
    vs_callbacks cb{};
    cb.ctx = &probe;
    cb.sample = [](void *ctx, const vs_sample *sample) {
      auto &p = *static_cast<Probe *>(ctx);
      std::map<std::string,vs_page> pages;
      uint64_t ready = 0;
      for (size_t i=0; i<sample->count; ++i) {
        auto &c = sample->columns[i];
        if (std::strcmp(c.table,"dust.0") || !c.count) continue;
        check(!c.host && c.ready && c.n_pages==1 && (!ready || ready==c.ready));
        ready = c.ready;
        pages.emplace(c.name,c.pages[0]);
      }
      if (!pages.count("keys")) return 0;
      auto tiles = uint32_t(pages.at("keys").bytes/12);
      check(pages.at("density").bytes == 512ull*tiles*sizeof(float));
      auto mask = p.gpu.allocate({4,gpu::Memory::upload});
      *static_cast<uint32_t *>(mask->mapped()) = uint32_t(pages.at("lookup").bytes/8-1);
      auto peaks = p.gpu.allocate({4ull*tiles,gpu::Memory::device});
      auto dst = p.gpu.allocate({4ull*tiles,gpu::Memory::readback});
      gpu::Pages inputs{pages.at("keys"),pages.at("lookup"),pages.at("density")};
      for (auto page : inputs) check(p.gpu.sizes.emplace(page.buffer,page.offset+page.bytes).second);
      gpu::Dispatch draw{"sample_volume",{tiles,1,1},inputs};
      draw.bindings.push_back(mask->view());
      draw.bindings.push_back(peaks->view());
      auto r = p.gpu.executor().run({{"volume",tiles,{draw,gpu::Barrier{},gpu::Copy{peaks->view(),dst->view()}}}},
                                    0,ready,{});
      p.gpu.wait(r.signal);
      p.gpu.executor().collect();
      for (auto page : inputs) p.gpu.sizes.erase(page.buffer);
      auto values = static_cast<float *>(dst->mapped());
      for (size_t j=0; j<tiles; ++j) {
        check(values[j]>=0);
        p.positive |= values[j]>0;
      }
      return 0;
    };
    if (vs_advance(plume.get(),2,&cb,&error)) throw std::runtime_error(error.json);
    check(probe.positive);
  }
  world::WorldInfo options{1,0,0,0,0};
  options.device = gpu::open(&borrowed);
  world::World w(options);
  core::vsim::Directory dir{"."};
  auto intent = core::vsim::load(m,s,[&](auto &b, void *p){dir.read(b,p);});
  std::vector<std::unique_ptr<world::Module>> downstream;
  downstream.push_back(std::make_unique<Reader>());
  w.load(std::move(intent),{},std::move(downstream));
  world::Callbacks cb;
  int seen = 0;
  cb.sample = [&](const core::Generation &g) {
    check(g.tick.k==seen++);
    check(std::count(g.warnings.begin(),g.warnings.end(),"read")==int(g.tick.k>0));
    return true;
  };
  check(w.advance(2,cb) && seen==3);
  // Animate a passive mesh once, then hold its last sample over the following tick.
  auto animated=core::vsim::load(m,s,[&](auto &b, void *p){dir.read(b,p);});
  auto &pieces=animated.initial.at("pieces");
  auto row=pieces.get<uint8_t>("rigid.active")[0] ? 1u : 0u;
  auto id=pieces.get<core::Id>("id")[row];
  check(!pieces.get<uint8_t>("rigid.active")[row]);
  core::Shape mesh{"MESH",2,{-1,-1,0,1,-1,0,0,1,0}};
  auto prototype=animated.prototypes.at(pieces.get<uint32_t>("proto")[row]);
  prototype.collision=animated.assets.insert(core::encode_shape(mesh));
  pieces.get<uint32_t>("proto")[row]=uint32_t(animated.prototypes.size());
  animated.prototypes.push_back(prototype);
  mesh.data[8]=.02f;
  auto moved=animated.assets.insert(core::encode_shape(mesh));
  animated.schemas["rigid.deform"]={"rigid.deform",{{"id",core::Type::u64},{"shape",core::Type::u32,4}}};
  core::Track track{1,1,"rigid.deform",1};
  track.columns["id"]={{core::hash({&id,8}),"scene",0,8}};
  track.columns["shape"]={{core::hash({moved.data(),16}),"scene",8,16}};
  animated.tracks={track};
  world::World moving(options);
  auto reader=std::make_unique<Reader>();
  reader->mesh=id;
  std::vector<std::unique_ptr<world::Module>> observers;
  observers.push_back(std::move(reader));
  moving.load(std::move(animated),{},std::move(observers));
  seen=0;
  cb.read=[&](auto &b,void *dst) {
    if (b.offset) std::memcpy(dst,moved.data(),16);
    else std::memcpy(dst,&id,8);
  };
  check(moving.advance(2,cb) && seen==3);
  std::cout<<"PASS borrowed device world\n";
} catch (const core::Error &e) {
  std::cerr<<e.what()<<"\n";
  return e.code=="gpu.absent" ? 77 : 1;
}
