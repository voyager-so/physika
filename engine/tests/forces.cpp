// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world/field_record.h"
#include "world/storage.h"
#include "world/program.h"
#include "force_program.h"
#include <iostream>
using namespace physika;
using namespace world;
static void check(bool ok) {
  if (!ok) throw std::runtime_error("Force comparison failed");
}
static void programs(gpu::Device &d) {
  core::ForceProgram source{
    "p.id == bodies.b.id ? -p.velocity : inputs.k * (bodies.b.position - p.position)",
    "cross(p.velocity, float3(0, 0, 1))", {1, 2}, {{"k", {2}}}, {{"b", 2}}};
  auto p = compile(source, [](core::Id id) { return uint32_t(id-1); });
  float state[]{1,0,0,1, 0,1,0,0, 3,0,0,1, 2,0,0,0};
  float ref[12]{}, zero[12]{};
  evaluate(p,state,2,0,0,0,2,ref);
  check(ref[0]==4 && ref[3]==1 && ref[6]==-2 && ref[10]==-2);
  d.warm({"force_program",gpu::embedded::force_program,{64,1,1},5});
  uint32_t params[]{2,uint32_t(p.code.size()/4),0,0,p.force,p.torque};
  gpu::Plan plan{{"params",6,4},{"code",uint32_t(p.code.size()),4},{"targets",2,4},
                 {"state",16,4},{"out",12,4},{"read",12,4,core::SCRATCH,gpu::Memory::readback},
                 {"upload",512,4,core::SCRATCH,gpu::Memory::upload}};
  Storage storage(d,plan,0);
  auto views=storage.views(0,1);
  gpu::Chunks chunks;
  Uploads uploads(views.at("upload"));
  gpu::Pages bindings;
  auto bind = [&](const char *name, const void *data, size_t size) {
    uploads.copy(chunks,views.at(name),{data,size});
    bindings.push_back(views.at(name).pages[0]);
  };
  bind("params",params,sizeof(params));
  bind("code",p.code.data(),4*p.code.size());
  bind("targets",p.targets.data(),8);
  bind("state",state,sizeof(state));
  bind("out",zero,sizeof(zero));
  chunks.push_back({"program",2,{gpu::Dispatch{"force_program",{1,1,1},bindings},gpu::Barrier{}}});
  chunks.push_back({"read",2,{gpu::Copy{views.at("out").pages[0],views.at("read").pages[0]}}});
  d.wait(d.executor().run(chunks,0,0,{}).signal);
  auto result=static_cast<float *>(views.at("read").mapped[0]);
  for (unsigned i=0;i<12;++i) check(ref[i]==result[i]);
}

int main() try {
  std::vector<core::Track> tracks{{1,0,"pieces",100,{}}};
  check(fluid_field_capacity(tracks).bytes()==0);
  tracks.push_back({1,0,"fluid.field",3,{}});
  tracks.push_back({2,0,"fluid.field",1,{}});
  check(fluid_field_capacity(tracks).bytes()==fluidPayloadLimit+3*128);
  Forces f{};
  Field field{};
  field.type="WIND";
  field.shape="POINT";
  field.falloff="SPHERE";
  field.strength=24;
  field.fps=24;
  field.weight=1;
  field.axis[2]=1;
  field.distance.maximum=-1;
  append_field(f,field,0x100000001ull,0);
  field.type="TURBULENCE";
  field.size=2;
  field.seed=123;
  field.noise=.5;
  for (int i=0;i<256;++i) field.permutation[i]=uint8_t(i*37);
  append_field(f,field,0,3);
  float grid[]{2,2,2, 0,0,0, 2,0,0, 0,2,0, 2,2,0, 0,0,2, 2,0,2, 0,2,2, 2,2,2};
  field.type="GRID";
  field.geometry={reinterpret_cast<const std::byte *>(grid),9};
  field.strength=1;
  append_field(f,field,0,0);
  constexpr uint32_t n=65;
  uint64_t ids[n]{0x100000001ull,1};
  float P[3*n]{},v[3*n]{},ref[3*n]{};
  for (uint32_t i=0;i<3*n;++i) P[i]=float(int(i)-70)/11;
  evaluate(f,{ids,P,v,nullptr},n,ref);
  check(!ref[0] && !ref[1] && !ref[2] && ref[5]>.5f);
  auto d=gpu::open();
  programs(*d);
  warm_forces(*d);
  gpu::Plan plan{{"forces/params",4,4},{"records",3,128},{"payload",91,4},{"ids",n,8},
                  {"P",n,12},{"v",n,12},{"samples",3*n,16},{"out",n,12},
                  {"read",n,12,core::SCRATCH,gpu::Memory::readback},
                  {"upload",1024,4,core::SCRATCH,gpu::Memory::upload}};
  Storage storage(*d,plan,0);
  auto views=storage.views(0,1);
  gpu::Chunks chunks;
  Uploads uploads(views.at("upload"));
  gpu::Step step{views,views,chunks,[&](auto &dst,auto bytes){uploads.copy(chunks,dst,bytes);}};
  step.upload(views.at("records"),{f.records.data(),f.records.size()});
  step.upload(views.at("payload"),{f.payload.data(),f.payload.size()});
  step.upload(views.at("ids"),{ids,sizeof(ids)});
  step.upload(views.at("P"),{P,sizeof(P)});
  step.upload(views.at("v"),{v,sizeof(v)});
  evaluate(step,views.at("records"),views.at("payload"),f.count,
           {views.at("ids"),views.at("P"),views.at("v"),views.at("samples")},n,views.at("out"));
  chunks.push_back({"read",n,{gpu::Copy{views.at("out").pages[0],views.at("read").pages[0]}}});
  d->wait(d->executor().run(chunks,0,0,{}).signal);
  auto result=static_cast<float *>(views.at("read").mapped[0]);
  for (unsigned i=0;i<3*n;++i) check(std::abs(ref[i]-result[i])<1e-5f);
  std::cout<<d->limits().device<<" force parity passed\n";
} catch (const core::Error &e) {
  std::cerr<<e.code<<" "<<e.what()<<"\n";
  return e.code=="gpu.absent" ? 77 : 1;
}
