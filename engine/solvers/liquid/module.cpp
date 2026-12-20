// SPDX-License-Identifier: MIT OR Apache-2.0
#include "module.h"
#include "solve.h"
#include "liquid_step.h"
#include "gpu/frame_storage.h"
#include <algorithm>

namespace physika::liquid {
using namespace world;
void warm_liquid(Device &device) {
  auto kernels=pressure::Solver::kernels();
  kernels.push_back(world::Colliders::kernel());
  kernels.push_back(world::Colliders::face_kernel());
  kernels.push_back({"liquid_step",embedded::liquid_step,{128,1,1},30});
  device.warm_group(kernels);
}

namespace {
void check(bool valid) {
  if (!valid) throw Error("liquid.input","Invalid liquid source, schema or marker count",
                          "Check box dimensions, interval and voxel spacing");
}

struct Liquid final : Module {
  std::unique_ptr<gpu::FrameStorage> scratch;
  Projection reports[2]{};
  Balance balances[2]{};
  std::map<std::string,double> metrics(uint64_t serial) const override {
    auto &r=reports[serial&1];
    return {{"liquid_projection_fraction",balances[serial&1].error},
            {"pressure_residual_divergence",r.residual},
            {"pressure_discarded_divergence",r.discarded}};
  }
  std::map<std::string,double> totals(uint64_t serial) const override {
    auto &b=balances[serial&1];
    double kg=source.profile.at("density")*.125*h*h*h;
    return {{"liquid_admitted_kg",b.admitted*kg},{"liquid_rejected_kg",b.rejected*kg},
            {"liquid_drained_kg",b.drain*kg},{"liquid_escaped_kg",b.escape*kg},
            {"liquid_wall_work_j",b.work}};
  }
  Record source;
  std::string name;
  float h;
  bool affine() const { return source.parameters.count("apic") && source.parameters.at("apic")!=0; }
  static constexpr const char *axes[]={"liquid.Cx","liquid.Cy","liquid.Cz"};
  std::vector<Record::LiquidBox> drains;
  FlowBudget flows;
  std::shared_ptr<smoke::Feedback> feedback;
  Liquid(Record r, std::string n, std::shared_ptr<smoke::Feedback> f) : source(std::move(r)),name(std::move(n)),h(source.parameters.at("voxel")),feedback(std::move(f)) {
    for (auto &box:source.liquidBoxes)
      if (box.behavior=="OUTFLOW") drains.push_back(box);
    flows=budget();
  }

  Declaration declare(const Intent &in, const WorldInfo &info) const override {
    auto n=in.initial.at("pieces").count();
    check(info.limits && info.limits->bindings>=pressure::Solver::bindings_count && n && uint64_t(n)*in.substeps<=UINT32_MAX);
    Declaration d;
    d.where=Residency::gpu;
    d.resumable=true;
    d.reads={{"pieces","id"},{"knots","P"}};
    check(in.schemas.count(name));
    auto t=in.schemas.at(name);
    check(t.columns.size()==(affine() ? 10 : 7));
    if (affine()) for (auto axis:axes) {
      auto it=std::find_if(t.columns.begin(),t.columns.end(),[&](auto &c){return c.name==axis;});
      check(it!=t.columns.end() && it->type==Type::f32 && it->lanes==3 && it->roles==STATE);
      t.columns.erase(it);
    }
    for (auto &c:t.columns)
      check(c.roles==BOTH && (
            (c.lanes==1 && c.name=="liquid.id" && c.type==Type::u64) ||
            (c.lanes==1 && c.name=="liquid.phase" && c.type==Type::u32) ||
            (c.type==Type::f32 &&
            ((c.lanes==3 && (c.name=="P" || c.name=="v")) ||
             (c.lanes==1 && (c.name=="liquid.weight" || c.name=="liquid.area" ||
                              c.name=="liquid.age"))))));
    d.owns.push_back(in.schemas.at(name));
    auto &q=d.demand;
    auto events=in.initial.at("links").count()+64ull*n;
    check(events<=UINT32_MAX/32);
    q.poses={h,n,n*in.substeps,uint32_t(events),uint32_t(32*events)};
    q.colliders={h,8192,0,0,markerLimit};
    q.uploads=4ull<<20;
    // Peak scratch includes 22 transfer words per cell and a stencil mask per marker.
    // Each additional marker needs 32 B each for upload, working
    // state and readback, 36 B for drift, 44 B for contact data,
    // plus 24/20 B staging.
    auto entries=std::max(source.liquidBoxes.size()+1,flows.boxes.size());
    if (entries>info.limits->binding_bytes/sizeof(FlowBox))
      throw capacityError("Liquid source index exceeds device binding capacity");
    q.device=(1440ull<<20)+56ull*markerLimit+2ull*entries*sizeof(FlowBox);
    // Viscous walls carry two tangential velocities and two traction pairs.
    if (source.profile.at("viscosity")>0) q.device+=6ull*tileLimit*face_slots*sizeof(float);
    // Host-visible staging is charged on the host too (108 B/marker).
    // Include the source lattice, its volume sums and staging.
    q.host=uint64_t(markerLimit)*320+3ull*entries*sizeof(FlowBox)
           +flows.boxes.capacity()*sizeof(FlowBox)+flows.sections.capacity()*sizeof(Section)
           +flows.seeds.capacity()*sizeof(Marker);
    if (affine()) {
      // Upload, solver state and readback. On the host both transfer
      // buffers coexist with the marker gradients and vector headroom.
      q.device+=3ull*markerLimit*sizeof(Affine);
      q.host+=4ull*markerLimit*sizeof(Affine);
    }
    // A decoded field snapshot overlaps the upload and device buffers.
    // FrameStorage allocates both directly, outside the world upload ring.
    auto fieldBytes=fluid_field_capacity(in.tracks).bytes();
    q.device+=2*fieldBytes;
    q.host+=2*fieldBytes;
    return d;
  }
  void warm(Device &device) override {
    warm_liquid(device);
  }
  void release_scratch() override {
    scratch.reset();
  }
  void emit(FlowBudget &budget,const Source &box,int axis,Section section) const {
    auto size=box.size, centre=box.center, v=box.velocity;
    std::array<uint32_t,3> count{};
    uint32_t total=1;
    float weight=1;
    for(int a=0;a<3;a++) {
      check(size[a]>0 && size[a]<=100000 && std::abs(centre[a])<=100000 && std::abs(v[a])<=100000);
      count[a]=std::max(1u,uint32_t(std::round(2*size[a]/h)));
      if(a==axis) {
        float pitch=size[a]/count[a];
        centre[a]-=std::copysign(.5f*(size[a]-pitch),v[a]);
        size[a]=pitch;
        count[a]=1;
        budget.rate=std::max(budget.rate,std::abs(v[a])/pitch);
      }
      if (count[a]>markerLimit/total) throw capacityError("Liquid source exceeds marker capacity");
      total*=count[a];
      weight*=2*size[a]/(h*count[a]);
    }
    check(weight>0);
    auto &points=budget.seeds;
    budget.boxes.push_back({centre,weight,size,uint32_t(points.size()),count,uint32_t(axis+1)});
    budget.sections.push_back(section);
    for(uint32_t i=0;i<total;i++) {
      Marker m{};
      auto index=i;
      for(int a=2;a>=0;a--) {
        m[a]=centre[a]+size[a]*((2.f*(index%count[a])+1.f-count[a])/(2.f*count[a]));
        index/=count[a];
        m[4+a]=v[a];
      }
      if (points.size()>=markerLimit) throw capacityError("Liquid source exceeds marker capacity");
      m[3]=weight;
      points.push_back(m);
    }
  }
  FlowBudget budget() const {
    FlowBudget result;
    ports(source.liquidBoxes,[&](const Source &b,int axis,Section section) {
      emit(result,b,axis,section);
    });
    result.index();
    add_sinks(result);
    return result;
  }
  void add_sinks(FlowBudget &result) const {
    for (auto &box:drains)
      result.boxes.push_back({box.center,0,box.size,0,{},0});
    if (source.liquidBounds) {
      auto &[lo,hi]=*source.liquidBounds;
      result.boxes.push_back({lo,0,hi,0,{},1});
    }
  }
  void publish(Context &ctx,std::vector<Marker> &points, uint64_t tick=0,
               std::vector<uint32_t> rows={}, std::vector<Affine> gradients={}) {
    // The tick and original slot identify a birth
    // even when all older air particles have vented before a restart.
    check(tick<(1ull<<41));
    auto *previous=tick ? &ctx.previous->tables.at(name) : nullptr;
    if (source.liquidBounds || !drains.empty()) {
      FlowBudget sinks;
      add_sinks(sinks);
      // Keep source slots paired with survivors across domain exits.
      size_t kept=0;
      for (size_t i=0;i<points.size();++i) {
        if (int kind=sinks.outlet(points[i])) {
          auto &balance=balances[ctx.next.serial&1];
          (kind==1 ? balance.drain:balance.escape)+=std::max(0.f,points[i][3]);
          continue;
        }
        points[kept]=points[i];
        if (!rows.empty()) rows[kept]=rows[i];
        if (!gradients.empty()) gradients[kept]=gradients[i];
        ++kept;
      }
      points.resize(kept);
    }
    auto &t=ctx.next.tables.at(name);
    if (points.size()>t.capacity()) ctx.grow(t,uint32_t(points.size()));
    t.resize(uint32_t(points.size()));
    auto p=t.get<float>("P",3),v=t.get<float>("v",3),w=t.get<float>("liquid.weight");
    auto area=t.get<float>("liquid.area"), age=t.get<float>("liquid.age");
    auto phase=t.get<uint32_t>("liquid.phase");
    auto ids=t.get<uint64_t>("liquid.id");
    if (affine()) for (int a=0;a<3;++a) {
      auto dst=t.get<float>(axes[a],3);
      for (uint32_t i=0;i<t.count();++i) {
        Vec3 value=i<gradients.size() && points[i][7]==0 ? gradients[i][a] : Vec3{};
        for (float x:value) check(std::isfinite(x));
        std::copy_n(value.data(),3,dst+3*i);
      }
    }
    auto old=previous ? previous->get<uint64_t>("liquid.id") : nullptr;
    for(uint32_t i=0;i<t.count();i++) {
      uint32_t row=rows.empty() ? i : rows[i];
      ids[i]=ParticleIds{old,previous ? previous->count() : 0}.at(tick,row);
      std::copy_n(points[i].data(),3,p+3*i);
      std::copy_n(points[i].data()+4,3,v+3*i);
      w[i]=std::max(0.f,points[i][3]);
      area[i]=std::max(0.f,-points[i][3]);
      age[i]=std::abs(points[i][7]);
      phase[i]=area[i]>0 ? (points[i][7]<0 ? 3u : 2u) : (age[i]>0 ? 1u : 0u);
    }
  }
  void init(Context &ctx) override {
    balances[ctx.next.serial&1]={};
    FlowBudget initial;
    for (auto &box:source.liquidBoxes)
      if (box.behavior!="INFLOW" && box.behavior!="OUTFLOW") emit(initial,box,-1,{box.center,0});
    initial.sources=uint32_t(initial.boxes.size());
    add_sinks(initial);
    std::vector<Marker> points;
    if (!initial.seeds.empty()) {
      auto &gpu=*ctx.gpu;
      check(gpu.colliders!=nullptr);
      scratch=std::make_unique<gpu::FrameStorage>(*ctx.info.device);
      scratch->begin_frame();
      std::vector<Load> loads;
      advance(*scratch,points,gpu.step,*gpu.colliders,gpu.flush,h,0,0,{},1,
              source.profile.at("density"),loads,0,{}, {},{},nullptr,nullptr,initial,&balances[ctx.next.serial&1]);
    }
    publish(ctx,points);
  }
  StepResult step(Context &ctx,const Tick &tick) override {
    auto &t=ctx.previous->tables.at(name);
    check(t.count()<=markerLimit);
    std::vector<Marker> points(t.count());
    auto p=t.get<float>("P",3),v=t.get<float>("v",3),w=t.get<float>("liquid.weight");
    auto area=t.get<float>("liquid.area"), age=t.get<float>("liquid.age");
    auto phase=t.get<uint32_t>("liquid.phase");
    for(uint32_t i=0;i<t.count();i++) {
      std::copy_n(p+3*i,3,points[i].data());
      std::copy_n(v+3*i,3,points[i].data()+4);
      points[i][3]=w[i]-area[i];
      points[i][7]=phase[i]==3 ? -age[i] : age[i];
    }
    std::vector<Affine> gradients;
    if (affine()) {
      gradients.resize(t.count());
      for (int a=0;a<3;++a) {
        auto data=t.get<float>(axes[a],3);
        for (uint32_t i=0;i<t.count();++i)
          std::copy_n(data+3*i,3,gradients[i][a].data());
      }
    }
    auto dt=tick.dt.seconds();
    auto &report=reports[ctx.next.serial&1];
    report=reports[ctx.previous->serial&1];
    auto &balance=balances[ctx.next.serial&1];
    balance=balances[ctx.previous->serial&1];
    auto &next=feedback->state[ctx.next.serial & 1];
    if (tick.dt.str()=="0") {
      next.clear();
      publish(ctx,points,tick.k,{},gradients);
      return {};
    }

    auto &gpu=*ctx.gpu;
    check(gpu.colliders != nullptr);
    auto &ids=gpu.colliders->receivers();
    // Rigid sums modules by receiver index. A drained domain still owes
    // a zero impulse for every receiver, including across checkpoints.
    std::vector<Load> loads(ids.size());
    std::vector<uint32_t> rows;
    // The previous advance (including a cancelled submission) has
    // crossed the world fence. Recycle only its private scratch pages.
    if (!scratch) scratch=std::make_unique<gpu::FrameStorage>(*ctx.info.device);
    scratch->begin_frame();
    if (!points.empty() || !flows.seeds.empty()) {
      for(size_t i=0;i<ids.size();++i) loads[i].center=feedback->local_center(ids[i]);
      rows=advance(*scratch,points,gpu.step,*gpu.colliders,gpu.flush,h,
              source.profile.at("viscosity"),dt,ctx.next.gravity,ctx.subdivisions,
              source.profile.at("density"),loads,tick.k,{t.get<uint64_t>("liquid.id"),t.count()},source.whitewater,
              fluid_fields(ctx.inputs,ctx.intent.assets,tick.k),affine() ? &gradients : nullptr,&report,flows,&balance);
    }
    next.clear();
    for(size_t i=0;i<ids.size();++i) {
      auto &load=loads[i];
      balance.work+=load.wallWork*0x1p-32;
      smoke::Receiver body{ids[i]};
      for(int a=0;a<3;++a) {
        body.impulse[a]=float(load.linear[a]*0x1p-32);
        body.moment[a]=float(load.angular[a]*0x1p-32);
      }
      body.closing=load.closing*0x1p-32+load.closingFine*0x1p-64;
      body.magnitude=load.magnitude*0x1p-32+load.magnitudeFine*0x1p-64;
      next.push_back(body);
    }
    publish(ctx,points,tick.k,std::move(rows),std::move(gradients));
    return {};
  }

  void checkpoint_device(Checkpoint &io, DeviceContext &, Generation &g) override {
    io(reports[g.serial&1]);
    io(balances[g.serial&1]);
  }
  // The world serializes all particle columns, including marker order.
  void checkpoint(Checkpoint &,Context *) override {}
};
}
std::unique_ptr<Module> create(Record r,std::string name,std::shared_ptr<smoke::Feedback> feedback) {
  return std::make_unique<Liquid>(std::move(r),std::move(name),std::move(feedback));
}
}
