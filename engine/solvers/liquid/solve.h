// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/grid.h"
#include "inlet.h"
#include "ports.h"
#include "solvers/pressure/solve.h"
#include "solvers/smoke/module.h"
#include "gpu/device.h"
#include "gpu/frame_storage.h"
#include "module.h"
#include "world/module.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>

using namespace physika;
using namespace physika::gpu;
using namespace physika::core;
using physika::liquid::Marker;
namespace physika::liquid {
// The collider service reuses the same queries for cell centres and
// Lagrangian points. Both populations must fit its largest dispatch.
inline constexpr uint32_t tileLimit=4096;
inline constexpr uint32_t markerLimit=tileLimit*512;
// Eight rounded corners lose at most four quanta. Bound the resulting
// absolute momentum error per unit marker mass to 1 mm/s.
inline constexpr float transferMass=4.f*0x1p-44f/.001f;

inline Error stateError(const char *message) {
  return Error("liquid.state",message,
               "Check source dimensions and velocities and reduce the frame interval.");
}

inline Error capacityError(const char *message) {
  return Error("liquid.capacity",message,
               "Increase the liquid voxel size or reduce the inflow or spray rate.");
}

struct FlowBox {
  Vec3 center;
  float weight;
  Vec3 size;
  uint32_t first;
  std::array<uint32_t,3> dimensions;
  uint32_t axis;
};
static_assert(sizeof(FlowBox)==48);
struct Balance {
  double admitted=0, rejected=0, drain=0, escape=0, work=0, error=0;
  void removed(const Marker &p) {
    if(p[0]==1) drain+=p[1];
    if(p[0]==2) escape+=p[1];
  }
};
struct FlowBudget {
  std::vector<FlowBox> boxes;
  std::vector<Marker> seeds;
  std::vector<Section> sections;
  // Explicit quadrature in the study stream already specifies admitted
  // point fluxes in marker weights per second, without a receiving volume.
  std::vector<Marker> prescribed;
  Section plane{};
  void index() {
    std::vector<Region> spans,tree;
    for(uint32_t i=0;i<boxes.size();++i) {
      auto &b=boxes[i];
      auto size=b.size;
      if(b.axis) size[b.axis-1]*=2;
      spans.push_back(region(b.center,size,i));
    }
    index_regions(tree,spans.data(),spans.size());
    auto leaves=std::move(boxes);
    auto origins=std::move(sections);
    boxes.clear();
    sections.clear();
    for(auto &r:tree) {
      if(r.skip) {
        boxes.push_back({r.lo,0,r.hi,r.skip,{},4});
        sections.push_back({});
      } else {
        boxes.push_back(leaves[r.key]);
        sections.push_back(origins[r.key]);
      }
    }
    sources=uint32_t(boxes.size());
  }
  uint32_t sources=0;
  float rate=0;
  template<class Append>
  void inject(float dt,Vec3 gravity,const uint32_t *fill,Balance &balance,Append append) const {
    auto release=[&](Marker seed,Section section) {
      // Two centroids integrate the change in speed over a layer.
      int slices=gravity!=Vec3{} && seed[3]>=2*transferMass ? 2:1;
      Vec3 start{seed[0],seed[1],seed[2]};
      seed[3]/=slices;
      for (int k=0;k<slices;++k) {
        int quarter=slices==1 ? 2 : 2*k+1;
        auto part=seed;
        flight(part,start,section,gravity,dt*(quarter*.25f));
        append(part,start,quarter,Vec3{});
      }
    };
    for(auto seed:prescribed) {
      seed[3]*=dt;
      release(seed,plane);
    }
    for (uint32_t j=0;j<sources;++j) {
      auto &f=boxes[j];
      if(f.axis==4) continue;
      uint32_t stop=f.first+f.dimensions[0]*f.dimensions[1]*f.dimensions[2];
      for (uint32_t i=f.first;i<stop;++i) {
        float water=fill ? float(fill[2*i+1])+float(fill[2*i])*0x1p-32f : 0.f;
        auto seed=seeds[i];
        seed[3]-=water;
        if (f.axis) {
          int a=f.axis-1;
          // A |v| dt bounds each patch. Back pressure can reduce
          // delivery, but an empty cell cannot demand a full layer.
          float pitch=f.size[a], speed=seed[4+a];
          float requested=f.weight*std::abs(speed)*dt/pitch;
          balance.rejected+=requested;
          if (seed[3]<transferMass) continue;
          if (seed[3]<requested) {
            // Back pressure throttles the mean through-flow. The
            // admitted layer has depth Q dt/A, so its centroids stay
            // in the upstream vacancy over the actual sweep interval.
            float fraction=seed[3]/requested;
            for (int axis=0;axis<3;++axis) seed[4+axis]*=fraction;
            speed=seed[4+a];
          } else seed[3]=requested;
          if (seed[3]<transferMass) continue;
          balance.rejected-=seed[3];
          seed[a]-=.5f*std::copysign(pitch,speed);
          release(seed,sections[j]);
          continue;
        }
        if (seed[3]>=transferMass) {
          Vec3 half{};
          for(int a=0;a<3;++a) half[a]=.5f*f.size[a]/f.dimensions[a];
          append(seed,{seed[0],seed[1],seed[2]},0,half);
        }
      }
    }
  }
  int outlet(const Marker &p) const {
    for (size_t j=sources;j<boxes.size();++j) {
      const auto &f=boxes[j];
      bool inside=true;
      for(int a=0;a<3;++a)
        inside &= f.axis ? p[a]>=f.center[a] && p[a]<=f.size[a]
                         : std::abs(p[a]-f.center[a])<=.5f*f.size[a];
      if(inside!=bool(f.axis)) return f.axis ? 2:1;
    }
    return 0;
  }
};

struct Config {
  uint32_t op, count, mask, cells;
  float h, dt, diffusion, density;
  float gx,gy,gz,duration;
  float contactDt;
  uint32_t fieldCount, apic;
  Whitewater water;
  uint32_t sources, boxes;
  float elapsed;
};

using Load=world::PressureLoad;

// New inlet markers have no previous row. Their birth key must agree
// with publication, including the tick on which they first break.
struct ParticleIds {
  const uint64_t *old;
  size_t count;
  uint64_t at(uint64_t tick, uint32_t row) const {
    return row<count ? old[row] : (tick<<23)+row+1;
  }
};

struct Rim {
  uint64_t key;
  float sample() {
    uint64_t x=(key+=0x9e3779b97f4a7c15ull);
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return float((x^(x>>31))>>40)*(1.f/16777216.f);
  }
  float neck() { return .5f+.5f*sample(); }
  int fragments(float breakup) {
    // Advance past the neck sample used by the shader.
    neck();
    return std::min(8,2+int(6*breakup+sample()));
  }
};

// Rows of the velocity Jacobian in grid coordinates, in donor order.
using Affine = std::array<Vec3,3>;

struct Projection {
  float residual, discarded;
};

// Return pre-compaction row numbers so the world can preserve particle IDs.
inline std::vector<uint32_t> advance(gpu::FrameStorage &device, std::vector<Marker> &points, Step &step,
             const world::Colliders &service, const std::function<void()> &flush,
             float h, float viscosity, float duration, Vec3 gravity, uint32_t subdivisions,
             float density, std::vector<Load> &loads, uint64_t tick, ParticleIds ids, Whitewater water={},
             const world::FluidFields &external = {}, std::vector<Affine> *affine=nullptr, Projection *report=nullptr,
             const FlowBudget &flows={},Balance *ledger=nullptr) {
  Balance ignored;
  auto &balance=ledger ? *ledger:ignored;
  float speed=0;
  auto &chunks=step.chunks;
  uint32_t seeds=uint32_t(flows.seeds.size());
  if (affine) affine->resize(points.size());
  for (size_t i=0;i<points.size();++i) {
    const auto &p=points[i];
    if (p[3]==0) throw stateError("Invalid liquid weight");
    if (p[3]>0 && p[3]<transferMass)
      throw Error("liquid.transfer","Liquid marker below momentum resolution",
                  "Increase source volume or reduce the voxel size.");
    for (float x:p)
      if (!std::isfinite(x) || std::abs(x)>100000) throw stateError("Invalid marker");
    Vec3 bound{std::abs(p[4]),std::abs(p[5]),std::abs(p[6])};
    // Each face offset in the APIC stencil is at most one cell per
    // axis. Even stationary donors can impart motion to their peers.
    if (affine && p[3]>0 && p[7]==0)
      for (int a=0;a<3;++a) {
        const auto &row=(*affine)[i][a];
        bound[a]+=std::abs(row[0])+std::abs(row[1])+std::abs(row[2]);
        if (!std::isfinite(bound[a])) throw stateError("Invalid liquid gradient");
      }
    // Detached parcels need contact samples but no pressure solves.
    if (p[3]>0 && p[7]==0) speed=std::max({speed,bound[0],bound[1],bound[2]});
  }
  float acceleration=std::hypot(gravity[0],gravity[1],gravity[2]);
  if (!((duration>0 || (!tick && duration==0 && points.empty())) && duration<=.1f))
    throw Error("liquid.interval","Invalid liquid frame interval",
                "Use a positive frame interval of at most 0.1 seconds.");
  if (subdivisions>128)
    throw Error("liquid.interval","Liquid collider sweep requires too many subdivisions",
                "Reduce collider travel per frame or increase the voxel size.");
  if (acceleration>100000)
    throw Error("liquid.input","Liquid gravity exceeds the acceleration limit",
                "Reduce gravity to at most 100000 m/s^2.");
  // Lagrangian transport can cross cells between pressure solves.
  float kick=external.maxGuideSpeed+external.maxAcceleration*duration;
  float travel=(speed+kick+acceleration*duration)*duration/h;
  // Even a stationary surface supports gravity waves. Resolve the
  // shortest grid wave (k = pi/h, omega^2 <= |g| k) in at least
  // eight samples per period, independently of the transport bound.
  float waves=4*duration*std::sqrt(acceleration/(3.14159265f*h));
  float required=std::max(.5f*travel,waves);
  // A stratum must not empty and refill multiple times between samples.
  required=std::max(required,flows.rate*duration);
  if (!(required<=128)) throw Error("liquid.interval","Liquid motion requires too many subdivisions",
        "Reduce the frame interval or increase the liquid voxel size.");
  int steps=std::max(1,int(std::ceil(required)));
  steps=std::max(steps,int(subdivisions));
  // Keep the original row for checkpoint identity while slots are reused
  // after each contact sweep. Only actual births spend marker capacity.
  std::vector<uint32_t> slots(points.size());
  for (uint32_t i=0;i<slots.size();++i) slots[i]=i;
  uint32_t issued=uint32_t(slots.size());
  float dt=duration/steps;
  std::vector<std::unique_ptr<Buffer>> buffers;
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
  // A packet and the bulk use the same contact integration. A newly
  // delivered centroid only travels for its own fraction of the step.
  auto sweep=[&](int s,float portion,uint32_t n,float maximum,Pages &p) {
    float span=portion*dt;
    float relative=maximum*span/h+2.f*subdivisions*portion/steps;
    if (!(relative<=256)) throw Error("liquid.interval","Projected liquid travel exceeds the contact budget",
        "Reduce the frame interval or increase the voxel size.");
    int samples=std::max(1,int(std::ceil(relative/.22f)));
    p[12]=alloc(44*n).view();
    for (int j=0;j<=samples;++j) {
      float fraction=float(s*samples+j)/(steps*samples);
      if (portion!=1) fraction=(s+1-portion*(1-float(j)/samples))/steps;
      service.project(step,fraction,.22f*h,n,p[3],p[22],p[12],p[13],p[14]);
      Config c{};
      c.op=j==samples ? 9 : 10;
      c.h=h;
      c.fieldCount=portion!=1 && j==0;
      c.count=n;
      c.dt=span;
      c.contactDt=span/samples;
      c.elapsed=span*float(j)/samples;
      c.sources=flows.sources;
      c.boxes=uint32_t(flows.boxes.size());
      p[0]=upload(&c,sizeof(c));
      Dispatch d{"liquid_step",{(n+127)/128,1,1},p};
      chunks.push_back({"liquid.contact",n,{d,Barrier{}}});
    }
  };
  auto bulk=[&](int s,std::vector<uint32_t> &occupancy) {
    buffers.clear();
    if(s) device.begin_frame();
    auto id=[&](uint32_t row) {
      return ids.at(tick,row<slots.size() ? slots[row] : issued+(row-uint32_t(slots.size())));
    };
    auto order=[](Key a,Key b) {
      return std::lexicographical_compare(a.rbegin(),a.rend(),b.rbegin(),b.rend());
    };
    // Only current transfer support is needed. The next substep rebuilds
    // the grid at the actual transported positions, including new children.
    std::set<Key,decltype(order)> support(order);
    struct Bounds { Key lo,hi; };
    std::map<Key,Bounds,decltype(order)> tiles(order);
    for(auto &p:points) {
      Key key{},cell{};
      for(int a=0;a<3;++a) {
        cell[a]=int(std::floor(p[a]/h));
        key[a]=tile_origin(cell[a]);
      }
      auto &box=tiles.try_emplace(key,Bounds{cell,cell}).first->second;
      for(int a=0;a<3;++a) {
        box.lo[a]=std::min(box.lo[a],cell[a]);
        box.hi[a]=std::max(box.hi[a],cell[a]);
      }
      if(tiles.size()>tileLimit) throw capacityError("Liquid tile limit exceeded");
    }
    for (auto &[key,box]:tiles)
      for (int z=tile_origin(box.lo[2]-2);z<=box.hi[2]+2;z+=8)
        for (int y=tile_origin(box.lo[1]-2);y<=box.hi[1]+2;y+=8)
          for (int x=tile_origin(box.lo[0]-2);x<=box.hi[0]+2;x+=8) {
            support.insert({x,y,z});
            if(support.size()>tileLimit) throw capacityError("Liquid tile limit exceeded");
          }
    uint32_t n=uint32_t(support.size()), cells=512*n, count=uint32_t(points.size());
    Grid grid({"liquid",h,{},n});
    grid.resize(n);
    std::copy(support.begin(),support.end(),static_cast<Key*>(grid.keys.data(0)));
    grid.rebuild();
    uint32_t samples=std::max(count,cells);
    auto column=[&](uint32_t stride) {
      return View{{alloc(samples*stride).view()},samples,stride,samples};
    };
    auto positions=column(12);
    world::Contacts contacts{column(4),column(12),column(12),column(8)};
    auto markers=upload(points.data(),count*sizeof(Marker));
    Pages pages{{},upload(grid.keys.data(0),12*n),upload(grid.lookup.data(0),8*grid.lookup.count()),
                positions.pages[0],markers};
    for (int i=0;i<7;i++) pages.push_back(alloc(cells*(i==0?44:i<4?16:4)).view());
    for (auto v:{contacts.distance,contacts.normal,contacts.velocity}) pages.push_back(v.pages[0]);
    uint32_t zero[4]={};
    pages.push_back(upload(zero,sizeof zero));
    DeviceGrid lattice{};
    lattice.h=h;
    lattice.directory.keys={{pages[1]},n,12,n};
    auto entries=grid.lookup.count();
    lattice.directory.lookup={{pages[2]},entries,8,entries};
    uint32_t dims[]={n,entries-1};
    lattice.directory.size=upload(dims,sizeof(dims));
    auto faces=[&](uint32_t components=1) {
      uint32_t stride=face_slots*4*components;
      return View{{alloc(n*stride).view()},n,stride,n};
    };
    world::Walls boundary{faces(),faces(viscosity>0 ? 3:1)};
    pages.push_back(boundary.solid_frac.pages[0]);
    pages.push_back(boundary.solid_vel.pages[0]);
    auto &fields=lattice.fields;
    fields["fraction"]=boundary.solid_frac;
    fields["pressure"]={{pages[10]},n,2048,n};
    fields["incident_source"]={{pages[11]},n,2048,n};
    fields["expansion"]={{pages[9]},n,2048,n};
    for(auto key:{"aperture","mac","wall","volume"}) {
      fields[key]=faces();
      pages.push_back(fields[key].pages.front());
    }
    // No new secondary can survive its first interval in this case.
    if (water.lifeMax<=dt) water.types=0;
    auto rim=[&](uint32_t i) {
      return Rim{id(i) ^ (tick*0xd1342543de82ef95ull) ^ (uint64_t(s)*0x9e3779b97f4a7c15ull)};
    };
    auto drift=alloc((water.types ? 36 : 12)*count).view();
    pages.push_back(drift);
    pages.push_back(external.count ? upload(external.records.data(),external.records.size()) : pages[1]);
    pages.push_back(external.count ? upload(external.payload.data(),external.payload.size()) : pages[1]);
    pages.push_back(affine ? upload(affine->data(),count*sizeof(Affine)) : alloc(4).view());
    pages.push_back(alloc(4*count).view());
    pages.push_back(alloc(44*cells).view());
    pages.push_back(flows.boxes.empty() ? pages[1] : upload(flows.boxes.data(),flows.boxes.size()*sizeof(FlowBox)));
    pages.push_back(alloc(std::max(4u,seeds*8)).view());
    Page area{};
    if (water.types) {
      area=drift;
      area.offset+=12*count;
      area.bytes=20*count;
      // One fixed neck sample per donor in this physical interval.
      auto init=area;
      init.bytes+=4*count;
      auto &clear=alloc(init.bytes,Memory::upload);
      auto *data=static_cast<float*>(clear.mapped());
      std::memset(data,0,area.bytes);
      for (uint32_t i=0;i<count;++i) data[5*count+i]=rim(i).neck();
      chunks.push_back({"liquid.clear",count,{Copy{clear.view(),init},Barrier{}}});
    }
    pressure::Solver solver{device};
    View impulses{};
    if(!loads.empty())
      impulses={{upload(loads.data(),loads.size()*sizeof(Load))},loads.size(),sizeof(Load),uint32_t(loads.size())};
    std::array<Page,21> configs{};
    {
      auto pass=[&](uint32_t op) {
        uint32_t items=op==1 || op==6 ? count:cells;
        if (op==14) items=seeds;
        if (op==15) items=count;
        if (!items) return;
        Config c{op,items,grid.lookup.count()-1,cells,h,dt,
                 viscosity*dt/(h*h),density,gravity[0],gravity[1],gravity[2],duration,dt,external.count,uint32_t(affine!=nullptr),water,
                 flows.sources,uint32_t(flows.boxes.size()),0};
        if (!configs[op].bytes) configs[op]=upload(&c,sizeof(c));
        pages[0]=configs[op];
        Dispatch d{"liquid_step",{(items+127)/128,1,1},pages};
        chunks.push_back({"liquid."+std::to_string(op),items,{d,Barrier{}}});
      };
      pass(0);
      service.stencils(step,float(s)/steps,h,markers,count,pages[26]);
      pass(1);
      service.faces(step,float(s+1)/steps,lattice,boundary);
      pass(8);
      // A linear marker stencil overlaps the exclusion layer out to 1.22 h.
      contacts.reach=1.22f*h;
      service.points(step,float(s+1)/steps,positions,cells,contacts);
      pass(2);
      if (viscosity>0) {
        // Each implicit solve spans the transport step. The six-link
        // Jacobi radius bounds the red-black relaxation factor. Reduce
        // the asymptotic mode to single-precision accuracy.
        double a=6.*viscosity*dt/(h*h);
        double r=a/(1+a);
        double factor=2/(1+std::sqrt(1-r*r))-1;
        int sweeps=std::max(1,int(std::ceil(std::log(1.e-7)/std::log(std::max(factor,1.e-15)))));
        for (int k=0;k<sweeps;++k) { pass(17); pass(18); }
        if (!loads.empty()) {
          fields["shear"]=faces(4);
          pages[3]=fields.at("shear").pages.front();
          pass(20);
          pages[3]=positions.pages.front();
        }
      }
      pass(3); pass(16); pass(4);
      solver.solve(step,lattice,dt,density);
      pages[9]=solver.compatible_rhs();
      pass(19);
      auto &defect=alloc(sizeof(Projection),Memory::readback);
      auto residual=pages[15];
      residual.offset+=4;
      residual.bytes=sizeof(Projection);
      // A complementarity defect in 1/s integrated over dt is the
      // erroneous fraction of one cell volume. Bound it in every cell,
      // even if the caller did not request diagnostic output.
      for (unsigned pairs=8,done=0;;pairs*=2) {
        for (;done<pairs;++done) { pass(11); pass(12); }
        pass(7);
        pass(13);
        chunks.push_back({"liquid.residual",1,{Copy{residual,defect.view()},Barrier{}}});
        flush();
        Projection error;
        std::memcpy(&error,defect.mapped(),sizeof error);
        if (error.residual*dt<=.001f && std::isfinite(error.discarded)) {
          balance.error=std::max(balance.error,double(error.residual*dt));
          break;
        }
        if (pairs>=1024 || !std::isfinite(error.residual+error.discarded))
          throw Error("liquid.projection","Pressure projection failed, cell volume error "+
                      std::to_string(error.residual*dt)+", discarded divergence "+
                      std::to_string(error.discarded)+" /s","Reduce the frame interval.");
        chunks.push_back({"liquid.reset",1,{Copy{upload(zero,sizeof(Projection)),residual},Barrier{}}});
      }
      pages[9]=fields.at("expansion").pages.front();
      if(!loads.empty()) {
        pass(5);
        // Integration uses the physical volume source and incident flux.
        service.integrate(step,float(s+1)/steps,lattice,dt,impulses,nullptr);
      }
      pass(6);
      // A pressure-driven jet can start from rest. Measure actual transport
      // after projection, including the ballistic and buoyant phases.
      auto &maximum=alloc(4,Memory::readback);
      auto speedPage=pages[15];
      speedPage.offset+=12;
      speedPage.bytes=4;
      chunks.push_back({"liquid.travel",1,{Copy{speedPage,maximum.view()},Barrier{}}});
      flush();
      float maximumSpeed;
      std::memcpy(&maximumSpeed,maximum.mapped(),4);
      sweep(s,1,count,maximumSpeed,pages);
      if (seeds) {
        pass(14);
        pass(15);
      }
    }
    Buffer *fill=nullptr;
    if (seeds) {
      fill=&alloc(seeds*8,Memory::readback);
      auto budgetPage=pages[29];
      budgetPage.bytes=seeds*8;
      chunks.push_back({"liquid.fill",seeds,{Copy{budgetPage,fill->view()},Barrier{}}});
    }
    Buffer *feedback=nullptr;
    if(!loads.empty()) {
      feedback=&alloc(loads.size()*sizeof(Load),Memory::readback);
      chunks.push_back({"liquid.loads",1,{Copy{impulses.pages.front(),feedback->view()},Barrier{}}});
    }
    Buffer *derivatives=nullptr;
    if (affine) {
      derivatives=&alloc(pages[25].bytes,Memory::readback);
      chunks.push_back({"liquid.affine",count,{Copy{pages[25],derivatives->view()},Barrier{}}});
    }
    auto &failed=alloc(sizeof zero,Memory::readback);
    chunks.push_back({"liquid.check",1,{Copy{pages[15],failed.view()},Barrier{}}});
    auto &out=alloc(markers.bytes,Memory::readback);
    chunks.push_back({"liquid.output",count,{Copy{markers,out.view()},Barrier{}}});
    Buffer *births=nullptr;
    if (water.types) {
      births=&alloc(area.bytes,Memory::readback);
      chunks.push_back({"liquid.air",count,{Copy{area,births->view()},Barrier{}}});
    }
    flush();
    auto failure=*static_cast<uint32_t*>(failed.mapped());
    if (failure&1)
      throw Error("liquid.transfer","Liquid transfer overflow",
                  "Reduce source speeds and check for overlapping liquid sources.");
    if (failure&2)
      throw Error("liquid.support","Liquid left the active grid during transfer",
                  "Reduce the frame interval and check for sources overlapping solids.");
    if (failure&4)
      throw Error("liquid.transfer","Liquid marker below transfer resolution",
                  "Increase source volume or reduce the voxel size.");
    if (report) {
      auto diagnostics=static_cast<uint32_t*>(failed.mapped());
      Projection current{};
      std::memcpy(&current.residual,diagnostics+1,4);
      std::memcpy(&current.discarded,diagnostics+2,4);
      report->residual=std::max(report->residual,current.residual);
      report->discarded=std::max(report->discarded,current.discarded);
    }
    if(feedback) std::memcpy(loads.data(),feedback->mapped(),loads.size()*sizeof(Load));

    std::memcpy(points.data(),out.mapped(),markers.bytes);
    auto emission=births ? static_cast<const float*>(births->mapped()) : nullptr;
    // Resolve births in donor order after the last contact sweep.
    // Reserve before taking references to donors or debiting water.
    float cutoff=h*h*1.e-4f;
    // Sample projected area at a nominal bubble radius of 0.06 h.
    // Bound the number of fragments per donor on unusually large impacts.
    float parcel=.01131f*h*h;
    auto airCount=[&](float patch,uint32_t row) {
      if (!(water.types&(patch<0 ? 4:2))) return 0;
      float area=std::abs(patch);
      if (area==0) return 0;
      // A sub-parcel patch contributes its expected optical area without
      // requiring a separate tiny particle at every converging marker.
      if (area<parcel) {
        auto rng=rim(row);
        rng.key^=0x243f6a8885a308d3ull;
        return int(rng.sample()*parcel<area);
      }
      return std::clamp(int(std::min(16.f,area/parcel+.5f)),1,16);
    };
    auto survives=[&](Marker &p,uint32_t row) {
      if (p[3]==0) { balance.removed(p); return false; }
      if (p[7]==0) return true;
      // Independent of compaction, time step and checkpoint boundaries.
      float life=water.lifeMin+(water.lifeMax-water.lifeMin)*Rim{id(row)}.sample();
      if (p[3]<0)
        return -p[3]>=cutoff && std::abs(p[7])<life && (water.types&(p[7]<0 ? 4:2));
      if (p[7]>=life) p[7]=0; // return expired spray to FLIP without losing water
      return true;
    };
    size_t birthsCount=0;
    std::vector<uint32_t> rows;
    rows.reserve(count);
    for (uint32_t i=0;i<count;i++) {
      if (!survives(points[i],i)) continue;
      if (emission) {
        auto e=emission+5*i;
        birthsCount+=airCount(e[0],i);
        if (e[4]>0) birthsCount+=rim(i).fragments(std::sqrt(e[4]));
      }
      rows.push_back(i);
    }
    // Reserve for candidates but charge capacity only for survivors.
    // Short-lived air may already have vented at its first publication.
    size_t donors=rows.size(), capacity=std::min<size_t>(markerLimit,donors+birthsCount);
    rows.reserve(capacity);
    points.reserve(capacity);
    for (size_t j=0;j<donors;++j) points[j]=points[rows[j]];
    points.resize(donors);
    uint32_t next=count;
    auto append=[&](Marker &child) {
      // Keep the original birth ordinal even if the previous child expired.
      if (issued+(next-count)>=(1u<<23)-1) throw capacityError("Liquid birth ID range exceeded");
      uint32_t row=next++;
      if (!survives(child,row)) return;
      if (points.size()>=markerLimit) throw capacityError("Liquid particle capacity exceeded");
      rows.push_back(row);
      points.push_back(child);
    };
    for (size_t j=0;birthsCount && j<donors;++j) {
      uint32_t i=rows[j];
      auto &donor=points[j];
      auto e=emission+5*i;
      if (int air=airCount(e[0],i)) {
        // Sample the entrained patch independently of the outgoing rim.
        // Its area is bounded by local inward flux and dissipation.
        auto rng=rim(i);
        rng.key^=0x94d049bb133111ebull;
        float remaining=std::max(parcel,std::abs(e[0]));
        for (int k=air;k>0;--k) {
          auto bubble=donor;
          float share=k==1 ? remaining : remaining/k*(.5f+rng.sample());
          remaining-=share;
          bubble[3]=-share;
          bubble[7]=std::copysign(dt,e[0]);
          // Scatter within the contact skin, independently of patch size.
          for (int a=0;a<3;++a) bubble[a]+=.12f*h*(2*rng.sample()-1);
          append(bubble);
        }
      }
      if (e[4]>0) {
        // Pinch a stretching ligament into unequal lengths. Use the
        // outward normal for the patch so even a short tip clears it.
        auto rng=rim(i);
        float strength=std::sqrt(e[4]);
        float released=strength*rim(i).neck();
        int n=rng.fragments(strength);
        float speed=std::hypot(e[1],e[2],e[3]);
        Vec3 axis{};
        for (int a=0;a<3;++a) axis[a]=e[1+a]/speed;
        float share[8],total=0;
        for (int k=0;k<n;++k) {
          // Multiplicative necking gives a truncated log size distribution.
          share[k]=std::exp(strength*(rng.sample()+rng.sample()-1)*2);
          total+=share[k];
        }
        Marker base=donor;
        // The maximum packet funded by the shader bounds surface work,
        // gravitational work and recoil for every smaller release.
        float packet=(base[3]/64)*released;
        // Unresolvable fragments stay in the parent with their original
        // momentum. Recoil and displacement only apply to actual births.
        float retained=0;
        for (int k=0;k<n;++k) {
          float part=packet*(share[k]/total);
          if (part<transferMass) retained+=part;
        }
        donor[3]-=packet-retained;
        // Resolve only the sub-grid part of the tip travel and stay
        // inside the donor's .22h contact skin. Recoil preserves both
        // first moment and momentum. Each kick stays below its KE cap.
        float length=std::min(.18f*h,speed*dt)*strength;
        // Each ligament starts on a finite patch, not at the marker
        // centre. Sample uniformly in its tangent disk. Leave room for
        // the full tip length within the contact clearance sphere.
        float skin=.22f*h;
        float radius=std::min(.25f*h*std::cbrt(base[3]),std::sqrt(skin*skin-length*length));
        float r=radius*std::sqrt(rng.sample()), angle=6.28318530718f*rng.sample();
        float x=r*std::cos(angle), y=r*std::sin(angle);
        int a0=std::abs(axis[0])<.75f ? 0:1, a1=(a0+1)%3, a2=(a0+2)%3;
        float inv=1/std::hypot(axis[a1],axis[a2]);
        Vec3 tangent{}, root{};
        tangent[a1]=axis[a2]*inv;
        tangent[a2]=-axis[a1]*inv;
        for (int a=0;a<3;++a) {
          int b=(a+1)%3, c=(a+2)%3;
          root[a]=x*tangent[a]+y*(axis[b]*tangent[c]-axis[c]*tangent[b]);
        }
        float start=0;
        for (int k=0;k<n;++k) {
          Marker drop=base;
          float fraction=share[k]/total;
          float along=start+.5f*fraction;
          start+=fraction;
          drop[3]=packet*fraction;
          if (drop[3]<transferMass) { ++next; continue; }
          drop[7]=dt;
          // A radial release has no net torque. Use the same rate
          // for every fragment so recoil also has parallel displacement
          // and impulse. The clearance sphere bounds speed and work.
          for (int a=0;a<3;++a) {
            float dx=root[a]+axis[a]*length*along, dv=dx*(speed/skin);
            drop[a]+=dx;
            donor[a]-=dx*(drop[3]/donor[3]);
            drop[4+a]+=dv;
            donor[4+a]-=dv*(drop[3]/donor[3]);
          }
          append(drop);
        }
      }
    }
    for (auto &p : points) {
      for (float x : p) if (!std::isfinite(x)) throw stateError("Nonfinite marker");
      if (p[3]==0) throw Error("liquid.support","Marker lost grid support",
          "Reduce the frame interval and check for sources overlapping solids.");
    }
    if (seeds) {
      auto data=static_cast<const uint32_t*>(fill->mapped());
      occupancy.assign(data,data+2*seeds);
    }
    if (affine) {
      affine->resize(rows.size());
      auto data=static_cast<const Affine*>(derivatives->mapped());
      for(size_t i=0;i<rows.size();++i)
        (*affine)[i]=rows[i]<count && points[i][7]==0 ? data[rows[i]] : Affine{};
    }
    for(auto &r:rows) r=r<count ? slots[r] : issued+(r-count);
    issued+=next-count;
    slots.swap(rows);
  };
  for(int s=0;s<steps;++s) {
    std::vector<uint32_t> occupancy;
    if (!points.empty()) bulk(s,occupancy);
    if (!seeds && flows.prescribed.empty()) continue;
    // Recycle the solver scratch only after reading back all donor
    // state. Batch equal crossing times to sample moving walls at the
    // correct poses, including initial clearance at the upstream face.
    struct Batch {
      std::vector<Marker> markers;
      std::vector<Vec3> start,velocity,half;
      float maximum=0;
    };
    std::array<Batch,4> incoming;
    auto deliver=[&](Marker marker) {
      if (!marker[3]) return;
      if (points.size()>=markerLimit) throw capacityError("Liquid particle capacity exceeded");
      if (issued>=(1u<<23)-1) throw capacityError("Liquid birth ID range exceeded");
      slots.push_back(issued++);
      points.push_back(marker);
    };
    auto submit=[&](int quarter) {
      auto &batch=incoming[quarter];
      uint32_t n=uint32_t(batch.markers.size());
      if (!n) return;
      buffers.clear();
      device.begin_frame();
      Pages p(30,alloc(16).view());
      p[3]=upload(batch.start.data(),12*n);
      p[4]=upload(batch.markers.data(),32*n);
      p[13]=alloc(12*n).view();
      p[14]=alloc(12*n).view();
      p[22]=upload(batch.velocity.data(),12*n);
      if (!flows.boxes.empty()) p[28]=upload(flows.boxes.data(),flows.boxes.size()*sizeof(FlowBox));
      sweep(s,quarter*.25f,n,batch.maximum,p);
      auto &out=alloc(32*n,Memory::readback);
      chunks.push_back({"liquid.inlet",n,{Copy{p[4],out.view()},Barrier{}}});
      flush();
      auto result=static_cast<const Marker*>(out.mapped());
      for (uint32_t j=0;j<n;++j) {
        bool blocked=!result[j][3] && !result[j][0];
        // A reservoir can only replenish the stratum it measured.
        // A wall clearing the centre beyond that cell would repeatedly
        // empty the same slot even without any discharge.
        if(tick && !quarter && result[j][3]) for(int a=0;a<3;++a) {
          float delta=result[j][a]-batch.start[j][a];
          blocked |= delta < -batch.half[j][a] || delta>=batch.half[j][a];
        }
        if(blocked) {
          balance.rejected+=batch.markers[j][3];
          continue;
        } else {
          balance.admitted+=batch.markers[j][3];
          if(!result[j][3]) balance.removed(result[j]);
        }
        deliver(result[j]);
      }
      batch.markers.clear();
      batch.start.clear();
      batch.velocity.clear();
      batch.half.clear();
      batch.maximum=0;
    };
    flows.inject(dt,gravity,occupancy.empty() ? nullptr:occupancy.data(),balance,
        [&](Marker marker,Vec3 start,int quarter,Vec3 half) {
      auto &batch=incoming[quarter];
      Vec3 velocity{};
      for (int a=0;a<3;++a) {
        if(quarter) velocity[a]=(marker[a]-start[a])/(dt*(quarter*.25f));
        marker[a]=start[a];
      }
      batch.maximum=std::max(batch.maximum,std::hypot(velocity[0],velocity[1],velocity[2]));
      batch.markers.push_back(marker);
      batch.start.push_back(start);
      if (!quarter) batch.half.push_back(half);
      batch.velocity.push_back(velocity);
      if (batch.markers.size()==65536) submit(quarter);
    });
    for(int q=0;q<=3;++q) submit(q);
    if (affine) affine->resize(points.size());

  }
  return slots;
}

}
