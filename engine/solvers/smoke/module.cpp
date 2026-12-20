// SPDX-License-Identifier: MIT OR Apache-2.0
#include "module.h"
#include "layout.h"
#include "seam.h"
#include "core/effects.h"
#include "solvers/dust/event.h"
#include "solvers/dust/powder.h"
#include "world/runtime.h"
#include "solvers/pressure/solve.h"
#include "smoke_boundary.h"
#include "smoke_centres.h"
#include "smoke_voxelize.h"
#include "smoke_samples.h"
#include "emitter.h"
#include "smoke_correct.h"
#include "smoke_color.h"
#include "smoke_curl.h"
#include "smoke_emit.h"
#include "smoke_outlet_weights.h"
#include "smoke_shape.h"
#include "smoke_front.h"
#include "smoke_forces.h"
#include "smoke_predict.h"
#include "smoke_publish.h"
#include "smoke_regrid.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace physika::smoke {
using namespace world;
using namespace gpu;
void warm_kernels(Device& d, bool surfaces) {
  auto kernels = pressure::Solver::kernels();
  kernels.push_back(Colliders::kernel());
  if (surfaces) {
    kernels.push_back({"smoke_centres", embedded::smoke_centres, {64,1,1}, 7});
    kernels.push_back({"smoke_voxelize", embedded::smoke_voxelize, {64,1,1}, 9});
    kernels.push_back({"smoke_samples", embedded::smoke_samples, {64,1,1}, 17});
    kernels.push_back({"smoke_color", embedded::smoke_color, {64,1,1}, 23});
  }
  kernels.push_back({"smoke_boundary", embedded::smoke_boundary, {64, 1, 1}, 25});
  kernels.push_back({"smoke_correct", embedded::smoke_correct, {64, 1, 1}, 31});
  kernels.push_back({"smoke_front", embedded::smoke_front, {64, 1, 1}, 12});
  kernels.push_back({"smoke_shape", embedded::smoke_shape, {64, 1, 1}, 26});
  kernels.push_back({"smoke_curl", embedded::smoke_curl, {64, 1, 1}, 19});
  kernels.push_back({"smoke_outlet_weights", embedded::smoke_outlet_weights, {64,1,1}, 8});
  kernels.push_back({"smoke_emit", embedded::smoke_emit, {64, 1, 1}, 30});
  kernels.push_back({"smoke_forces", embedded::smoke_forces, {64, 1, 1}, 24});
  kernels.push_back({"smoke_predict", embedded::smoke_predict, {64, 1, 1}, 31});
  kernels.push_back({"smoke_publish", embedded::smoke_publish, {64, 1, 1}, 26});
  kernels.push_back({"smoke_regrid", embedded::smoke_regrid, {64, 1, 1}, 24});
  d.warm_group(kernels);
}

// Evaluate the turbulent cascade at the distance heat diffuses during
// one burn time. Match the conductivity and volumetric heat capacity
// in the face heat flux. No eddy is larger than the supplied integral scale.
float mixing_rate(float speed, float length, float burn, float heat) {
  // At high burn rates the volume can underflow in float even when
  // its cube root and the final rate are both representable.
  double temperature = std::max(293.f, heat);
  double conductivity = .02624 * std::pow(temperature / 300., .78);
  double diffusivity = conductivity * temperature / (1200. * 293.);
  double span2 = std::min(double(length) * length, 2 * diffusivity / burn);
  return float(4 * speed / std::cbrt(length * span2));
}

// With a fixed tile margin the pressure boundary approaches the hot gas
// on refinement. Leave a quarter of each occupied span on both ends
// (half the plume radius for a sphere), counting the one transport tile
// added later. Measure only the original tiles, never a previous axis's
// padding. Empty gaps split the span even for collinear inlets.
void extend_plume(std::vector<Key>& seeds, const int32_t low[3], const int32_t high[3]) {
  auto count=seeds.size();
  for (int a=0;a<3;++a) {
    int b=(a+1)%3, c=(a+2)%3;
    std::sort(seeds.begin(),seeds.begin()+count,[&](const Key& i,const Key& j) {
      return std::tie(i[c],i[b],i[a]) < std::tie(j[c],j[b],j[a]);
    });
    // Current source bounds can overlap occupied tiles from the last
    // publication. Count each position once before measuring any axis.
    if (a==0) {
      seeds.erase(std::unique(seeds.begin(),seeds.end()),seeds.end());
      count=seeds.size();
    }
    for (size_t first=0,last;first<count;first=last) {
      Key lo=seeds[first];
      last=first+1;
      while (last<count && seeds[last][b]==lo[b] && seeds[last][c]==lo[c] &&
             int64_t(seeds[last][a])-seeds[last-1][a]==8) ++last;
      Key hi=seeds[last-1];
      int64_t radius=(last-first+2)/4;
      for (int64_t n=1;n<radius;++n) {
        if (int64_t(lo[a])-1>=low[a]) {
          lo[a]-=8;
          seeds.push_back(lo);
        }
        if (int64_t(hi[a])+8<=high[a]) {
          hi[a]+=8;
          seeds.push_back(hi);
        }
      }
    }
  }
}

namespace {
// One logical field expands to consecutive shader slots. Unused slots alias
// page zero, which is never indexed via those slots below the page boundary.
struct Binding {
  Page first;
  const View* column = nullptr;
  Binding(Page p) : first(p) {}
  Binding(const View& v) : first(v.pages.at(0)), column(&v) {}
};
Pages bind_fields(std::initializer_list<Binding> fields) {
  Pages pages;
  for (auto& b : fields) {
    pages.push_back(b.first);
    if (!b.column) continue;
    auto& v = *b.column;
    unsigned count = v.stride == 8192 ? 4 : v.stride == face_slots * 4 || v.stride == 6144 ? 3 : 1;
    for (unsigned i = 1; i < count; ++i)
      pages.push_back(i < v.pages.size() ? v.pages[i] : b.first);
  }
  return pages;
}
// Bind each dispatch directly to an immutable aligned slice. Drain the
// tentative work before reusing a slice on long or retried sweeps.
struct Parameters {
  DeviceContext& device;
  const View& args;
  uint64_t next = 0;

  Page bind(const Params& p) {
    if (next == args.capacity) {
      device.flush();
      next = 0;
    }
    auto page = args.pages.at(0);
    auto offset = next++ * args.stride;
    std::memcpy(static_cast<char*>(args.mapped.at(0)) + offset, &p, sizeof(p));
    page.offset += offset;
    page.bytes = sizeof(p);
    return page;
  }
};
void launch(Step& s, Parameters& args, Params p, const char* pass, uint32_t count, Pages bindings, uint32_t perLane = 1) {
  for (p.base = 0; p.base < count; p.base += p.items) {
    p.items = std::min(count - p.base, 262144u);
    bindings[0] = args.bind(p);
    uint32_t lanes = p.items / perLane;
    s.chunks.push_back({std::string("smoke.") + pass, p.items,
                        {Dispatch{std::string("smoke_") + pass, {(lanes + 63) / 64, 1, 1}, bindings}, Barrier{}}});
  }
}
struct FlowArgs {
  uint32_t lo, hi, cells;
  float h, thickness, volume, inherit, normal;
};
struct Window {
  float h, begin, end;
  uint32_t rows, lattice, absolute, velocity;
  float premixed, heatRate, heatRateKs, jet[3]{};
  uint32_t colored=0;
  float tint[3]{};
  float flameLow{};
};
void check(bool ok, std::string path) {
  if (!ok)
    throw Error("smoke.capacity", "Invalid or insufficient smoke capacity",
                "Increase tile capacity or voxel spacing", path);
}
// Matching rest vertices identify the perimeter shared by two bonded hulls.
// Keep the first hull's local coordinates so the rim follows the moving bond.
Vec3 point(const Table& pieces, uint32_t row, Vec3 local, const Table* pose=nullptr, uint32_t sample=0) {
  if (!pose) { pose=&pieces; sample=row; }
  auto p = pose->get<float>("P", 3) + 3 * sample;
  auto s = pieces.get<float>("scale", 3) + 3 * row;
  auto q = pose->get<float>("orient", 4) + 4 * sample;
  Vec3 t{}, out{};
  for (int i = 0; i < 3; ++i) local[i] *= s[i];
  for (int i = 0; i < 3; ++i) {
    int j = (i + 1) % 3, k = (i + 2) % 3;
    t[i] = 2 * (q[j] * local[k] - q[k] * local[j]);
  }
  for (int i = 0; i < 3; ++i) {
    int j = (i + 1) % 3, k = (i + 2) % 3;
    out[i] = p[i] + local[i] + q[3] * t[i] + q[j] * t[k] - q[k] * t[j];
  }
  return out;
}
struct Deposit { Vec3 local[2]; float weight; };
struct Patch {
  Vec3 local[2];
  uint32_t first,end;
  std::array<float,2> exposed[2]{};
};
struct Edge {
  float area, powder[2]{}, birth=0;
  std::array<Id,2> owners;
  std::vector<std::array<Vec3,3>> caps[2];
  std::vector<Patch> patches;
  std::vector<Deposit> deposits;
};
void section(const Intent& in, Edge& edge, float h, size_t limit) {
  auto [a,b]=edge.owners;
  auto& area=edge.area;
  auto& rest = in.initial.at("pieces");
  auto ids = rest.get<Id>("id");
  auto hull = [&](Id id, uint32_t& row) {
    row = uint32_t(std::find(ids, ids + rest.count(), id) - ids);
    if (row == rest.count()) return Shape{};
    return decode_shape(in.assets.at(in.prototypes.at(rest.get<uint32_t>("proto")[row]).collision));
  };
  uint32_t i, j;
  auto A = hull(a, i), B = hull(b, j);
  std::vector<Vec3> result;
  if (A.kind != "CONVEX_HULL" || B.kind != "CONVEX_HULL") return;
  // Only mutual nearest neighbours define a common section. A thin
  // shard's back corners can be within the contact skin of its partner.
  auto corners=[&](const Shape& shape,uint32_t row) {
    std::map<Vec3,Vec3> points;
    for (size_t k=0;k<shape.data.size();k+=3) {
      Vec3 v{shape.data[k],shape.data[k+1],shape.data[k+2]};
      points.emplace(v,point(rest,row,v));
    }
    return points;
  };
  auto left=corners(A,i),right=corners(B,j);
  std::map<Vec3,Vec3> paired,reverse;
  std::map<Vec3,float> distances;
  for (auto& [v,p]:left) {
    float best=dust::skin;
    for (auto& [w,q]:right) {
      float distance=seam::length(seam::minus(p,q));
      if (!(distance<dust::skin)) continue;
      if (distance<best) {
        paired[v]=w;
        best=distance;
      }
      if (!distances.count(w) || distance<distances.at(w)) {
        distances[w]=distance;
        reverse[w]=v;
      }
    }
  }
  for (auto& [v,w]:paired)
    if (reverse.at(w)==v) result.push_back(v);
  if (result.size()<3) return;
  // Project along the dominant normal. A monotone chain discards duplicate
  // and interior cap vertices before integrating the section.
  auto turn=[](Vec3 a,Vec3 b,Vec3 c,int d) {
    int x=(d+1)%3,y=(d+2)%3;
    return (b[x]-a[x])*(c[y]-a[y])-(b[y]-a[y])*(c[x]-a[x]);
  };
  int d=0;
  float best=0;
  std::sort(result.begin(),result.end());
  for (auto q:result) for (int k=0;k<3;++k) {
    float area=std::abs(turn(result.front(),q,result.back(),k));
    if (area>best) { best=area; d=k; }
  }
  if (!best) return;
  int x=(d+1)%3,y=(d+2)%3;
  std::sort(result.begin(),result.end(),[&](auto a,auto b) {
    return std::tie(a[x],a[y],a[d])<std::tie(b[x],b[y],b[d]);
  });
  std::vector<Vec3> poly;
  for (int pass=0;pass<2;++pass) {
    auto begin=poly.size();
    for (auto v:result) {
      while (poly.size()>=begin+2 && turn(poly[poly.size()-2],poly.back(),v,d)<=0) poly.pop_back();
      poly.push_back(v);
    }
    poly.pop_back();
    std::reverse(result.begin(),result.end());
  }
  if (poly.size()<3) return;
  // Integrate relative to the cut origin. Adding the body's world
  // translation before bisection can round a midpoint back to an endpoint.
  auto scale=rest.get<float>("scale",3)+3*i;
  auto offset=[&](Vec3 v) {
    auto delta=seam::minus(v,poly.front());
    for (int k=0;k<3;++k) delta[k]*=scale[k];
    return delta;
  };
  // Three corresponding non-collinear corners define the affine map
  // between local cap coordinates. Interior vertices need not be shared
  // by the two triangulations. Choose a wide basis for thin sections.
  auto u=poly.front(),v=poly[1],w=poly[2];
  for (auto q:poly)
    if (seam::length(offset(q))>seam::length(offset(v))) v=q;
  for (auto q:poly)
    if (std::abs(turn(u,v,q,d))>std::abs(turn(u,v,w,d))) w=q;
  const float det=turn(u,v,w,d);
  if (!det) return;
  auto normal=seam::cross(offset(v),offset(w));
  auto vertex=[&](Vec3 p) {
    float s=turn(u,p,w,d)/det,t=turn(u,v,p,d)/det;
    auto q=paired.at(u);
    for (int k=0;k<3;++k) q[k]+=s*(paired.at(v)[k]-paired.at(u)[k])+t*(paired.at(w)[k]-paired.at(u)[k]);
    return seam::Vertex{offset(p),p,q};
  };
  // Match the cutter: a cap triangle belongs to the component covering
  // its interior point. Several components can share a plane. Test in
  // local space at FP32 precision, independent of the dust release skin.
  using Triangle=std::array<Vec3,3>;
  auto meshOf=[&](uint32_t row) { return in.prototypes.at(rest.get<uint32_t>("proto")[row]).mesh; };
  auto visit=[&](auto mesh,Vec3 a,Vec3 b,Vec3 c,const auto& emit) {
    auto axis=seam::cross(seam::minus(b,a),seam::minus(c,a));
    float magnitude=seam::length(axis);
    if (!(magnitude>0)) return;
    for (auto& x:axis) x/=magnitude;
    const float tolerance=16*std::numeric_limits<float>::epsilon()*
        std::max({seam::length(a),seam::length(b),seam::length(c)});
    auto bytes=in.assets.at(*mesh);
    auto data=static_cast<const std::byte*>(bytes.data);
    check(bytes.size>=8,"smoke.mesh");
    auto word=[&](size_t index) {
      uint32_t value;
      std::memcpy(&value,data+4*index,4);
      return value;
    };
    uint64_t vertices=word(0), count=word(1);
    check(bytes.size==8+12*vertices+76*count,"smoke.mesh");
    for (size_t f=0;f<count;++f) {
      Triangle tri;
      int k=0;
      for (;k<3;++k) {
        size_t index=word(2+3*vertices+3*f+k);
        check(index<vertices,"smoke.mesh");
        std::memcpy(tri[k].data(),data+8+12*index,12);
        if (std::abs(seam::dot(axis,seam::minus(tri[k],a)))>tolerance) break;
      }
      if (k==3) emit(tri,tolerance);
    }
  };
  std::vector<Triangle> triangles;
  if (auto mesh=meshOf(i)) {
    seam::Face opposite;
    auto otherMesh=meshOf(j);
    float epsilon=0;
    if (otherMesh) visit(otherMesh,paired.at(u),paired.at(v),paired.at(w),[&](auto tri,float tolerance) {
      opposite.add(tri[0],tri[1],tri[2]);
      epsilon=tolerance;
    });
    visit(mesh,u,v,w,[&](auto tri,float) {
      auto center=seam::blend(seam::blend(tri[0],tri[1],.5f),tri[2],1.f/3);
      if (otherMesh) {
        if (opposite.triangles.empty() || opposite.gap(vertex(center).b)>epsilon) return;
      } else {
        auto last=poly.back();
        for (auto next:poly) {
          if (turn(last,next,center,d)<0) return;
          last=next;
        }
      }
      triangles.push_back(tri);
    });
  } else {
    // A collision-only hull describes a convex section.
    for (size_t k=2;k<poly.size();++k) triangles.push_back({poly[0],poly[k-1],poly[k]});
  }
  auto triangle=[](Vec3 a,Vec3 b,Vec3 c) {
    return .5f*seam::length(seam::cross(seam::minus(b,a),seam::minus(c,a)));
  };
  float measured=0,local=0;
  for (auto& tri:triangles) {
    local+=triangle(tri[0],tri[1],tri[2]);
    measured+=triangle(offset(tri[0]),offset(tri[1]),offset(tri[2]));
  }
  if (!(measured>0 && local>0)) return;
  // Keep the cutter's measured area (including holes) under stretch.
  area=area>0 ? area*(measured/local) : measured;
  auto n=normal;
  float farthest=0;
  for (size_t k=0;k<A.data.size();k+=3) {
    auto v=offset({A.data[k],A.data[k+1],A.data[k+2]});
    float d=seam::dot(n,v);
    if (std::abs(d)>std::abs(farthest)) farthest=d;
  }
  // The largest triangle defines the moving plane on each side.
  auto largest=std::max_element(triangles.begin(),triangles.end(),[&](auto& a,auto& b) {
    return triangle(a[0],a[1],a[2])<triangle(b[0],b[1],b[2]);
  });
  std::iter_swap(triangles.begin(),largest);
  for (auto& tri:triangles) {
    auto a=vertex(tri[0]), b=vertex(tri[1]), c=vertex(tri[2]);
    float weight=triangle(a.rest,b.rest,c.rest)/measured;
    if (!(weight>0)) continue;
    auto winding=seam::cross(seam::minus(b.rest,a.rest),seam::minus(c.rest,a.rest));
    if ((seam::dot(winding,n)>0)==(farthest>0)) std::swap(b,c);
    edge.caps[0].push_back({a.a,b.a,c.a});
    edge.caps[1].push_back({a.b,c.b,b.b});
    // Resolve exposure in rest space, with a maximum patch diameter
    // of half the equivalent square side. Only deposition uses the grid.
    check(seam::subdivide(a,b,c,weight,.25f*std::sqrt(measured),[&](auto x,auto y,auto z,float share) {
      auto center=seam::centroid(x,y,z);
      auto first=uint32_t(edge.deposits.size());
      check(seam::sample(x,y,z,share,h,[&](auto site,float fraction) {
        check(edge.deposits.size()<limit,"smoke.face");
        edge.deposits.push_back({{site.a,site.b},fraction});
      }),"smoke.face spacing");
      edge.patches.push_back({{center.a,center.b},first,uint32_t(edge.deposits.size())});
    }),"smoke.face subdivision");
  }
}
using Load=world::PressureLoad;
struct Smoke final : Module {
  std::shared_ptr<Feedback> feedback;
  pressure::Report reports[2]{}; // committed and tentative, like MAC state
  // Command capacity only. Replay and checkpoint restore may start with
  // different capacities, but always execute the same accepted intervals.
  uint64_t trialCapacity = 1;
  std::shared_ptr<pressure::Workspace> hierarchy;
  std::vector<uint32_t> occupied[2];
  std::optional<uint64_t> sampled;
  uint32_t lastIntervals = 1;
  uint32_t predict_subdivisions() const override {
    // Mesh and burning-surface support needs the host sweep bounds.
    if (!wood.empty() || lastIntervals != 1) return 0;
    for (auto& f:record.flows) if (!f.tick) return 0;
    return 1;
  }
  void release_scratch() override { hierarchy.reset(); }
  std::map<std::string,double> metrics(uint64_t serial) const override {
    auto& pressure_report = reports[serial & 1];
    return {{"pressure_relative_l2",pressure_report.relative_l2},
            {"pressure_discarded_divergence",pressure_report.discarded_divergence}};
  }
  Record record;
  std::string name;
  mutable uint32_t tiles;
  mutable std::unique_ptr<Sparse> topology;
  mutable uint64_t bytes_per_tile_estimate = 0;
  void require_tiles(uint32_t n) const {
    if (n <= tiles) return;
    if (!record.flows.empty())
      throw Error("smoke.tiles", "Insufficient active tile capacity", "Increase voxel spacing",
                  name + " needs at least " + std::to_string(n) + " tiles, limit " + std::to_string(tiles),
                  {}, n * bytes_per_tile_estimate);
    throw Error("smoke.capacity", name + " needs at least " + std::to_string(n) +
                " tiles, limit " + std::to_string(tiles) + " (fields and pressure estimate)",
                "Reduce the domain or increase voxel spacing", name, {}, n * bytes_per_tile_estimate);
  }
  mutable uint32_t candidates = 0, events = 0;
  mutable std::set<Id> targets;
  mutable std::set<Id> wood;
  bool sinks() const {
    return std::any_of(record.flows.begin(),record.flows.end(),[](auto& f){return f.sample[14]==2;});
  }
  bool surfaces() const { return !wood.empty() || !record.flows.empty(); }
  mutable std::map<Id, Edge> edges;
  Smoke(Record r, std::string n, uint32_t cap) : record(std::move(r)), name(std::move(n)), tiles(cap) {}
  bool carries_mix() const { return record.parameters.count("premixed") && record.parameters.at("premixed") > 0; }
  bool fire() const { return record.kind == "fire"; }
  Declaration declare(const Intent& in, const WorldInfo& info) const override {
    check(info.limits && info.limits->bindings >= gpu::smoke_bindings && tiles && tiles <= max_tiles, name);
    tiles = std::min(tiles, pressure::Solver::tile_limit(info.limits->binding_bytes));
    // Bound the directory by what could fit even before geometry, upload
    // and allocator overhead. Growth still charges the actual resident slots
    // and pressure workspace against the remaining shared world budget.
    auto budget = info.limits->budget;
    if (info.device_budget) budget = std::min(budget, info.device_budget);
    // Per voxel: 8 MAC arrays (including previous), three float4 packs,
    // pressure and expansion, optional mixed state and published fields.
    uint64_t fields = 8 * face_slots * 4 + 512ull * (56 + 8 * carries_mix() + 4 * sinks() +
                      (record.sootColor ? 12ull*(3+info.held) : 0) +
                      (2ull + info.held) * (fire() ? (record.flows.empty() ? 32 : 28) : 16));
    uint64_t minimum = fields + pressure::Solver::bytes_per_tile;
    tiles = uint32_t(std::min<uint64_t>(tiles, std::max<uint64_t>(1, budget / minimum)));
    wood.clear();
    if (fire() && record.profile.at("burn")>0 && in.initial.count("materials")) {
      const auto& pieces=in.initial.at("pieces");
      const auto& materials=in.initial.at("materials");
      auto chip=materials.get<uint32_t>("chip");
      for (uint32_t i=0;i<pieces.count();++i) {
        auto m=pieces.get<uint32_t>("material")[i];
        if (m<materials.count() && chip[m]==1) wood.insert(pieces.get<Id>("id")[i]);
      }
    }
    // Emitter samples and the corrected fields are bound as single buffers.
    if (surfaces())
      tiles = uint32_t(std::min<uint64_t>({tiles, page_bytes / 8192,
          info.limits->binding_bytes / (512 * sizeof(EmitterSample))}));
    float h = record.parameters.at("voxel");
    auto valid = [](float x) { return std::isfinite(x) && x >= 0; };
    if (!(h > 0 && valid(h) && valid(record.profile.at("life")) && record.profile.at("life") > 0 &&
          valid(record.profile.at("fall")) && valid(record.profile.at("area")) &&
          valid(record.parameters.at("amount")) && valid(record.parameters.at("turbulence"))))
      throw Error("smoke.profile", "Invalid smoke parameters", "Check lifetime, spacing and emission", name);
    if (record.profile.count("drag")) check(valid(record.profile.at("drag")), name);
    GridDecl g{name,
               h,
               {{column("density", BOTH), FieldClass::fog}, {column("vel", BOTH), FieldClass::vector}},
               tiles};
    if (fire()) {
      if (!record.flows.empty())
        for (auto key : {"decay","fade","burn_limit","flame_curl"})
          check(valid(record.profile.at(key)),key);
      for (auto key : {"burn", "heat", "cooling", "soot", "speed"})
        check(valid(record.profile.at(key)), key);
      check(record.profile.at("burn") > 0 && record.profile.at("cooling") > 0 &&
            valid(record.parameters.at("start")) && valid(record.parameters.at("duration")), name);
      for (auto key : {"fuel", "temperature", "flame"})
        g.fields.push_back({column(key, BOTH), FieldClass::fog});
      // The scene describes transport. A resolved take also declares the
      // derived front so paused frames and checkpoint playback can hold it.
      if (record.sootColor) g.fields.push_back({column("color", BOTH), FieldClass::vector});
      if (record.flows.empty()) g.fields.push_back({column("front", BOTH), FieldClass::fog});
      for (auto& authored : in.grids) {
        if (authored.name != name) continue;
        bool derived = record.flows.empty() && authored.fields.size()+1 == g.fields.size();
        check(authored.fields.size()+derived == g.fields.size() && (record.flows.empty() || authored.clip), name);
        g.clip = authored.clip;
        for (auto& f : g.fields) {
          if (derived && f.column.name == "front") continue;
          check(std::any_of(authored.fields.begin(), authored.fields.end(), [&](auto& a) {
            return a.column.name == f.column.name && a.column.roles == f.column.roles &&
                   a.column.type == f.column.type && a.column.lanes == f.column.lanes &&
                   a.column.unit == f.column.unit && a.kind == f.kind && a.background == f.background;
          }), name);
        }
      }
    }
    if (!fire()) {
      for (auto& authored : in.grids)
        if (authored.name == name) g.clip = authored.clip;
    }
    Declaration d;
    d.where = Residency::gpu;
    d.resumable = true;
    g.initial = 1; // Host publication grows independently of device pages.
    d.grids.push_back(g);
    d.reads = {{"events","P"}, {"events","N"}, {"events","v"}, {"events","rigid.yield"},
               {"events","rigid.emit"}, {"events","rigid.source_v"}, {"events","impulse"},
               {"events","material"}, {"events","rigid.closing"}, {"event_sites","area"},
               {"event_sites","P"}, {"pieces","id"}, {"knots","P"}};
    if (Table(in.schemas.at("event_sites")).has("v")) d.reads.push_back({"event_sites","v"});
    if (feedback->trails) d.reads.push_back({"debris","P"});
    auto& request = d.demand;
    auto n = in.initial.at("pieces").count();
    auto links = in.initial.at("links").count();
    auto potential = uint64_t(links) + 64ull * n;
    check(uint64_t(n) * in.substeps <= UINT32_MAX, name);
    // Smoke filters host events into sources before upload. Report-only
    // contacts need no space in the device pose ring.
    auto bytes = std::min<uint64_t>(info.limits->binding_bytes, UINT32_MAX);
    events = uint32_t(std::min<uint64_t>(32 * potential, bytes / sizeof(Source)));
    targets.clear();
    std::map<Id, const Object*> objects;
    for (auto& o : in.objects) objects.emplace(o.id, &o);
    std::set<std::string> keys(record.targets.begin(), record.targets.end());
    for (auto& o : in.objects) {
      size_t depth = 0;
      for (auto id = o.id; id;) {
        check(++depth <= objects.size(), "ancestry");
        auto& parent = *objects.at(id);
        if (keys.count(parent.key)) {
          targets.insert(o.piece);
          break;
        }
        id = parent.parent;
      }
    }
    edges.clear();
    uint64_t patchBytes=0;
    if (!fire() && record.parameters.at("amount")>0 && record.profile.at("area")>0) {
      auto& table=in.initial.at("links");
      uint64_t sites=0;
      for (uint32_t i=0;i<links;++i) {
        auto a=table.get<Id>("a")[i], b=table.get<Id>("b")[i];
        if (!targets.count(a) && !targets.count(b)) continue;
        auto& edge=edges[table.get<Id>("id")[i]];
        edge.owners={a,b};
        edge.area=table.get<float>("area")[i];
        section(in,edge,h,bytes/(2*sizeof(Source))-sites);
        edge.area*=2;
        sites+=edge.deposits.size();
        patchBytes+=edge.deposits.capacity()*sizeof(Deposit);
        patchBytes+=edge.patches.capacity()*sizeof(Patch);
        for (auto& cap:edge.caps) patchBytes+=cap.capacity()*sizeof(cap[0]);
      }
      events=uint32_t(std::min<uint64_t>(events+2*sites*in.substeps,bytes/sizeof(Source)));
    }
    if (fire()) {
      // Bound the segment stream by the same pose and shard budgets as
      // the collider ring. A segment can span many fluid substeps.
      uint64_t segments = uint64_t(n) * in.substeps;
      if (in.initial.count("impact.sources"))
        segments += (uint64_t(n) + 65536u) * (in.substeps + 1ull);
      check(segments <= UINT32_MAX / sizeof(Source), name);
      events = uint32_t(segments);
    }
    check(events <= UINT32_MAX / sizeof(Source), name);
    auto total = 28ull * tiles;
    check(total <= UINT32_MAX, name);
    candidates = uint32_t(total);
    request.poses = {h, n, n * in.substeps};
    request.colliders = {h, uint32_t(std::min<uint64_t>(tiles * 2, bytes / 2048)),
                         0, 0, surfaces() ? 512*tiles : 0u};
    request.colliders.thermal_surfaces=uint32_t(wood.size());
    request.tiles = tiles;
    topology = sparse(g, 0, *info.limits);
    auto& plan = request.arrays;
    plan = topology->plan();
    auto array = [&](std::string key, uint32_t n, uint32_t stride, Memory memory = Memory::device) {
      plan.push_back({name + "/" + key, n, stride, SCRATCH, memory});
    };
    if (surfaces()) {
      // Grow cell scratch with the active grid, in whole tile rows.
      for (auto k : {"centres", "normals", "motion", "ids"}) array(k,tiles,512*12);
      for (auto k : {"masks", "distances"}) array(k,tiles,512*4);
      uint32_t corners=1;
      for (auto &f:record.flows) corners=std::max(corners,uint32_t(f.mask.size()));
      array("weights",corners,4);
      array("high",tiles,4);
      array("offsets",tiles+1,4);
      array("indices",tiles*512,4);
      array("samples",tiles,512*sizeof(EmitterSample));
      array("flow",1,sizeof(FlowArgs));
      array("prototype",1,sizeof(EmitterSample));
      array("window",1,sizeof(Window));
      if (sinks()) array("sink",tiles,2048);
      if (record.sootColor) array("tint",tiles,512*12);
    }
    auto capacity = std::max(1u,n) + (in.initial.count("impact.sources") ? 65536u : 0u);
    array("loads", capacity, sizeof(Load));
    array("feedback", capacity, sizeof(Load), Memory::readback);
    auto fieldCapacity=fluid_field_capacity(in.tracks);
    if (fieldCapacity.rows) {
      array("fields",fieldCapacity.rows,128);
      array("payload",fluidPayloadLimit/4,4);
    }
    auto alignment = info.limits->alignment;
    auto stride = (sizeof(Params) + alignment - 1) / alignment * alignment;
    array("args", 256, uint32_t(stride), Memory::upload);
    array("candidates", candidates, 12);
    array("count", tiles+1, 4);
    array("sweep", 1, 24);
    array("required", 1, 4);
    array("active", 1, 4, Memory::readback);
    array("occupied", tiles, 4, Memory::readback);
    // Chip trajectories persist across frames and need one record per
    // moving substep. Grow independently of the number of gas tiles.
    plan.push_back({name+".emit/sources",bytes/sizeof(Source),sizeof(Source)});
    plan.back().initial=std::max(1u,events);
    plan.push_back({name + "/mac", tiles, face_slots * 4, STATE});
    if (carries_mix()) plan.push_back({name + "/mixed", tiles, 2048, STATE});
    for (auto key : {"pressure", "expansion"}) array(key, tiles, 2048);
    for (auto key : {"wall", "fraction", "volume", "aperture", "uHat", "projected"}) array(key, tiles, face_slots * 4);
    for (auto key : {"scalars", "qHat", "corrected"}) array(key, tiles, 8192);
    array("output", 1, 4u << 20, Memory::readback);
    bytes_per_tile_estimate = pressure::Solver::bytes_per_tile;
    for (auto& a : plan) {
      if (a.capacity == tiles && a.stride >= 2048 && a.memory == Memory::device) {
        a.initial = std::min(512u, tiles);
        if (a.name == name + "/samples")
          for (const auto& f : record.flows) {
            check(f.particles.size() <= uint64_t(tiles)*512, name);
            a.initial = std::max(a.initial, (uint64_t(f.particles.size())+511)/512);
          }
        bytes_per_tile_estimate += a.stride * layout(a, *info.limits, info.held).slots;
      }
      if (a.stride == 8192 || a.stride == face_slots * 4 || a.stride == 6144) {
        a.page_bytes = page_bytes;
        auto l = layout(a, *info.limits, info.held);
        check(l.pages <= 1 || l.per_page == page_bytes / a.stride, a.name);
      } else check(layout(a, *info.limits, info.held).pages <= 1, a.name);
    }
    request.uploads = (4ull << 20) + 12ull * candidates + 68ull * tiles + 8 + sizeof(Source) * uint64_t(events);
    std::map<uint32_t,uint64_t> particleBytes;
    for (auto &f:record.flows) if (f.tick && !f.particles.empty())
      particleBytes[f.tick]+=64ull*f.particles.size()+4ull*(tiles+1);
    uint64_t peak=0;
    for (auto [tick,bytes]:particleBytes) peak=std::max(peak,bytes);
    for (auto &f:record.flows) request.uploads+=4ull*f.mask.size();
    if (peak) request.uploads+=peak+2048ull*tiles;
    request.host = peak + (128ull + 3 * 28 * 12) * tiles + 2ull * events * sizeof(Source) + uint64_t(links) * (sizeof(Edge) + 64) + patchBytes;
    request.host += uint64_t(capacity)*(2*sizeof(Receiver)+sizeof(Load));
    request.uploads += uint64_t(capacity)*sizeof(Load);
    request.uploads+=fieldCapacity.bytes();
    request.host+=fieldCapacity.bytes();
    return d;
  }
  void admit(const Intent& in) override {
    if (record.material=="explosion" && record.parameters.at("amount")>0 &&
        record.parameters.count("blast_strength") && record.parameters.at("blast_strength")>0) {
      feedback->outlets=targets;
      feedback->outlets.erase(0);
      feedback->strength=record.parameters.at("blast_strength");
      feedback->start=record.parameters.at("start");
      feedback->speed=record.parameters.count("blast_speed") ? record.parameters.at("blast_speed") : 24;
      check(effects::fire_blast_speed(feedback->speed) && effects::fire_blast_strength(feedback->strength),name);
    }
  }
  void warm(Device& d) override {
    warm_kernels(d, surfaces());
  }
  void init(Context& ctx) override { step(ctx,ctx.next.tick); }
  StepResult step(Context& ctx, const Tick&) override {
    // Restart only tentative gas work. Each marked tile lacked a neighbour,
    // so its full halo strictly grows the directory or reports capacity.
    std::vector<Key> frontier;
    for (;;) {
      auto count = frontier.size();
      auto result = solve(ctx, frontier);
      if (frontier.size() == count) return result;
    }
  }
  void checkpoint(core::Checkpoint& io, world::Context*) override {
    auto identity=[&](const std::string& key) { io.match(hash({key.data(),key.size()})); };
    identity(name);
    identity(record.name);
    identity(record.material);
    io.match(record.closed); io.match(record.buoyancy); io.match(record.heatLift);
    if (record.sootColor) for (float x:*record.sootColor) io.match(x);
    io.match(record.flows.size());
    for (auto &f : record.flows) {
      io.match(f.piece);
      io.match(f.thickness); io.match(f.volume); io.match(f.inherit); io.match(f.normal);
      for (auto v : f.sample) io.match(v);
      io.match(f.heatRate); io.match(f.heatRateKs);
      if (record.sootColor) for (float x:f.color) io.match(x);
      io.match(f.absolute); io.match(f.velocity);
      io.match(f.mask.size());
      if (!f.mask.empty()) io.match(hash({f.mask.data(),4ull*f.mask.size()}));
      io.match(f.tick);
      io.match(f.particles.size());
      if (!f.particles.empty()) io.match(hash({f.particles.data(),f.particles.size()*sizeof(f.particles[0])}));
    }
    io.match(record.targets.size());
    for (auto& key:record.targets) identity(key);
    for (auto* fields:{&record.parameters,&record.profile}) {
      io.match(fields->size());
      for (auto& [key,value]:*fields) { identity(key); io.match(value); }
    }
  }

  void checkpoint_device(Checkpoint& io, DeviceContext& device, Generation& g) override {
    auto& s = device.step;
    io(reports[g.serial & 1]);
    io(feedback->state[g.serial & 1]);
    for (auto& [id,edge]:edges) {
      io.match(id);
      io.match(edge.patches.size());
      io(edge.powder[g.serial&1]);
      for (auto& patch:edge.patches) io(patch.exposed[g.serial&1]);
    }
    auto save = [&](const View& state) {
      auto& output = s.next.at(name + "/output");
      auto n = g.grids.at(name).keys.count();
      if (!n) return;
      auto bytes = uint64_t(n) * state.stride;
      io.match(bytes);
      for (auto page : state.pages) {
        if (!bytes) break;
        auto left = std::min<uint64_t>(page.bytes, bytes);
        while (left) {
          auto dst = output.pages.front();
          page.bytes = dst.bytes = std::min<uint64_t>(left, dst.bytes);
          if (io.reading()) {
            io.read(output.mapped.front(), page.bytes);
            View part{{page}, page.bytes / 4, 4, uint32_t(page.bytes / 4)};
            s.upload(part, {output.mapped.front(), page.bytes});
          } else {
            s.chunks.push_back({"smoke.checkpoint", n, {Copy{page,dst}, Barrier{}}});
            device.flush();
            io.write(output.mapped.front(), page.bytes);
          }
          device.flush();
          page.offset += page.bytes;
          left -= page.bytes;
          bytes -= page.bytes;
        }
      }
      Checkpoint::require(!bytes);
    };
    save(s.next.at(name + "/mac"));
    if (carries_mix()) save(s.next.at(name + "/mixed"));
  }

  static void directory(Step& s, const Directory& dir, const Grid& grid) {
    uint32_t dims[] = {grid.keys.count(),grid.lookup.count()-1};
    s.upload(View{{dir.size},1,8,1},{dims,8});
    s.upload(dir.lookup,{grid.lookup.data(0),8ull*grid.lookup.count()});
    if (!dims[0]) return;
    s.upload(dir.keys,{grid.keys.data(0),12ull*dims[0]});
    s.upload(dir.nbrs0,{grid.neighbours.data(0),12ull*dims[0]});
    s.upload(dir.nbrs1,{grid.neighbours.data(1),12ull*dims[0]});
  }

  void rehydrate(DeviceContext& device, Generation& generation) override {
    auto& grid = generation.grids.at(name);
    auto& s = device.step;
    auto view = [&](const char* n) -> const View& { return s.next.at(name + "/" + n); };
    auto n = grid.keys.count();
    hierarchy.reset();
    directory(s,topology->bind(s.next).directory,grid);
    auto& live = occupied[generation.serial&1];
    live.assign(n,0);
    auto density = grid.values.get<float>("density");
    auto fuel = fire() ? grid.values.get<float>("fuel") : nullptr;
    auto heat = fire() ? grid.values.get<float>("temperature") : nullptr;
    for (uint32_t i=0;i<n*512;++i)
      if (density[i]>1e-4f || (fuel && (fuel[i]>1e-4f || std::abs(heat[i]-293.f)*.001f>1e-4f)))
        live[i/512]=1;
    device.flush();
    if (!n) return;
    for (auto& field : grid.schema.fields) {
      auto key = field.column.name.c_str();
      auto data = static_cast<const std::byte*>(grid.values.data(grid.values.index(key)));
      uint64_t bytes = uint64_t(n) * view(key).stride;
      for (auto page : view(key).pages) {
        if (!bytes) break;
        auto left = std::min<uint64_t>(bytes, page.bytes);
        while (left) {
          page.bytes = std::min<uint64_t>(left, 4u << 20);
          View part{{page}, page.bytes / 4, 4, uint32_t(page.bytes / 4)};
          s.upload(part, {data, page.bytes});
          device.flush();
          data += page.bytes;
          page.offset += page.bytes;
          bytes -= page.bytes;
          left -= page.bytes;
        }
      }
      Checkpoint::require(!bytes);
    }
  }

  StepResult solve(Context& ctx, std::vector<Key>& frontier) {
    lastIntervals = ctx.subdivisions;
    sampled.reset();
    auto& device = *ctx.gpu;
    auto& s = device.step;
    auto& grid = ctx.next.grids.at(name);
    auto view = [&](const char* n) -> const View& { return s.next.at(name + "/" + n); };
    auto page = [&](const char* n) { return view(n).pages.at(0); };
    auto now = topology->bind(s.next);
    auto old = ctx.previous ? topology->bind(s.previous) : now;
    auto& dir = now.directory;
    auto& prev = old.directory;
    auto first = [](const View& v) { return v.pages.at(0); };

    auto resize = [&](uint32_t n) {
      require_tiles(n);
      if (n) {
        if (n > grid.schema.capacity)
          ctx.grow_grid(grid, std::max(n, std::min(tiles, 2 * grid.schema.capacity)));
        device.reserve_grid(name, n);
        now.fields = topology->bind(s.next).fields;
      }
      grid.resize(n);
    };
    struct Batch {
      std::vector<std::array<float,16>> particles;
      std::map<Key,std::vector<uint32_t>> bins;
      std::vector<uint32_t> offsets, indices;
    };
    std::map<const MeshFlow*,Batch> batches;
    // Consume the previous cache once. A cancelled, empty or rejected
    // attempt must never leave a valid token for overwritten aperture data.
    auto cached = std::move(hierarchy);
    Params p{};
    auto& live = occupied[ctx.next.serial&1];
    live.clear();
    auto empty = [&] {
      resize(0);
      grid.rebuild();
      directory(s,dir,grid);
    };
    auto& next = feedback->state[ctx.next.serial & 1];
    next.clear();
    if (!ctx.previous) {
      empty();
      return {};
    }
    auto& motion = *device.motion;
    auto& previous = feedback->state[ctx.previous->serial & 1];

    auto slot=ctx.next.serial&1, priorSlot=ctx.previous->serial&1;
    for (auto& [id,edge]:edges) {
      edge.birth=0;
      edge.powder[slot]=edge.powder[priorSlot];
      for (auto& patch:edge.patches) patch.exposed[slot]=patch.exposed[priorSlot];
    }
    if (motion.seconds == 0) {
      next = previous;
      reports[ctx.next.serial & 1] = reports[ctx.previous->serial & 1];
      // Paused ticks advance the world clock index without advancing gas.
      auto& prior = ctx.previous->grids.at(name);
      auto n = prior.keys.count();
      // The previous directory is already canonical, including its
      // collision chains and neighbour rows. No candidate sort or count
      // readback is needed, even when the previous tick was checkpointed.
      resize(n);
      live = occupied[ctx.previous->serial&1];
      if (n) std::memcpy(grid.keys.data(0),prior.keys.data(0),12ull*n);
      grid.rebuild();
      s.chunks.push_back({"smoke.hold.size", 1, {Copy{prev.size, dir.size}, Barrier{}}});
      auto hold = [&](const View& from, const View& to, uint32_t rows) {
        uint64_t bytes = uint64_t(rows) * from.stride;
        for (size_t i = 0; bytes; ++i) {
          auto src = from.pages.at(i), dst = to.pages.at(i);
          src.bytes = dst.bytes = std::min<uint64_t>(bytes, src.bytes);
          s.chunks.push_back({"smoke.hold", rows, {Copy{src,dst}, Barrier{}}});
          bytes -= src.bytes;
        }
      };
      hold(prev.lookup, dir.lookup, prior.lookup.count());
      if (n) {
        hold(prev.keys, dir.keys, n);
        hold(prev.nbrs0, dir.nbrs0, n);
        hold(prev.nbrs1, dir.nbrs1, n);
        for (const auto& field : grid.schema.fields) {
          auto& key = field.column.name;
          hold(old.fields.at(key), now.fields.at(key), n);
        }
        if (carries_mix()) hold(s.previous.at(name + "/mixed"), view("mixed"), n);
        hold(s.previous.at(name + "/mac"), view("mac"), n);
      }
      return {};
    }
    auto& receivers = device.colliders->receivers();
    next.reserve(receivers.size());
    std::map<Id,const Receiver*> priorLoad;
    for (auto& body : previous) priorLoad.emplace(body.id,&body);
    for (auto id : receivers) {
      Receiver body{id};
      if (auto it=priorLoad.find(id); it!=priorLoad.end()) {
        body.hot=it->second->hot;
        body.remaining=it->second->remaining;
      }
      next.push_back(body);
    }
    p.capacity = candidates;
    p.h = grid.schema.h;
    for (int a=0;a<3;++a) {
      p.low[a] = grid.schema.clip ? (*grid.schema.clip)[0][a] : INT32_MIN;
      p.high[a] = grid.schema.clip ? (*grid.schema.clip)[1][a] : INT32_MAX;
    }
    p.closed = record.closed;
    p.buoyancy = record.flows.empty() ? 0.f : record.buoyancy;
    p.heatLift = record.heatLift;

    auto setting = [&](const char* key, float initial) {
      auto it = record.parameters.find(key);
      return it == record.parameters.end() ? initial : float(it->second);
    };
    p.heatRate = setting("heat_rate", 0);
    p.heatRateKs = setting("heat_rate_k_s", 0);
    p.colored = record.sootColor.has_value();
    p.sinks = sinks();
    if (p.colored) std::copy_n(record.sootColor->data(),3,p.sootColor);
    p.flameLow = setting("flame_low", 0);
    p.premixed = setting("premixed", 0);
    p.ignition = setting("ignition", 650);
    p.swirlSize = setting("swirl_size", .35f);
    p.disturbance = setting("disturbance", .8f);
    p.shredding = setting("shredding", 2);
    p.sharpening = setting("sharpening", .6f);
    p.vorticity = setting("vorticity", 1);
    p.turbulence = record.parameters.at("turbulence");
    p.up[ctx.intent.up == Up::Z ? 2 : 1] = 1;
    std::copy_n(ctx.gravity.begin(), 3, p.gravity);
    p.settling = record.profile.at("fall");
    p.lifetime = record.profile.at("life");
    p.decay = 1/p.lifetime;
    p.burnLimit = 1e30f;
    if (!record.flows.empty()) {
      p.heatDecay=p.decay=record.profile.at("decay");
      p.fade=record.profile.at("fade");
      p.burnLimit=record.profile.at("burn_limit");
      p.flameCurl=record.profile.at("flame_curl");
    }
    p.drag = record.profile.count("drag") ? record.profile.at("drag") : 0;
    auto oldField = [&](const char* key) { return first(old.fields.at(key)); };
    auto gas = [&](const char* key) { return fire() ? oldField(key) : oldField("density"); };
    if (fire()) {
      p.wind[0] = record.parameters.at("wind_x");
      p.wind[1] = record.parameters.at("wind_y");
      p.wind[2] = record.parameters.at("wind_z");
      p.premix = premix;
      p.burn = record.profile.at("burn");
      p.heat = record.profile.at("heat");
      p.mixingRate = mixing_rate(p.turbulence, p.swirlSize, p.burn, p.heat);
      // A radial outlet carrying Q at speed v has area 4 pi r^2=Q/v.
      // The shell's axial variance r^2/3 adds to the grid splat variance.
      // Premixing changes the air supply, not the fuel outlet area.
      // Collapsing it to one voxel makes injection singular as h decreases.
      float flow = record.profile.at("area") * record.parameters.at("amount");
      float speed = record.profile.at("speed");
      float radius2 = speed>0 ? flow/(12.56637061436f*speed) : 0;
      p.outletSigma = std::sqrt(.65f*.65f + radius2/(3*p.h*p.h));
      p.cooling = record.profile.at("cooling");
      p.soot = record.profile.at("soot");
    }
    // Anchor the procedural lattice to one reference velocity for the take.
    // Animated acceleration affects lift and turnover, never past phase.
    auto& g = ctx.intent.gravity;
    float gravity = std::hypot(g[0], g[1], g[2]);
    float period = gravity > 0 ? std::sqrt(std::max(p.swirlSize, 4 * p.h)) / std::sqrt(gravity) : 0;
    for (int axis = 0; axis < 3; ++axis)
      p.drift[axis] = p.wind[axis] - period * g[axis];
    auto& t = ctx.next.tables.at("events");
    auto a = t.get<Id>("a"), b = t.get<Id>("b");
    auto yield = t.get<float>("rigid.yield"), pos = t.get<float>("P", 3), birth = t.get<float>("frac");
    auto& pieces = ctx.next.tables.at("pieces");
    std::map<Id, uint32_t> rows;
    auto ids = pieces.get<Id>("id");
    auto v = t.get<float>("rigid.source_v",3);
    auto emit = t.get<uint8_t>("rigid.emit");
    auto& knots=ctx.next.tables.at("knots");
    auto kid=knots.get<Id>("id");
    auto frac=knots.get<float>("frac");
    for (uint32_t i = 0; i < pieces.count(); ++i) rows.emplace(ids[i], i);
    auto speed = t.get<float>("rigid.speed");
    auto start = t.get<uint32_t>("site_first"), count = t.get<uint32_t>("site_count");
    auto &patch = ctx.next.tables.at("event_sites");
    auto sites = patch.get<float>("P",3);
    auto velocity = patch.has("v") ? patch.get<float>("v",3) : nullptr;
    std::vector<Source> sources;
    sources.reserve(std::min<uint64_t>(events,32ull*t.count()));
    std::map<Id,Id> parents;
    for (auto& span:ctx.next.births)
      if (span.cause==Cause::fracture) parents.emplace(span.first,span.parent);
    auto targeted=[&](Id id) {
      size_t depth=0;
      while (id) {
        if (++depth>ctx.next.births.size()+65537) throw Error("smoke.lineage","Cyclic shard ancestry","Rebuild take");
        if (targets.count(id)) return true;
        if (rows.count(id)) return false;
        auto parent=parents.find(id);
        if (parent!=parents.end()) id=parent->second;
        else {
          auto& span=ctx.ledger.lookup(id);
          if (span.cause!=Cause::fracture) return false;
          id=span.parent;
        }
      }
      return false;
    };
    float duration = fire() ? record.parameters.at("duration") : 0;
    double elapsed = ctx.next.tick.boundary(ctx.intent.clock.start(), 0, 1);
    // A newly split piece inherits its parent's thermal history. A spent
    // piece retains the ignition latch so it cannot manufacture fresh fuel.
    std::vector<MeshFlow> flames;
    std::set<Id> combustible;
    if (!wood.empty()) for (auto& body:next) {
      Id ancestor=body.id;
      bool inherited=priorLoad.count(body.id);
      std::set<Id> visited;
      while (!rows.count(ancestor)) {
        check(visited.insert(ancestor).second,name+"/ancestry");
        auto it=parents.find(ancestor);
        if (it!=parents.end()) ancestor=it->second;
        else {
          auto& span=ctx.ledger.lookup(ancestor);
          if (span.cause!=Cause::fracture) break;
          ancestor=span.parent;
        }
        if (!inherited && priorLoad.count(ancestor)) {
          inherited=true;
          body.hot=priorLoad.at(ancestor)->hot;
          body.remaining=priorLoad.at(ancestor)->remaining;
        }
      }
      if (!wood.count(ancestor)) continue;
      combustible.insert(body.id);
      if (body.remaining<=0) continue;
      MeshFlow f{};
      f.piece=body.id;
      f.thickness=p.h;
      f.inherit=1;
      f.velocity=1;
      f.sample[7]=float(elapsed);
      f.sample[8]=float(elapsed+body.remaining);
      // Surface mass flux per square metre, spread over a two-cell band.
      f.sample[10]=effects::fire_profiles[0].area/(2*p.h);
      // A latched surface is already burning. Coverage mixes its flame
      // temperature with ambient air in the sampling pass.
      f.sample[11]=p.heat;
      f.sample[13]=1;
      flames.push_back(f);
      body.remaining=std::max(0.f,body.remaining-motion.seconds);
    }
    std::vector<const MeshFlow*> flows;
    for (auto& f:record.flows) flows.push_back(&f);
    for (auto& f:flames) flows.push_back(&f);
    float ignition = fire() ? float(record.parameters.at("start") - elapsed) : 0;
    float remaining = duration > 0 ? ignition + duration : motion.seconds;
    if (fire() && ignition < motion.seconds && remaining > 0 &&
        (record.parameters.at("amount") > 0 || p.heatRate>0 || p.heatRateKs>0)) {
      // Integrate the active interval against the same piecewise linear
      // trajectories the collider sees. GPU substeps share the clipped segments.
      struct Sample { float time; const float* position; };
      std::map<Id, Sample> last;

      auto sample = [&](Id id, float f, const float* pos) {
        if (!targeted(id)) return;
        float end = f * motion.seconds;
        auto [it, first] = last.emplace(id, Sample{end, pos});
        if (first) return;
        auto prev = it->second;
        it->second = {end, pos};
        float lo = std::max(ignition, prev.time), hi = std::min(remaining, end);
        if (hi <= lo) return;
        Source src{};
        for (int a=0; a<3; ++a) {
          float speed = (pos[a]-prev.position[a])/(end-prev.time);
          src.p[a] = prev.position[a] + speed*(lo-prev.time);
          src.v[a] = speed*(hi-lo);
        }
        src.area = record.profile.at("area") * record.parameters.at("amount") * (hi-lo);
        src.kick = record.profile.at("speed");
        src.birth = lo / motion.seconds;
        src.end = hi / motion.seconds;
        check(sources.size() < events, name);
        if (src.end > src.birth) sources.push_back(src);
      };
      if (ctx.next.tables.count("impact.motion")) {
        auto& path = ctx.next.tables.at("impact.motion");
        for (uint32_t i=0; i<path.count(); ++i)
          sample(path.get<Id>("id")[i], path.get<float>("frac")[i], path.get<float>("P",3)+3*i);
      }
      auto& prior = ctx.previous->tables.at("pieces");
      std::set<Id> ordinary;
      for (uint32_t i=0; i<prior.count(); ++i) {
        Id id = prior.get<Id>("id")[i];
        if (!last.count(id) && targets.count(id) && (prior.get<uint32_t>("flags")[i] & 1)) {
          ordinary.insert(id);
          sample(id, 0, prior.get<float>("P",3)+3*i);
        }
      }
      for (uint32_t i=0; i<knots.count(); ++i)
        if (ordinary.count(kid[i])) sample(kid[i], frac[i], knots.get<float>("P",3)+3*i);
      for (auto [id,row] : rows)
        if (ordinary.count(id) && (pieces.get<uint32_t>("flags")[row] & 1))
          sample(id, 1, pieces.get<float>("P",3)+3*row);
    }
    for (uint32_t i = 0; !fire() && i < t.count(); ++i) {
      if (!emit[i] || (!targeted(a[i]) && !targeted(b[i]))) continue;
      Source input{};
      auto link = t.get<Id>("link")[i];
      auto powder = dust::powder(t.get<uint32_t>("material")[i]);
      // Preserve the authored optical multiplier relative to concrete.
      float optical = dust::extinction * record.parameters.at("amount") *
                      record.profile.at("area") / effects::smoke_profiles[0].area;
      if (!optical) continue;
      float closing = t.get<float>("rigid.closing")[i];
      bool cut = !link && closing < 0;
      // Normal impulse is m_eff (1+e) v. A runtime cut already encodes
      // 2 * dissipated work / impulse as the magnitude of negative closing.
      float work = link ? 0 : .5f*t.get<float>("impulse")[i]*std::abs(closing)*yield[i];
      input.area = optical * powder.mass(link ? edges.at(link).area : 0, work);
      input.birth = birth[i];
      std::copy_n(pos + 3 * i, 3, input.p);
      std::copy_n(v+3*i,3,input.v);
      input.kick = std::min(8.f, 3.f + .65f * speed[i]);
      if (cut) {
        auto areas = patch.get<float>("area");
        for (uint32_t j=start[i]; j<start[i]+count[i]; ++j) {
          auto face=input;
          if (velocity) std::copy_n(velocity+3*j,3,face.v);
          face.area=optical*powder.mass(areas[j],0);
          std::copy_n(sites+3*j,3,face.p);
          check(sources.size()<events,name+"/sources");
          sources.push_back(face);
        }
        auto normal=t.get<float>("N",3)+3*i;
        for (int k=0;k<3;++k) input.v[k]-=normal[k]*input.kick;
      }
      if (!(input.area>0)) continue;
      if (link) {
        auto &edge = edges.at(link);
        // A compound split permits motion. The crack itself can still
        // be shut. Retain its powder until the two surfaces separate.
        edge.birth=input.birth;
        if (!edge.patches.empty()) edge.powder[slot]=input.area;
        else {
          // An authored joint without a common cut only has its anchor.
          check(sources.size()<events,name+"/sources");
          sources.push_back(input);
        }
        continue;
      }
      // A mesh contact rim sits on the incident side of the sheet.
      // Keep the finite-width Gaussian on that side too. The contact
      // normal is oriented from a to b, independent of triangle winding.
      auto emission = static_cast<dust::Emission>(emit[i]);
      auto mode = dust::shape(emission);
      if (!cut) {
        auto normal = t.get<float>("N",3)+3*i;
        for (int k=0;k<3;++k)
          input.v[k] += .5f*dust::direction(emission)*closing*normal[k];
      }
      if (mode == dust::Emission::along_normal || mode == dust::Emission::against_normal) {
        auto n = t.get<float>("N", 3) + 3*i;
        for (int k=0; k<3; ++k) input.incident[k] = mode == dust::Emission::along_normal ? n[k] : -n[k];
      }
      uint32_t samples = cut ? 0 : count[i];
      input.area /= std::max(1u, samples);
      for (uint32_t j = 0; j < std::max(1u, samples); ++j) {
        if (samples) {
          std::copy_n(sites + 3 * (start[i] + j), 3, input.p);
        }
        check(sources.size() < events, name + "/sources");
        sources.push_back(input);
      }
    }
    for (auto& entry:edges) {
      auto& edge=entry.second;
      if (!(edge.powder[slot]>0)) continue;
      uint32_t owner[]={rows.at(edge.owners[0]),rows.at(edge.owners[1])};
      auto release=[&](const Table& pose,uint32_t first,uint32_t second,float time) {
        if (!(edge.powder[slot]>0) || time<edge.birth) return;
        uint32_t index[]={first,second};
        seam::Face faces[2];
        for (int side=0;side<2;++side) {
          auto world=[&](Vec3 v) { return point(pieces,owner[side],v,&pose,index[side]); };
          for (auto& tri:edge.caps[side]) faces[side].add(world(tri[0]),world(tri[1]),world(tri[2]));
        }
        if (faces[0].triangles.empty() || faces[1].triangles.empty()) return;
        bool spent=true;
        for (auto& patch:edge.patches) {
          for (int side=0;side<2;++side) {
            auto& exposed=patch.exposed[slot][side];
            if (exposed>=1) continue;
            auto x=point(pieces,owner[side],patch.local[side],&pose,index[side]);
            float gap=faces[1-side].gap(x);
            float fresh=seam::release(gap-dust::skin,exposed);
            spent &= exposed>=1;
            if (!(fresh>0)) continue;
            auto n=faces[side].normal;
            for (auto j=patch.first;j<patch.end;++j) {
              auto& deposit=edge.deposits[j];
              auto site=point(pieces,owner[side],deposit.local[side],&pose,index[side]);
              Source src{};
              src.birth=time;
              src.area=.5f*edge.powder[slot]*deposit.weight*fresh;
              auto row=index[side];
              auto w=pose.get<float>("w",3)+3*row;
              auto center=pose.get<float>("P",3)+3*row;
              auto spin=seam::cross({w[0],w[1],w[2]},seam::minus(site,{center[0],center[1],center[2]}));
              for (int k=0;k<3;++k) {
                src.p[k]=site[k]+.5f*std::min(gap,p.h)*n[k];
                src.v[k]=pose.get<float>("v",3)[3*row+k]+spin[k];
              }
              check(sources.size()<events,name+"/sources");
              sources.push_back(src);
            }
          }
        }
        if (spent) edge.powder[slot]=0;
      };
      // Rigid knots are grouped by ID. Follow paired samples after the
      // break, including cracks that reclose before the published pose.
      if (knots.count()) {
        auto begin=[&](Id id) { return uint32_t(std::lower_bound(kid,kid+knots.count(),id)-kid); };
        auto l=begin(edge.owners[0]), r=begin(edge.owners[1]);
        while (l<knots.count() && r<knots.count() && kid[l]==edge.owners[0] && kid[r]==edge.owners[1]) {
          if (frac[l]==frac[r]) release(knots,l,r,frac[l]);
          if (frac[l]<frac[r]) ++l;
          else if (frac[r]<frac[l]) ++r;
          else { ++l; ++r; }
        }
      }
      release(pieces,owner[0],owner[1],1);
    }
    auto& sourceBuffer=s.next.at(name+".emit/sources");
    if (feedback->trails && !feedback->trails->empty() && record.parameters.at("amount")>0) {
      auto& trails=*feedback->trails;
      auto area=[&](const debris::Trail& trail) {
        return trail.area*record.parameters.at("amount")*motion.seconds*(trail.end-trail.begin)/p.lifetime;
      };
      auto accepts=[&](const debris::Trail& trail) {
        return area(trail)>0 && (targeted(trail.a) || targeted(trail.b));
      };
      // Reserve once. Allow for the previous vector during reallocation
      // and the temporary storage of the stable sort.
      size_t count=sources.size()+std::count_if(trails.begin(),trails.end(),accepts);
      check(count<=sourceBuffer.per_page,name+"/trails");
      uint64_t peak=std::max<uint64_t>(count,sources.capacity())+count;
      if (peak>2ull*events+ctx.remaining/sizeof(Source))
        throw Error("world.memory","Chip trails exceed host budget","Reduce debris or increase host budget",name);
      sources.reserve(count);
      for (auto& trail:trails) {
        if (!accepts(trail)) continue;
        Source src{};
        std::copy_n(trail.start.data(),3,src.p);
        std::copy_n(trail.delta.data(),3,src.v);
        src.birth=trail.begin;
        src.end=trail.end;
        src.area=area(trail);
        sources.push_back(src);
      }
    }
    std::stable_sort(sources.begin(), sources.end(), [](auto& a, auto& b) { return a.birth < b.birth; });
    p.sources = uint32_t(sources.size());
    auto& pressure_report = reports[ctx.next.serial & 1];
    pressure_report = {};
    auto cool = [&] { for (auto& body:next) if (body.hot<.25f) body.hot=0; };
    if (flows.empty() && !p.sources && !ctx.previous->grids.at(name).keys.count()) {
      cool();
      empty();
      return {};
    }
    if (p.sources>sourceBuffer.capacity) {
      cached.reset();
      device.reserve_grid(name+".emit",p.sources);
    }
    for (size_t offset=0;offset<sources.size();) {
      auto n=std::min(sources.size()-offset,(4u<<20)/sizeof(Source));
      auto dst=first(sourceBuffer);
      dst.offset+=offset*sizeof(Source);
      dst.bytes=n*sizeof(Source);
      s.upload(View{{dst},n,sizeof(Source),uint32_t(n)},{sources.data()+offset,dst.bytes});
      offset+=n;
    }
    // The CPU already owns source positions. Deduplicate their small support
    // boxes here so sparse sort capacity depends only on the tile budget.
    // Runs preserve birth order, including noncommuting mixes at equal
    // times. Repeated samples of the same segment contribute only once.
    struct Run { uint32_t begin, end; };
    struct SourceBin {
      std::vector<Run> runs;
      bool emits = false;
    };
    std::map<Key, SourceBin> support;
    uint64_t words = 1;
    // The device converts cell coordinates to float and multiplies
    // by h. At large origins several cells can round to one position.
    constexpr double rounding = 3. * std::numeric_limits<float>::epsilon();
    double footprint = std::max(4.,6.*p.outletSigma);
    for (uint32_t index = 0; index < sources.size(); ++index) {
      const auto& src = sources[index];
      // Sample along the segment to avoid a swept diagonal's bounding box.
      float distance = src.end>0 ? std::hypot(src.v[0], src.v[1], src.v[2]) : 0;
      check(std::isfinite(distance), name);
      // Intersect the swept footprint with the clip before counting or
      // sampling. Keep source times intact for the substep emission kernel.
      double enter=0, leave=1;
      double padding[3]{};
      if (grid.schema.clip && distance>0) {
        for (int a=0;a<3;++a) {
          // Bound the later support test even when the source centre
          // lies outside the clip: pad >= footprint + 1 + rounding * (extent + pad).
          double extent=std::max(std::abs(double(p.low[a])),std::abs(double(p.high[a])));
          padding[a]=(footprint + 1 + rounding*extent)/(1 - rounding);
          double lo=(double(p.low[a])-padding[a])*p.h-src.p[a];
          double hi=(double(p.high[a])+padding[a])*p.h-src.p[a];
          if (!src.v[a]) {
            if (lo>0 || hi<0) leave=-1;
            continue;
          }
          if (src.v[a]<0) std::swap(lo,hi);
          enter=std::max(enter,lo/src.v[a]);
          leave=std::min(leave,hi/src.v[a]);
        }
        if (leave<enter) continue;
      }
      if (src.end>0) {
        // Only the unpadded projection is a lower bound on live tiles.
        double longest=0;
        for (int a=0;a<3;++a) {
          double cells=std::abs(double(src.v[a]))*(leave-enter)/p.h;
          longest=std::max(longest,cells-2*padding[a]);
        }
        double span = std::ceil(longest / 8.0);
        require_tiles(uint32_t(std::min<double>(UINT32_MAX, span)));
      }
      uint32_t samples = uint32_t(std::ceil(distance*(leave-enter)/p.h));
      for (uint32_t j=0; j<=samples; ++j) {
        Key lo{},hi{};
        bool outside = false;
        double t=enter+(samples ? (leave-enter)*j/samples : 0);
        for (int a=0;a<3;++a) {
          auto u=(src.p[a]+src.v[a]*t)/p.h;
          check(std::abs(u)<2147483520.f,name);
          double pad = footprint + (samples ? 1 : 0) + rounding * std::abs(u);
          // Clip to whole tiles before narrowing. The unused part of the
          // FP32 margin may extend beyond the integer coordinate range.
          double low=std::max(u-pad,double(tile_origin(p.low[a])));
          double high=std::min(u+pad,double(tile_origin(p.high[a]))+7);
          if (low>high) {
            outside = true;
            break;
          }
          check(low > -INT32_MAX + 8. && high < INT32_MAX - 8., name);
          lo[a]=tile_origin(int32_t(std::ceil(low)));
          hi[a]=tile_origin(int32_t(std::floor(high)));
        }
        if (outside) continue;
        // Report at least the full first source and its halo on overflow.
        uint32_t box = 1;
        for (int a=0;a<3;++a) box *= 3 + (hi[a]-lo[a])/8;
        if (!grid.schema.clip) require_tiles(box);
        for (int z=lo[2];z<=hi[2];z+=8)
          for (int y=lo[1];y<=hi[1];y+=8)
            for (int x=lo[0];x<=hi[0];x+=8) {
              auto& bin = support[{x,y,z}];
              bin.emits = true;
              auto& runs = bin.runs;
              require_tiles(uint32_t(support.size()));
              if (runs.empty()) words += 5;
              if (runs.empty() || runs.back().end < index) {
                // Each tile has 28 int3 candidate records. Keep the
                // largest gaps when fragmentation fills that share.
                // The exact distance test rejects extra candidates.
                constexpr size_t max_runs = (28 * 3 - 5 - 1) / 2;
                runs.push_back({index, index + 1});
                if (runs.size() > max_runs) {
                  size_t gap = 1;
                  for (size_t i = 2; i < runs.size(); ++i)
                    if (runs[i].begin - runs[i-1].end < runs[gap].begin - runs[gap-1].end) gap = i;
                  runs[gap-1].end = runs[gap].end;
                  runs.erase(runs.begin() + gap);
                } else words += 2;
              } else runs.back().end = index + 1;
            }
      }
    }
    // Inlet temperatures are independent of the reaction ceiling. Include
    // the point pilot (900 K above ambient) and active authored contrasts.
    float contrast = std::max(p.flameLow, p.heat-293.f);
    if (fire() && !sources.empty() && record.parameters.at("amount")>0)
      contrast = std::max(contrast, 900.f);
    auto overlaps = [](const MeshFlow& f, float begin, float end) {
      if (f.sample[14]==1) return begin<=f.sample[7] && f.sample[7]<end;
      return std::max(begin,f.sample[7]) < std::min(end,f.sample[8]);
    };
    float tickStart=float(elapsed);
    double stop=ctx.next.tick.boundary(ctx.intent.clock.start(),1,1);
    float tickEnd=float(stop);
    auto activeDrain=[&](const MeshFlow& f) {
      return std::max(double(f.sample[7]),elapsed)<std::min(double(f.sample[8]),stop);
    };
    // Match smoke_samples at unit shape. Only additive particles use
    // their distribution weight. Cold inlets are clamped at 1 K.
    double inletSteps = 0;
    // A scalar sweep cannot refill a jet. Bound travel across the band
    // using only samples whose swept support intersects the gas grid.
    auto jet = [&](const MeshFlow& f, const auto& sample, float radius, float normal) {
      if (!f.velocity || f.sample[14]!=0 || !(f.sample[13]>0)) return;
      double speed = std::hypot(double(sample[4]),sample[5],sample[6]) + std::abs(normal);
      inletSteps = std::max(inletSteps, speed*motion.seconds/std::max(double(p.h),2.*radius));
    };
    auto inlet = [&](const MeshFlow& f, float weight) {
      float target = (f.sample[11]-293.f) * (f.sample[13]*weight);
      contrast = std::max(contrast, std::abs(std::max(-292.f,target)));
    };
    uint64_t references=0;
    for (auto &f:record.flows) {
      if (!f.tick || f.tick!=ctx.next.tick.k || f.particles.empty()) continue;
      if (f.sample[14]==2 ? !activeDrain(f) : !overlaps(f,tickStart,tickEnd)) continue;
      float weight = 0;
      auto &batch=batches[&f];
      for (auto &a:f.particles) {
        Key lo{},hi{};
        bool outside=false;
        float centre2[3]{}, face2[3]{};
        for (int k=0;k<3;++k) {
          double x=double(a[k])/p.h, r=double(a[3])/p.h+1.;
          check(std::abs(x)+r<2147483520.,name);
          // Include the device position error at both support edges.
          // Clip the padded interval in double before narrowing.
          double pad=r+rounding*(std::abs(x)+r);
          int64_t low=int64_t(std::max(double(p.low[k]),std::ceil(x-pad)));
          int64_t high=int64_t(std::min(double(p.high[k]),std::floor(x+pad)));
          // At large origins the rounding margin alone can span hundreds
          // of cells. Trim it using the same FP32 centres as smoke_samples
          // before charging the Cartesian product to the tile budget.
          // Round the displacement before the face offsets, as on the
          // device. A relative radius margin can cover the entire clip
          // even when the nearest representable face is outside.
          auto displacement = [&](int64_t cell) {
            float centre=float(cell)*p.h;
            return centre-a[k];
          };
          float half=.5f*p.h;
          float smoothing=(f.absolute || f.sample[14]==2) ? half : 0.f;
          bool faces=f.velocity && f.sample[14]!=2;
          while (low<=high) {
            float d=displacement(low);
            if (faces) {
              // At an intra-tile clip edge the next cell owns the high
              // face, even outside the clip. Its FP32 centre can round
              // independently. Only tile ends use the extra face slot.
              float right=(low & 7)==7 ? (d-half)+p.h : displacement(low+1)-half;
              d=std::max(d,right);
            }
            if (-d-a[3]<=smoothing) break;
            ++low;
          }
          while (low<=high) {
            float d=displacement(high);
            if (faces) d-=half;
            if (d-a[3]<=smoothing) break;
            --high;
          }
          if (low>high) {
            outside=true;
            break;
          }
          lo[k]=tile_origin(int32_t(low));
          hi[k]=tile_origin(int32_t(high));
          if (f.velocity && f.sample[14]==0) {
            // Projection includes entire tiles at open edges. Find the
            // nearest actual FP32 centre and face, including at origins
            // where adjacent integer coordinates round to the same float.
            auto closest = [&](float offset) {
              int64_t l=lo[k], u=int64_t(hi[k])+7;
              while (l<u) {
                int64_t m=l+(u-l)/2;
                if (displacement(m)<offset) l=m+1;
                else u=m;
              }
              float gap=std::abs(displacement(l)-offset);
              if (l>lo[k]) gap=std::min(gap,std::abs(displacement(l-1)-offset));
              return gap;
            };
            float centre=closest(0);
            float lastFace=displacement(int64_t(hi[k])+7)-half+p.h;
            float face=std::min(closest(half),std::abs(lastFace));
            centre2[k]=centre*centre;
            face2[k]=face*face;
          }
        }
        if (outside) continue;
        auto sample=f.sample;
        std::copy_n(a.begin(),7,sample.begin());
        sample[15]=a[7];
        if (f.velocity && f.sample[14]==0) {
          // Axis-aligned bins can intersect even if the particle misses
          // every face. Only reachable velocity components drive travel.
          auto nozzle=sample;
          for (int k=0;k<3;++k) {
            float d2=(k==0 ? face2[0] : centre2[0])+(k==1 ? face2[1] : centre2[1])
                    +(k==2 ? face2[2] : centre2[2]);
            // Both source profiles have zero weight at tangency.
            bool reaches=f.absolute ? std::sqrt(d2)-a[3]<.5f*p.h : d2<a[3]*a[3];
            if (!reaches) nozzle[4+k]=0;
          }
          jet(f,nozzle,a[3],0.f);
        }
        weight=std::max(weight,a[7]);
        check(batch.particles.size()<tiles*512,name);
        uint32_t index=uint32_t(batch.particles.size());
        batch.particles.push_back(sample);
        for (int64_t z=lo[2];z<=hi[2];z+=8)
          for (int64_t y=lo[1];y<=hi[1];y+=8)
            for (int64_t x=lo[0];x<=hi[0];x+=8) {
              Key tile{int(x),int(y),int(z)};
              check(++references<=tiles*512,name);
              auto [it,inserted]=support.try_emplace(tile);
              if (inserted) words += 5;
              if (f.sample[14]!=2) it->second.emits=true;
              require_tiles(uint32_t(support.size()));
              batch.bins[tile].push_back(index);
            }
      }
      if (!batch.particles.empty() && f.sample[14]!=2) inlet(f,f.absolute ? 1.f : weight);
    }
    if (!flows.empty()) {
      std::multimap<Id,const MeshFlow*> inlets;
      for (auto flow:flows) {
        if (flow->tick || flow->sample[14]==2) continue; // Particles binned above. Sinks add no gas.
        if (overlaps(*flow,tickStart,tickEnd)) inlets.emplace(flow->piece,flow);
      }
      for (auto [id, bounds] : device.sweep->emitters) {
        auto [first,last]=inlets.equal_range(id);
        std::optional<std::array<Key,2>> range;
        float widest=-1;
        for (auto it=first;it!=last;++it) {
          const auto& f=*it->second;
          auto band=bounds->tiles(ctx.info.collider_h,grid.schema,f.thickness);
          if (!band) continue;
          inlet(f,1.f);
          jet(f,f.sample,f.thickness,f.normal);
          // Through-flow enters across a single upstream cell, even on
          // a thick mesh. Bound its swept fraction on all three axes.
          if (f.absolute && f.velocity && f.sample[14]==0 && f.sample[10]>0 && f.sample[13]>0) {
            double flux=std::abs(double(f.sample[4]))+std::abs(double(f.sample[5]))+std::abs(double(f.sample[6]));
            inletSteps=std::max(inletSteps,flux*motion.seconds/p.h);
          }
          if (f.thickness>widest) {
            range=band;
            widest=f.thickness;
          }
        }
        if (!range) continue;
        auto &[lo,hi]=*range;
        for (int64_t z=lo[2];z<=hi[2];z+=8)
          for (int64_t y=lo[1];y<=hi[1];y+=8)
            for (int64_t x=lo[0];x<=hi[0];x+=8) {
              auto [it,inserted]=support.try_emplace(Key{int(x),int(y),int(z)});
              if (inserted) words+=5;
              it->second.emits=true;
              require_tiles(uint32_t(support.size()));
            }
      }
    }
    // Publication reduced the old support to one word per tile. Merge
    // its halo with the host-owned sources in canonical z,y,x order.
    // Deduplicate after each axis to avoid sorting 27 copies per seed.
    auto& priorGrid = ctx.previous->grids.at(name);
    auto& oldLive = occupied[ctx.previous->serial&1];
    auto prior = priorGrid.keys.count();
    auto previousKeys = priorGrid.keys.get<int32_t>("keys",3);
    auto less = [](Key a, Key b) {
      return std::tie(a[2],a[1],a[0]) < std::tie(b[2],b[1],b[0]);
    };
    std::vector<Key> keys;
    {
      std::vector<Key> seeds;
      seeds.reserve(prior + support.size() + frontier.size());
      seeds.insert(seeds.end(),frontier.begin(),frontier.end());
      for (uint32_t i=0;i<prior;++i)
        if (oldLive[i]) seeds.push_back({previousKeys[3*i], previousKeys[3*i+1],previousKeys[3*i+2]});
      // Newly lit sources need the same pressure margin on their first
      // projection, before any of their own gas has been published.
      for (auto& [key,bin]:support) if (bin.emits) seeds.push_back(key);
      if (p.burn>0) extend_plume(seeds,p.low,p.high);
      // Particle sinks still dispatch over their whole footprint but
      // removing gas in an empty region needs no extra pressure margin.
      for (auto& [key,bin]:support) if (!bin.emits) seeds.push_back(key);
      std::sort(seeds.begin(),seeds.end(),less);
      seeds.erase(std::unique(seeds.begin(),seeds.end()),seeds.end());
      require_tiles(uint32_t(seeds.size()));
      // Separable dilation. Clip on each axis before adding the next
      // halo so out-of-range signed endpoints never wrap around.
      for (int a=0;a<3;++a) {
        keys.clear();
        keys.reserve(3*seeds.size());
        for (auto k:seeds)
          for (int64_t x=int64_t(k[a])-8;x<=int64_t(k[a])+8;x+=8) {
            if (x>p.high[a] || x+7<p.low[a]) continue;
            auto y=k;
            y[a]=int32_t(x);
            keys.push_back(y);
          }
        std::sort(keys.begin(),keys.end(),less);
        keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
        require_tiles(uint32_t(keys.size()));
        if (a!=2) keys.swap(seeds);
      }
    }
    uint32_t active=uint32_t(keys.size());
    if (!active) {
      cool();
      empty();
      return {};
    }
    if (active!=prior || std::memcmp(previousKeys,keys.data(),12ull*active)) cached.reset();
    resize(active);
    std::memcpy(grid.keys.data(0),keys.data(),12ull*active);
    grid.rebuild();
    directory(s,dir,grid);
    p.obstacles = device.sweep->obstacles;
    auto steps = ctx.subdivisions;
    // Resolve the first cell of travel before freezing the carrier for
    // scalar sweeps. A stationary burner can have no wall motion at all.
    // Subdividing transport alone cannot replenish a drained hot inlet.
    double required = 0;
    if (fire()) {
      // Forces kick the carrier before transport. The buoyant contribution
      // to travel from rest is (a dt) dt over this discrete interval.
      double lift = std::hypot(double(p.gravity[0]), p.gravity[1], p.gravity[2]) *
                    std::abs(p.heatLift) * contrast / 293.;
      required = std::max(inletSteps, motion.seconds * std::sqrt(lift / p.h));
    } else {
      // A rupture injects its entire impulse at birth.
      for (const auto& src : sources) {
        if (src.end > 0) continue;  // Trail segments carry displacement, not an impulse velocity.
        double speed = std::hypot(double(src.v[0]), double(src.v[1]), double(src.v[2])) + src.kick;
        double travel = speed * motion.seconds / p.h;
        check(std::isfinite(travel), name);
        required = std::max(required, travel);
      }
    }
    check(std::isfinite(required) && required <= UINT32_MAX, name);
    while (steps < required) {
      check(steps <= UINT32_MAX/2, name);
      steps *= 2;
    }

    // An absorbing boundary cannot straddle an on/off transition. Split
    // at authored instants, retaining the original wall and inlet cuts.
    // Absolute float timestamps may repeat within a long-running tick.
    // Only the input windows use them. Wall and CFL cuts stay relative.
    std::vector<double> cuts;
    for (auto flow:flows) {
      if (flow->sample[14]!=2 || (flow->tick && flow->tick!=ctx.next.tick.k) || !activeDrain(*flow)) continue;
      for (auto t:{flow->sample[7],flow->sample[8]}) {
        if (t<=elapsed || t>=stop) continue;
        double phase=(t-elapsed)/(stop-elapsed);
        // Only an exact clock boundary can replace an authored switch.
        auto nearest=uint32_t(std::round(phase*steps));
        if (t!=ctx.next.tick.boundary(ctx.intent.clock.start(),nearest,steps))
          cuts.push_back(phase);
      }
    }
    if (!cuts.empty()) {
      for (uint32_t i=0;i<steps;++i)
        cuts.push_back(double(i)/steps);
      cuts.push_back(1.);
      std::sort(cuts.begin(),cuts.end());
      cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
      check(cuts.size()-1<=UINT32_MAX,name);
      steps=uint32_t(cuts.size()-1);
    }
    if (steps!=1) cached.reset();
    if (!batches.empty()) {
      for (auto &[flow,batch]:batches) {
        batch.offsets.push_back(0);
        for (uint32_t i=0;i<active;++i) {
          auto bin=batch.bins.find(keys[i]);
          if (bin!=batch.bins.end())
            batch.indices.insert(batch.indices.end(),bin->second.begin(),bin->second.end());
          batch.offsets.push_back(uint32_t(batch.indices.size()));
        }
      }
    }
    // Build the source directory
    // of {tile.xyz, first word, past last word} followed by source runs.
    if (!sources.empty()) {
      std::vector<uint32_t> bins;
      bins.reserve(words);
      bins.push_back(uint32_t(support.size()));
      uint32_t cursor = 1 + 5 * uint32_t(support.size());
      for (const auto& [key, bin] : support) {
        for (auto x : key) bins.push_back(uint32_t(x));
        bins.push_back(cursor);
        cursor += 2 * uint32_t(bin.runs.size());
        bins.push_back(cursor);
      }
      for (const auto& bin : support)
        for (auto run : bin.second.runs) {
          bins.push_back(run.begin);
          bins.push_back(run.end);
        }
      s.upload(view("candidates"), {bins.data(), 4ull * bins.size()});
    }
    auto external=fluid_fields(ctx.inputs,ctx.intent.assets,ctx.next.tick.k);
    p.fieldCount=external.count;
    if (p.fieldCount) {
      s.upload(view("fields"),{external.records.data(),external.records.size()});
      s.upload(view("payload"),{external.payload.data(),external.payload.size()});
    }
    // Mesh flow objects emit but cannot block faces or receive impulses.
    if (!p.obstacles) cool();
    std::vector<Load> loads(p.obstacles ? next.size() : 0);
    for (size_t i=0;i<loads.size();++i) {
      loads[i].exposure=next[i].hot;
      if (feedback->local_center) loads[i].center=feedback->local_center(next[i].id);
    }
    // Retry only the tentative gas tick when the donor needs more slots.
    Parameters parameters{device, view("args")};
    const auto initial=p;
    // Wall speed controls the motion intervals, but donor flux controls
    // scalar splits. Keep the learned command budget when wall speed
    // changes. Excess slots exit on device once the interval is covered.
    // Bound retained capacity to four levels, growing deeper on demand.
    bool changed = false;
    unsigned cycles=pressure::Solver::cycles;
    for (uint64_t trials=trialCapacity;;) {
      p=initial;
      if (!loads.empty()) s.upload(view("loads"),{loads.data(),loads.size()*sizeof(Load)});
      p.dt = motion.seconds / steps;
      auto cells = active * 512;
      // Keep each axis within Vulkan dispatch limits. Transport and emitters
      // flatten rows of 4096 workgroups and reject the padded tail.
      Extent cellGroups{std::min(4096u,cells/64), (cells+262143)/262144, 1};
      auto pointColumn = [&](const char* key) {
        auto v = view(key);
        v.stride /= 512;
        v.capacity *= 512;
        v.per_page *= 512;
        return v;
      };
      now.directory.keys.capacity = active;
      auto dispatch = [&](const char* pass, std::initializer_list<Binding> columns, Page dims = {}, uint32_t perLane = 1) {
        auto fields = bind_fields(columns);
        fields.insert(fields.begin(), {page("args"), first(dir.keys), first(dir.lookup), dims.bytes ? dims : dir.size});
        launch(s, parameters, p, pass, cells, std::move(fields), perLane);
      };
      if (!flows.empty())
        dispatch("centres",{page("centres"),page("masks"),page("high")});
      auto mixed = p.premixed > 0 ? page("mixed") : page("required");
      auto sink = p.sinks ? page("sink") : page("required");
      auto tint = p.colored ? page("tint") : page("required");
      auto color = p.colored ? page("color") : page("required");
      dispatch("regrid", {first(prev.keys), first(prev.lookup), prev.size, oldField("density"),
                          gas("fuel"), gas("temperature"), s.previous.at(name + "/mac"),
                          view("scalars"), view("mac"),
                          p.premixed > 0 ? first(s.previous.at(name + "/mixed")) : prev.size, mixed,
                          p.colored ? oldField("color") : prev.size, color});
      now.fields.emplace("mac",view("projected"));
      now.fields.emplace("carrier",view("volume"));
      for (auto key : {"aperture","wall","pressure","expansion","fraction","volume"}) now.fields.emplace(key,view(key));
      // Tile directories are covered by the admitted host budget. Only the
      // live vector beyond the source storage charged at admission remains.
      uint64_t extraHost=sources.capacity()>2ull*events ?
          (sources.capacity()-2ull*events)*sizeof(Source) : 0;
      check(extraHost<=ctx.remaining,name+"/source memory");
      pressure::Solver solver{*ctx.info.device, {p.wind[0],p.wind[1],p.wind[2]},
                              ctx.remaining-extraHost, ctx.info.device_scratch};
      solver.workspace = std::move(cached);
      solver.budget=cycles;
      // Retain sparse escape marks across every accepted scalar sweep.
      live.assign(active+1,0);
      s.upload(view("count"), {live.data(),4ull*(active+1)});
      const View *current = &view("scalars"), *scratch = &view("corrected");
      for (uint32_t step = 0; step < steps; ++step) {
        double start=cuts.empty() ? double(step)/steps : cuts[step];
        double finish=cuts.empty() ? double(step+1)/steps : cuts[step+1];
        p.begin=float(start);
        p.end=float(finish);
        p.dt=float(motion.seconds*(finish-start));
        p.time=float(elapsed+.5*(start+finish)*motion.seconds);
        float begin=float(elapsed+start*(stop-elapsed));
        float end=float(elapsed+finish*(stop-elapsed));
        // A moving chip can span several CFL subdivisions. Instantaneous
        // events interleaved with it are clipped again inside the kernel.
        while (p.first_source < sources.size()) {
          auto& src=sources[p.first_source];
          if (src.end>0 ? src.end>p.begin : src.birth>=p.begin) break;
          ++p.first_source;
        }
        p.sources = 0;
        while (p.first_source + p.sources < sources.size() &&
               (p.end == 1 || sources[p.first_source + p.sources].birth < p.end))
          ++p.sources;
        if (p.obstacles)
          device.colliders->faces(s, (p.begin + p.end) * .5f, now, {view("fraction"), view("wall"), step});
        p.sweep = solver.workspace ? 1 : 0;
        dispatch("boundary", {view("fraction"), view("aperture"), view("wall"), *current, page("expansion"), page("pressure"), page("count"), view("qHat"), sink});
        for (size_t index=0; index<flows.size(); ++index) {
          auto& f=*flows[index];
          // The appended wood surfaces emit unmixed vapour, even when
          // ignited by a cloud that already contains its own oxidizer.
          float sourceMix=index<record.flows.size() ? p.premixed : 0.f;
          // A drain is either active for this entire interval or absent.
          // Test its midpoint before rounding the window to shader floats.
          bool drain=f.sample[14]==2;
          if (drain) {
            double mid=elapsed+.5*(start+finish)*(stop-elapsed);
            if (mid<f.sample[7] || mid>=f.sample[8]) continue;
          } else if (!overlaps(f,begin,end)) continue;
          Window window{p.h,drain ? f.sample[7] : begin,drain ? f.sample[8] : end,active,uint32_t(!f.tick),f.absolute,f.velocity,sourceMix,f.heatRate,f.heatRateKs};
          window.colored=p.colored;
          window.flameLow=p.flameLow;
          std::copy_n(f.color.data(),3,window.tint);
          if (f.tick) {
            auto it=batches.find(&f);
            if (it==batches.end() || it->second.indices.empty()) continue;
            auto &batch=it->second;
            s.upload(view("window"),{&window,sizeof(window)});
            s.upload(view("samples"),{batch.particles.data(),64ull*batch.particles.size()});
            s.upload(view("indices"),{batch.indices.data(),4ull*batch.indices.size()});
            s.upload(view("offsets"),{batch.offsets.data(),4ull*batch.offsets.size()});
            s.chunks.push_back({"smoke.particles",cells,{
              Dispatch{"smoke_samples",cellGroups,{page("window"),first(dir.keys),page("offsets"),
                page("indices"),page("samples"),first(*current),page("mac"),page("high"),first(dir.lookup),dir.size,mixed,
                page("pressure"),page("expansion"),page("qHat"),color,sink,tint}},
              Barrier{}}});
            continue;
          }
          if (!f.mask.empty()) s.upload(view("weights"),{f.mask.data(),4ull*f.mask.size()});
          // Imported meshes are sampled once per authored frame (subframes
          // are rejected). CFL subdivision must not sweep an absolute source
          // through extra cells. Wood surfaces follow continuous motion.
          float pose=index<record.flows.size() ? 1.f : (p.begin+p.end)*.5f;
          device.colliders->points(s,pose,pointColumn("centres"),cells,
              {pointColumn("distances"),pointColumn("normals"),pointColumn("motion"),pointColumn("ids"),f.piece,
               f.mask.empty() ? nullptr : &view("weights"),uint32_t(f.mask.size()),
               // Voxelization intersects the signed band with a cell of width h.
               f.thickness + .5f*p.h});
          FlowArgs args{uint32_t(f.piece),uint32_t(f.piece>>32),cells,p.h,f.thickness,f.volume,f.inherit,f.normal};
          // Mesh motion advects the nozzle without increasing its flow.
          std::copy_n(f.sample.data()+4,3,window.jet);
          s.upload(view("flow"),{&args,sizeof(args)});
          s.upload(view("prototype"),{f.sample.data(),sizeof(f.sample)});
          s.upload(view("window"),{&window,sizeof(window)});
          s.chunks.push_back({"smoke.mesh",cells,{
            Dispatch{"smoke_voxelize",cellGroups,{page("flow"),page("prototype"),page("centres"),
              page("distances"),page("normals"),page("motion"),page("ids"),page("masks"),page("samples")}},
            Barrier{},
            Dispatch{"smoke_samples",cellGroups,{page("window"),first(dir.keys),page("count"),
              page("count"),page("samples"),first(*current),page("mac"),page("high"),first(dir.lookup),dir.size,mixed,
                page("pressure"),page("expansion"),page("qHat"),color,sink,tint}},
            Barrier{}}});
        }
        // React and project before tracing. The projected flux must act
        // for exactly the dt that generated its gas-law source. Carry the
        // advected momentum into the next force step, including on resume.
        if (p.sources && (!fire() || p.obstacles))
          launch(s, parameters, p, "outlet_weights", p.sources*64,
                 bind_fields({page("args"), first(dir.keys), first(dir.lookup), dir.size,
                              view("aperture"), first(sourceBuffer)}));
        dispatch("emit", {*current, view("mac"), view("aperture"), first(sourceBuffer),
                          *scratch, view("qHat"), page("expansion"), page("candidates"), mixed, page("pressure"), color, tint, sink});
        // Heating is consumed. Reuse pressure for enthalpy until projection.
        dispatch("shape", {*scratch, view("qHat"), *current, view("aperture"), view("mac"),
                           p.fieldCount ? page("fields") : dir.size, p.fieldCount ? page("payload") : dir.size,
                           page("pressure"), page("expansion")});
        dispatch("curl", {view("mac"), *current, view("qHat"), *scratch});
        dispatch("forces", {view("qHat"), *current, view("mac"), view("projected"), *scratch, page("pressure"), sink});
        solver.solve(s, now, p.dt, 1.2f);
        solver.measure(page("count"));
        std::swap(current, scratch);
        // Keep the donor retry schedule and ping-pong selector on device.
        // The first trace predicts velocity once for the full interval.
        auto transport = [&](const char* pass, uint32_t op, uint32_t count, Page dims, Pages fields) {
          p.sweep=op;
          p.items=count;
          fields.insert(fields.begin(),{parameters.bind(p),first(dir.keys),first(dir.lookup),dims});
          // A single control group has a fixed cost. Its per-item timing
          // must not be extrapolated over every cell in a grid sweep.
          auto kind = count == 1 ? "smoke.sweep" : std::string("smoke.") + pass;
          s.chunks.push_back({kind,count,{
            Dispatch{std::string("smoke_")+pass,count==1 ? Extent{1,1,1} : cellGroups,std::move(fields)},Barrier{}}});
        };
        auto predict = [&](uint32_t op, uint32_t count) {
          transport("predict",op,count,dir.size,bind_fields({*current,view("projected"),view("aperture"),view("volume"),
                    view("qHat"),view("uHat"),page("sweep"),*scratch,page("count"),mixed}));
        };
        auto correct = [&](uint32_t op) {
          // Projection has consumed expansion. Reuse its single
          // page for the limiter mask in the scalar phases.
          auto fields=bind_fields({*current,view("projected"),view("aperture"),view("volume"),
                                   view("qHat"),view("uHat"),*scratch});
          if (op) fields.insert(fields.end(),{page("expansion"),sink,page("expansion")});
          else {
            auto faces=bind_fields({view("mac")});
            fields.insert(fields.end(),faces.begin(),faces.end());
          }
          transport("correct",op,cells,page("sweep"),std::move(fields));
        };
        predict(3,1);
        for (uint64_t trial=0; trial<trials; ++trial) {
          predict(trial ? 1 : 0,cells);
          if (!trial) correct(0);
          correct(2);
          if (p.colored) {
            // No color transfer on rejected or exhausted scalar sweeps.
            // Mix the predictor first, then exchange its limited corrections.
            auto advect = [&](uint32_t op, Page from, Page to) {
              transport("color",op,cells,page("sweep"),
                        bind_fields({*current,view("projected"),view("aperture"),view("volume"),
                                     first(*scratch),page("qHat"),page("expansion"),from,to,sink}));
            };
            advect(1,color,tint);
            advect(2,tint,color);
          }
          correct(1);
          predict(trial+1==trials ? 5 : 4,1);
        }
        if (step+1==steps || (fire() && !loads.empty())) {
          auto output = [&](const char* key) { return fire() ? page(key) : first(*scratch); };
          dispatch("publish", {view("volume"), *current, page("density"), view("vel"),
                               output("fuel"), output("temperature"), output("flame"), page("count"),
                               page("occupied"), *scratch, page("sweep"), mixed}, {}, 8);
        } else predict(2,cells);
        if (step+1==steps && fire() && record.flows.empty())
          dispatch("front", {*current, view("aperture"), page("front")});
        if (!loads.empty())
          device.colliders->integrate(s,(p.begin+p.end)*.5f,now,p.dt,view("loads"),
                                      fire() ? &view("temperature") : nullptr);
      }
      if (!loads.empty()) {
        auto src=page("loads"), dst=page("feedback");
        src.bytes=dst.bytes=loads.size()*sizeof(Load);
        s.chunks.push_back({"smoke.loads",1,{Copy{src,dst},Barrier{}}});
      }
      // Check the final projected faces before publication.
      auto status=page("count");
      status.bytes=4;
      s.chunks.push_back({"smoke.cfl", 1, {Copy{status, page("active")}, Barrier{}}});
      // A sampled tick can copy its fields with the acceptance word.
      // A rejected copy belongs only to the tentative generation.
      if (device.sample) download_fields(device,ctx.next);
      else device.flush();
      auto flags=*static_cast<uint32_t*>(view("active").mapped[0]);
      // A shorter command list is speculative. If the target was not
      // met, replay the tentative tick with the full cycle budget.
      if (flags & 8) { changed=true; continue; }
      if (!solver.complete()) {
        if (cycles>=pressure::Solver::maximum)
          throw Error("smoke.projection","Pressure residual did not converge",
                      "Reduce the frame interval or check the domain boundaries.");
        cycles*=2;
        continue;
      }
      if (flags & 4) {
        if (trials>UINT64_MAX/2) return {StepResult::refine};
        trials=2*trials+1;
        continue;
      }
      if (flags & 1) return {StepResult::refine};
      trialCapacity=std::min<uint64_t>(31,trials);
      pressure_report=solver.report();
      // Only a cold-built graph can be reused as a fresh tick's graph.
      // Incremental substep contractions need not match a cold rebuild.
      pressure_report.rebuilt = false; // Cache state is not part of a checkpoint.
      if (steps == 1 && !changed) hierarchy = solver.retain();
      break;
    }
    auto marks = static_cast<const uint32_t*>(view("occupied").mapped[0]);
    auto before = frontier.size();
    for (uint32_t i=0;i<active;++i)
      if (marks[i]&2) frontier.push_back(keys[i]);
    if (frontier.size()!=before) return {};
    if (!loads.empty()) {
      std::memcpy(loads.data(),view("feedback").mapped[0],loads.size()*sizeof(Load));
      for (size_t i=0;i<loads.size();++i) {
        auto& body=next[i];
        for (int a=0;a<3;++a) {
          body.impulse[a]=float(loads[i].linear[a]*0x1p-32);
          body.moment[a]=float(loads[i].angular[a]*0x1p-32);
        }
        body.closing=loads[i].closing*0x1p-32 + loads[i].closingFine*0x1p-64;
        body.magnitude=loads[i].magnitude*0x1p-32 + loads[i].magnitudeFine*0x1p-64;
        if (combustible.count(body.id)) {
          if (body.hot<.25f && loads[i].exposure>=.25f)
            body.remaining=effects::fire_profiles[0].life;
          body.hot=loads[i].exposure;
        }
      }
    }
    if (device.sample) sampled = ctx.next.serial;
    live.resize(active);
    std::memcpy(live.data(),view("occupied").mapped[0],4ull*active);
    return {};
  }
  void readback(DeviceContext& device, Generation& next, Readback mode) override {
    if (mode == Readback::feedback || sampled == next.serial) return;
    download_fields(device,next);
  }
  void download_fields(DeviceContext& device, Generation& next) {
    auto& grid = next.grids.at(name);
    auto active = grid.keys.count();
    if (!active) return;
    auto cells = active * 512;
    auto& s = device.step;
    auto view = [&](const char* n) -> const View& { return s.next.at(name + "/" + n); };
    auto page = [&](const char* n) { return view(n).pages.at(0); };
    // Pack consecutive columns into the staging page. Only wait when
    // reusing its bytes or handing the completed snapshot to the host.
    auto output = page("output");
    auto mapped = static_cast<const std::byte*>(view("output").mapped[0]);
    struct Slice { std::byte* target; size_t offset, bytes; };
    std::vector<Slice> slices;
    size_t used = 0;
    auto drain = [&] {
      if (!used) return;
      device.flush();
      for (auto slice : slices)
        std::memcpy(slice.target, mapped + slice.offset, slice.bytes);
      slices.clear();
      used = 0;
    };
    auto download = [&](const char* key, void* dest, size_t bytes) {
      auto ptr = static_cast<std::byte*>(dest);
      for (auto src : view(key).pages) {
        size_t left = std::min<size_t>(bytes, src.bytes);
        while (left) {
          auto dst = output;
          dst.offset += used;
          size_t n = std::min<size_t>(left, output.bytes - used);
          src.bytes = dst.bytes = n;
          s.chunks.push_back({"smoke.output", uint32_t(n), {Copy{src, dst}, Barrier{}}});
          slices.push_back({ptr, used, n});
          used += n;
          if (used == output.bytes) drain();
          ptr += n;
          src.offset += n;
          bytes -= n;
          left -= n;
        }
        if (!bytes) return;
      }
      check(false, name + "/output");
    };
    if (fire()) download("flame", grid.values.get<float>("flame"), 4ull * cells);
    if (fire() && record.flows.empty()) download("front", grid.values.get<float>("front"), 4ull * cells);
    download("density", grid.values.get<float>("density"), 4ull * cells);
    if (fire())
      for (auto key : {"fuel", "temperature"})
        download(key, grid.values.get<float>(key), 4ull * cells);
    if (record.sootColor) download("color", grid.values.get<float>("color", 3), 12ull * cells);
    download("vel", grid.values.get<float>("vel", 3), 12ull * cells);
    drain();
  }
};
}  // namespace
std::unique_ptr<Module> create(Record r, std::string name, uint32_t tiles,
                                      std::shared_ptr<Feedback> feedback) {
  auto module=std::make_unique<Smoke>(std::move(r), std::move(name), tiles);
  module->feedback=std::move(feedback);
  return module;
}
}  // namespace physika::smoke
