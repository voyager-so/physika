// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solvers/smoke/module.h"
#include "solvers/smoke/seam.h"
#include "solvers/smoke/layout.h"
#include "solvers/dust/powder.h"
#include "solvers/fracture/pressure.h"
#include "gpu/backend.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstring>
using namespace physika;
using namespace world;
// Force a genuine runtime discard after the smoke dispatches have run.
struct RetrySmoke final : Module {
  std::unique_ptr<Module> smoke;
  int64_t attempted = -1;
  explicit RetrySmoke(std::unique_ptr<Module> m) : smoke(std::move(m)) {}
  Declaration declare(const Intent& in, const WorldInfo& info) const override {
    auto d = smoke->declare(in, info);
    d.owns.push_back({"retry", {column("id", STATE)}, 1});
    return d;
  }
  std::map<std::string,double> metrics(uint64_t serial) const override { return smoke->metrics(serial); }
  void warm(gpu::Device& d) override { smoke->warm(d); }
  void admit(const Intent& in) override { smoke->admit(in); }
  void init(Context& ctx) override { smoke->init(ctx); }
  void checkpoint(core::Checkpoint& io, Context* ctx) override { smoke->checkpoint(io, ctx); }
  void checkpoint_device(Checkpoint& io, DeviceContext& d, Generation& g) override {
    smoke->checkpoint_device(io, d, g);
  }
  void rehydrate(DeviceContext& d, Generation& g) override { smoke->rehydrate(d, g); }
  void readback(DeviceContext& d, Generation& g, Readback mode) override { smoke->readback(d, g, mode); }
  StepResult step(Context& ctx, const Tick& tick) override {
    auto result = smoke->step(ctx, tick);
    if (result.kind != StepResult::ok || attempted == tick.k) return result;
    attempted = tick.k;
    Demand demand;
    demand.rows["retry"] = ctx.next.tables.at("retry").capacity() + 1;
    return {StepResult::overflow, demand};
  }
};

// Integrate the actual device deposit before transport, settling or optical
// clipping. The incident plane crosses a lattice slice at phase zero.
static void dust_mass(gpu::Device& device) {
  using namespace gpu;
  smoke::warm_kernels(device,false);
  auto deposit = [&](float h, float phase, float kg) {
    smoke::Params p{};
    p.h=h;
    p.dt=.01f;
    p.end=1;
    p.items=512;
    p.sources=1;
    std::fill_n(p.high,3,7);
    smoke::Source src{};
    std::fill_n(src.p,3,(3+phase)*h);
    src.incident[0]=1;
    src.area=dust::extinction*kg;
    uint32_t keys[3]{},lookup[]={0,0,0,~0u},size[]={1,1},bins[]={1,0,0,0,6,8,0,1};
    float aperture[1728],zero[2048]{};
    std::fill_n(aperture,1728,.4f);
    std::vector<std::unique_ptr<Buffer>> buffers;
    Chunks commands;
    auto buffer=[&](size_t bytes,Memory memory) {
      return buffers.emplace_back(device.allocate({bytes,memory})).get();
    };
    auto upload=[&](const auto& data) {
      auto host=buffer(sizeof(data),Memory::upload);
      std::memcpy(host->mapped(),&data,sizeof(data));
      auto page=buffer(sizeof(data),Memory::device)->view();
      commands.push_back({"upload",1,{Copy{host->view(),page},Barrier{}}});
      return page;
    };
    auto args=upload(p),k=upload(keys),l=upload(lookup),s=upload(size);
    auto a=upload(aperture),supply=upload(src),z=upload(zero),b=upload(bins);
    auto q=upload(zero),v=upload(zero),expansion=upload(zero),mixed=upload(zero);
    commands.push_back({"normalize",1,{Dispatch{"smoke_outlet_weights",{1,1,1},
        {args,k,l,s,a,a,a,supply}},Barrier{}}});
    commands.push_back({"emit",512,{Dispatch{"smoke_emit",{8,1,1},
        {args,k,l,s,z,z,z,z,z,z,z,a,a,a,supply,q,q,q,q,v,v,v,v,expansion,b,mixed,z,z,z,z}},Barrier{}}});
    auto read=buffer(q.bytes,Memory::readback);
    commands.push_back({"read",512,{Copy{q,read->view()},Barrier{}}});
    device.wait(device.executor().run(commands,device.completed(),0,{}).signal);
    device.executor().collect();
    double mass=0;
    for (int i=0;i<512;++i) {
      auto d=static_cast<float*>(read->mapped())[4*i];
      if (d<0 || ((i%8)<3+phase && d!=0)) throw std::runtime_error("Wrong dust hemisphere");
      mass+=d*h*h*h/dust::extinction;
    }
    return mass;
  };
  for (uint32_t material:{0u,1u,2u})
    if (deposit(.025f,.5f,dust::powder(material).mass(0,0))!=0)
      throw std::runtime_error("Dust from zero area and work");
  for (float h:{.01f,.025f,.05f}) for (float phase:{0.f,.5f}) {
    float exposed=0;
    float fresh=smoke::seam::release(.005f,exposed);
    if (smoke::seam::release(0,exposed) || smoke::seam::release(.005f,exposed))
      throw std::runtime_error("Dust released twice");
    double mass=deposit(h,phase,dust::powder(0).mass(.01f*fresh,25));
    std::cout<<"dust_kg "<<h<<" "<<phase<<" "<<std::setprecision(10)<<mass<<std::setprecision(6)<<std::endl;
    if (!(std::abs(mass/.00035-1)<.02)) throw std::runtime_error("Dust mass drift");
  }
}

int main(int argc, char** argv) try {
  // Integrate a long thin seam against the one-voxel emission Gaussian.
  // The interior should be continuous regardless of distance from a corner.
  {
    using namespace smoke::seam;
    float mass=0, profile[129]{};
    Vertex a{{0,0,0}}, b{{136,0,0}}, c{{136,1,0}}, d{{0,1,0}};
    auto add=[&](Vertex v,float weight) {
      mass+=weight;
      for (int i=0;i<=128;++i) {
        float x=i+4-v.rest[0], y=.5f-v.rest[1];
        profile[i]+=weight*std::exp(-.5f*(x*x+y*y));
      }
    };
    sample(a,b,c,68,1,add);
    sample(a,c,d,68,1,add);
    auto bounds=std::minmax_element(profile,profile+129);
    if (mass!=136 || *bounds.first<.9f * *bounds.second)
      throw std::runtime_error("Discrete seam dust");
    Face face;
    face.add(a.rest,b.rest,c.rest);
    face.add(a.rest,c.rest,d.rest);
    Face islands;
    islands.add({0,0,0},{1,0,0},{0,1,0});
    islands.add({2,0,0},{3,0,0},{2,1,0});
    if (islands.gap({1.5f,.25f,0})<=0 || islands.gap({2.25f,.25f,0})!=0)
      throw std::runtime_error("Covered a hole in a sliding seam");
    if (face.gap({10,.5f,0})!=0 || face.gap({10,.5f,1})!=1 ||
        face.gap({10,1.25f,0})!=.25f || face.gap({10,.5f,-1})!=0)
      throw std::runtime_error("Incorrect sliding seam exposure");
    Vertex farA{{16777216,0,0}},farB{{16777218,0,0}},farC{{16777216,1,0}};
    if (sample(farA,farB,farC,1,.2f,add))
      throw std::runtime_error("Unsplittable midpoint");
    float exposed=0;
    if (release(-1*clearance,exposed)!=0 || release(0*clearance,exposed)!=0 ||
        release(.25f*clearance,exposed)!=.25f || release(.1f*clearance,exposed)!=0 ||
        release(2*clearance,exposed)!=.75f || release(2*clearance,exposed)!=0)
      throw std::runtime_error("Closed or repeated face emitted powder");
  }
  // At 300 K a faster burn reduces the diffusion distance. Eight
  // times the rate doubles turnover, until the integral scale binds.
  float rate = smoke::mixing_rate(.15f, .35f, 1, 300);
  if (!(rate > 23 && rate < 25) ||
      std::abs(smoke::mixing_rate(.15f, .35f, 8, 300) - 2*rate) > .001f ||
      std::abs(smoke::mixing_rate(.15f, .001f, 1, 300) - 600) > .001f ||
      !std::isfinite(smoke::mixing_rate(.15f, .001f, 2.5e38f, 600)) ||
      smoke::mixing_rate(0, .001f, 2.5e38f, 600) != 0 ||
      smoke::mixing_rate(0, .35f, 1, 300) != 0)
    throw std::runtime_error("Unexpected flame mixing rate");
  // A 32 cm span leaves 8 cm outside it at either resolution, including
  // the one transport tile. Disconnected inlets do not enlarge one another.
  for (int a=0;a<3;++a) {
    int32_t low[3]={INT32_MIN,INT32_MIN,INT32_MIN}, high[3]={INT32_MAX,INT32_MAX,INT32_MAX};
    for (int n:{4,8,16}) {
      std::vector<Key> seeds;
      for (int x=0;x<n;++x) {
        Key k{};
        k[a]=8*x;
        seeds.push_back(k);
      }
      // A newly active source overlaps half the previous support.
      for (int x=n/2;x<n;++x) seeds.push_back(seeds[x]);
      Key isolated{};
      isolated[a]=800;
      seeds.push_back(isolated);
      smoke::extend_plume(seeds,low,high);
      std::set<Key> got(seeds.begin(),seeds.end());
      got.erase(isolated);
      for (int x=1-n/4;x<n+n/4-1;++x) {
        Key k{};
        k[a]=8*x;
        if (!got.erase(k)) throw std::runtime_error("Missing plume margin");
      }
      if (!got.empty()) throw std::runtime_error("Extraneous plume margin");
    }
    std::vector<Key> edges;
    for (int x=0;x<8;++x)
      for (int start:{INT32_MIN,INT32_MAX-63}) {
        Key k{};
        k[a]=start+8*x;
        edges.push_back(k);
      }
    smoke::extend_plume(edges,low,high);
    if (edges.size()!=18) throw std::runtime_error("Wrapped plume margin");
  }
  // A 2 N s hit at a 0.5 m offset, plus a nearly cancelling pair
  // and a pure couple. Include the displaced gas recoil in the energy
  // ledger. Incident slip is the measured residual plus full recoil.
  for (double mass : {1.e-9, .25, 1., 2., 30., 2000.}) {
    for (double q : {10./mass, 1.e-12/mass, 6./mass}) {
      double fraction = fracture::pressure_fraction(mass,q,3.,2.);
      double recoil = 4./1.2;
      double loss = fraction*(3.+recoil) - .5*fraction*fraction*(q+recoil);
      if (!(fraction>0 && fraction<=1 && loss>=0 && fraction*std::sqrt(q/mass)<=1.50000001 &&
            fraction*q<=3.00000001 && (mass<30 || fraction==1)))
        throw std::runtime_error("Pressure exchange energy");
    }
  }
  auto read = [](const char* file) {
    std::ifstream stream(file);
    return std::string(std::istreambuf_iterator<char>(stream), {});
  };
  vsim::Directory dir{"."};
  Callbacks cb;
  cb.read = [&](auto& b, void* p) { dir.read(b, p); };
  std::shared_ptr<gpu::Device> device = gpu::open();
  auto &limits = device->limits();
  if (limits.software || !gpu::supports_smoke(limits.bindings, limits.binding_bytes)) return 77;
  if (argc==1) dust_mass(*device);
  std::vector<std::string> baseline;
  vsim::Catalog catalog;
  std::map<std::pair<std::string,uint64_t>,std::string> packs;
  std::vector<std::string> ticks;
  std::string straight;
  decltype(packs) straight_pack;
  std::vector<float> rebound_density;
  std::string index;
  std::map<std::string,double> saved_metrics;
  std::map<uint64_t, std::string> blocks;
  std::map<std::pair<int64_t, Key>, double> twin;
  enum class Motion { reference, wall, chip };
  auto run = [&](uint32_t threads, Motion motion = Motion::reference, bool control = false, uint32_t capacity = 128) {
    cb.read = [&](auto& b, void* p) { dir.read(b, p); };
    auto in = vsim::load(read("manifest.json"), read("scene.json"), cb.read);
    if (in.records.empty()) {
      in.records.push_back({"smoke",
                            "cloud",
                            "concrete_dust",
                            {"A"},
                            {{"amount", 1}, {"voxel", .25f}, {"turbulence", .68f}},
                            {{"area", .18f}, {"life", 2.6f}, {"fall", .16f}}});
    }
    const bool rotated = argc == 1 && threads == 6;
    const bool twins = argc == 1 && (threads == 5 || rotated);
    if (twins) {
      // As in world.cpp, move the coincident cubes apart and break in the gap.
      auto& pieces = in.initial.at("pieces");
      auto& links = in.initial.at("links");
      pieces.get<float>("P", 3)[5] += 2;
      links.get<float>("frame_b_P", 3)[2] -= 1;
      links.get<float>("frame_a_P", 3)[2] += 1;
      links.get<float>("rigid.anchor_P", 3)[2] += 1;
      if (rotated) {
        Frame frame{Up::Z, Up::Y};
        in.up = Up::Y;
        in.gravity = frame.vector(in.gravity);
        auto rotate = [&](Table& t, const char* name) {
          auto p = t.get<float>(name, 3);
          for (uint32_t i = 0; i < t.count(); ++i, p += 3) {
            auto v = frame.vector({p[0], p[1], p[2]});
            std::copy(v.begin(), v.end(), p);
          }
        };
        rotate(pieces, "P");
        for (auto key : {"rigid.anchor_P", "frame_a_P", "frame_b_P"}) rotate(links, key);
      }
    }
    if (motion != Motion::reference) {
      auto& pieces = in.initial.at("pieces");
      auto& links = in.initial.at("links");
      auto scale = pieces.get<float>("scale", 3);
      bool chip = motion == Motion::chip;
      scale[0] = scale[1] = chip ? .2f : 2.f;
      scale[2] = .2f;
      scale[3] = scale[4] = 2.f;
      pieces.get<float>("P", 3)[5] -= 1.3f;
      links.get<float>("frame_b_P", 3)[2] += 1.3f;
      links.get<float>("break_force")[0] = .01f;
      std::fill_n(pieces.get<float>("rigid.restitution"), 2, 1.f);
      in.substeps = 8;
      in.gravity[2] = chip ? -100.f : -80.f;
    }
    if (threads == 8)
      in.clock = Clock(Rational("0"), {{1, Rational("1/10")}, {1, Rational("0")}});
    auto last = in.clock.last();
    WorldInfo info{threads, 1, 0, 0, 0};
    info.device = device;
    World w(info);
    std::vector<std::unique_ptr<Module>> modules;
    auto smoke_record = in.records.front();
    if (argc > 3) smoke_record.parameters.at("voxel") = std::stof(argv[3]);
    modules.push_back(smoke::create(smoke_record, "smoke.0", argc > 1 ? 4096 : capacity));
    if (argc == 1) {
      if (threads == 7) modules.front() = std::make_unique<RetrySmoke>(std::move(modules.front()));
      auto fire = smoke_record;
      fire.kind = "fire";
      fire.material = "explosion";
      fire.parameters["premixed"] = .75f;
      fire.parameters["heat_rate_k_s"] = 1100;
      for (auto key : {"wind_x","wind_y","wind_z"}) fire.parameters[key] = 0;
      fire.parameters["start"] = .025f;
      fire.parameters["duration"] = .04f;
      fire.profile = {{"area", 10}, {"life", 3}, {"fall", 0}, {"speed", 3},
                      {"burn", 8}, {"cooling", .6f}, {"heat", 1200}, {"soot", .3f}};
      if (threads == 1) {
        // Size a full-capacity record without allocating its GPU fields.
        auto probe = info;
        probe.limits = &device->limits();
        // Plan the same point fire under two budgets and across the
        // portable binding floor without allocating the corresponding VRAM.
        auto caps = *probe.limits;
        caps.binding_bytes = 1ull << 30;
        caps.budget = 24ull << 30;
        probe.limits = &caps;
        auto plan = [&] {
          return smoke::create(fire, "fire.0", smoke::max_tiles)->declare(in, probe).demand;
        };
        auto large = plan();
        if (large.tiles <= 58254) throw std::runtime_error("Fixed smoke capacity");
        for (auto& a : large.arrays)
          if (a.name == "fire.0/mac" && gpu::layout(a,caps,probe.held).pages != 3)
            throw std::runtime_error("MAC page count");
        probe.device_budget = 4ull << 30;
        if (plan().tiles >= large.tiles) throw std::runtime_error("Ignored device budget");
        probe.device_budget = 0;
        caps.binding_bytes = 128ull << 20;
        if (plan().tiles != 16384) throw std::runtime_error("Portable pressure limit");
        probe.limits = &device->limits();
        auto demand = smoke::create(fire, "fire.0", 4096)->declare(in, probe).demand;
        for (auto& a : demand.arrays)
          if ((a.memory == gpu::Memory::readback && a.capacity * a.stride > (4u << 20)) ||
              (a.roles == SCRATCH && a.capacity == 4096 && a.stride >= 2048 && a.initial == UINT64_MAX))
            throw std::runtime_error("Full-grid fire scratch allocation");
      }
      modules.push_back(smoke::create(fire, "fire.0", 512));
      auto coarse = in.records.front();
      coarse.parameters.at("voxel") *= 1.5f;
      modules.push_back(smoke::create(coarse, "smoke.coarse", 96));
    }
    // Downstream smoke alone must request physical break events.
    in.records.clear();
    in.grids.clear();
    World::TakeIndex take;
    if (argc==1 && threads==3) {
      take=[&](int64_t k) { return ticks.at(k); };
      cb.read=[&](const Block &b,void *p) {
        if (b.pack=="scene") return dir.read(b,p);
        auto &data=packs.at({b.pack,b.offset});
        if (data.size()!=b.bytes) throw std::runtime_error("Bad take range");
        std::memcpy(p,data.data(),data.size());
      };
    }
    w.load(std::move(in), {}, std::move(modules),std::move(take));
    bool emitted = false;
    float previous_z = 0;
    cb.sample = [&](const Generation& g) {
      if (g.tables.count("impact.poses"))
        std::cout << "shards " << g.tables.at("impact.poses").count()
                  << " motion " << g.tables.at("impact.motion").count() << " ";
      auto& grid = g.grids.at("smoke.0");
      if (!g.tick.k && grid.schema.capacity != 1)
        throw std::runtime_error("Idle gas reserved full host grid");
      float maximum = 0;
      double sum = 0;
      auto p = grid.values.get<float>("density");
      for (uint32_t i = 0; i < grid.values.count(); ++i) {
        if (!std::isfinite(p[i]) || p[i] < 0) throw std::runtime_error("Bad density");
        maximum = std::max(maximum, p[i]);
        sum += p[i];
      }
      std::cout << g.tick.k << " tiles " << grid.keys.count() << " peak " << maximum << " sum " << sum
                << std::endl;
      if (argc == 1 && maximum > 0) {
        const auto& other = g.grids.at("smoke.coarse").values;
        auto density = other.get<float>("density");
        double coarse = 0;
        for (uint32_t i = 0; i < other.count(); ++i) coarse += density[i];
        if (!(coarse > 0 && std::isfinite(coarse))) throw std::runtime_error("Missing coarse smoke");
      }
      if (motion != Motion::reference && threads == 1) {
        // Both the thin slab and the small rigid chip reverse in the second
        // interval. Endpoint interpolation misses the contact in the plume.
        float z = g.tables.at("pieces").get<float>("P", 3)[2];
        if (g.tick.k == 2) {
          auto& knots = g.tables.at("knots");
          float bottom = previous_z;
          auto body = g.tables.at("pieces").get<Id>("id")[0];
          for (uint32_t i = 0; i < knots.count(); ++i) {
            if (knots.get<Id>("id")[i] != body) continue;
            bottom = std::min(bottom, knots.get<float>("P", 3)[3*i+2]);
          }
          if (!(bottom < std::min(previous_z,z) - .2f && emitted && maximum > 0))
            throw std::runtime_error("Expected a mid-tick rebound in existing smoke");
          // Negative control: re-index the identical take with only the
          // moving body's interior heights replaced by the endpoint chord.
          Generation chord{g.tick,g.serial};
          chord.births = g.births;
          chord.knot_h = g.knot_h;
          chord.dense = g.dense;
          for (auto &[name,table] : g.tables) {
            auto &copy = chord.tables.emplace(name,Table(table.schema())).first->second;
            copy.resize(table.count());
            if (!table.count()) continue;
            for (size_t i=0; i<table.schema().columns.size(); ++i)
              std::memcpy(copy.data(i), table.data(i), table.count()*table.schema().columns[i].stride());
          }
          auto &path = chord.tables.at("knots");
          for (uint32_t i=0; i<path.count(); ++i)
            if (path.get<Id>("id")[i] == body)
              path.get<float>("P",3)[3*i+2] = previous_z + path.get<float>("frac")[i]*(z-previous_z);
          auto prior = catalog;
          straight_pack = packs;
          straight = vsim::index(chord,prior,[&](const Block& b,const void* data) {
            straight_pack.emplace(std::make_pair(b.pack,b.offset),std::string(static_cast<const char*>(data),b.bytes));
          }).json;
          rebound_density.assign(p,p+grid.values.count());
        }
        previous_z = z;
      }
      if (twins) {
        Frame frame{rotated ? Up::Y : Up::Z, Up::Z};
        for (uint32_t i = 0; i < grid.keys.count(); ++i) {
          auto key = grid.keys.get<int32_t>("keys", 3) + 3 * i;
          for (int j = 0; j < 512; ++j) {
            auto x = frame.voxel({key[0] + j % 8, key[1] + (j / 8) % 8, key[2] + j / 64});
            twin[{g.tick.k, x}] += (rotated ? -1 : 1) * p[512 * i + j];
          }
        }
      } else if (argc == 1) {
        if (threads==1) {
          ticks.push_back(vsim::index(g,catalog,[&](const Block& b,const void* data) {
            packs.emplace(std::make_pair(b.pack,b.offset),std::string(static_cast<const char*>(data),b.bytes));
          }).json);
        }
        std::string state;
        for (auto key : {"smoke.0", "smoke.coarse", "fire.0"}) {
          auto& v = g.grids.at(key);
          auto n = v.keys.count();
          state.append(reinterpret_cast<const char*>(&n), sizeof(n));
          if (!n && g.tick.k && v.schema.name == "fire.0") throw std::runtime_error("Missing burst");
          if (n) {
            state.append(static_cast<const char*>(v.keys.data(0)), 12ull * n);
            state.append(reinterpret_cast<const char*>(v.values.get<float>("density")), 2048ull * n);
            state.append(reinterpret_cast<const char*>(v.values.get<float>("vel", 3)), 6144ull * n);
            if (v.schema.name == "fire.0") {
              for (auto field : {"temperature", "fuel", "flame", "front", "density"}) {
                auto data = v.values.get<float>(field);
                float peak = 0;
                for (uint32_t i = 0; i < v.values.count(); ++i) {
                  if (!std::isfinite(data[i]) || data[i] < 0) throw std::runtime_error(field);
                  peak = std::max(peak, data[i]);
                }
                if (!(peak > 0)) throw std::runtime_error(field);
                if (std::string(field) == "flame" && peak > 1)
                  throw std::runtime_error("Burn exceeded tick mixing capacity");
                state.append(reinterpret_cast<const char*>(data), 2048ull*n);
              }
            }
          }
        }
        if (threads == 1)
          baseline.push_back(std::move(state));
        else if (control && g.tick.k == 2) {
          if (std::equal(rebound_density.begin(),rebound_density.end(),p,p+grid.values.count()))
            throw std::runtime_error("Endpoint-only path produced unchanged density");
        } else if (state != baseline.at(threads == 8 && g.tick.k == 2 ? 1 : g.tick.k))
          throw std::runtime_error("Smoke changed with thread count");
      }
      emitted |= maximum > 0;
      if (argc > 1) {
        auto& pieces = g.tables.at("pieces");
        std::ofstream poses(std::string(argv[1]) + "/" + std::to_string(g.tick.k) + ".poses",
                            std::ios::binary);
        for (size_t i = 0; i < pieces.count(); ++i) {
          poses.write(reinterpret_cast<const char*>(pieces.get<Id>("id") + i), 8);
          poses.write(reinterpret_cast<const char*>(pieces.get<float>("P", 3) + 3 * i), 12);
          poses.write(reinterpret_cast<const char*>(pieces.get<float>("orient", 4) + 4 * i), 16);
        }
        if (!poses) throw std::runtime_error("Pose output failure");
        auto write = [&](const Grid& volume, const char* suffix) {
          auto n = volume.keys.count();
          std::ofstream f(std::string(argv[1]) + "/" + std::to_string(g.tick.k) + suffix, std::ios::binary);
          f.write(reinterpret_cast<const char*>(&n), 4);
          f.write(static_cast<const char*>(volume.keys.data(0)), 12ull * n);
          f.write(reinterpret_cast<const char*>(volume.values.get<float>("density")), 2048ull * n);
          if (!f) throw std::runtime_error("Smoke output failure");
        };
        write(grid, ".bin");
      }
      return true;
    };
    if (argc == 1 && threads == 1) {
      if (!w.advance(1, cb)) return true;
      saved_metrics = w.metrics();
      index = w.save([&](const Block& b, const void* data) {
        blocks.emplace(b.offset, std::string(static_cast<const char*>(data), b.bytes));
      });
    }
    if (threads == 8) {
      auto resident = cb;
      resident.sample = {};
      if (!w.advance(1, resident)) return true;
    }
    if (argc == 1 && threads == 2) {
      w.restore(index, [&](const Block& b, void* data) {
        if (b.pack.find("checkpoint-") != 0) return dir.read(b, data);
        auto& bytes = blocks.at(b.offset);
        if (bytes.size() != b.bytes) throw std::runtime_error("Bad checkpoint range");
        std::memcpy(data, bytes.data(), bytes.size());
      });
    }
    if (argc==1 && (threads==2 || threads==8) && w.metrics()!=saved_metrics)
      throw std::runtime_error("Pressure diagnostics differ after restoring a committed tick");
    if (argc>1) {
      auto root=std::filesystem::path(argv[1]);
      auto target=argc>2?std::stoi(argv[2]):last;
      if (argc>4) {
        auto file=root/(std::string(argv[4])+".checkpoint");
        w.restore(read(file.string().c_str()),[&](const Block& b,void* data) {
          if (b.pack.find("checkpoint-")!=0) return dir.read(b,data);
          std::ifstream f(root/(b.pack+".pack"),std::ios::binary);
          if (!f.seekg(b.offset).read(static_cast<char*>(data),b.bytes))
            throw std::runtime_error("Checkpoint read failure");
        });
      }
      if (!w.advance(target,cb)) return true;
      std::ofstream pack;
      auto index=w.save([&](const Block& b,const void* data) {
        if (!pack.is_open()) pack.open(root/(b.pack+".pack"),std::ios::binary);
        if (!pack.seekp(b.offset).write(static_cast<const char*>(data),b.bytes))
          throw std::runtime_error("Checkpoint write failure");
      });
      if (!(std::ofstream(root/(std::to_string(target)+".checkpoint"))<<index))
        throw std::runtime_error("Checkpoint index failure");
      return !emitted;
    }
    if (!w.advance(last, cb) || !emitted) return true;
    if (threads==8 && w.metrics()!=saved_metrics)
      throw std::runtime_error("Paused tick changed pressure diagnostics");
    return false;
  };
  if (argc > 1) return run(2);
  if (run(1) || run(4) || run(2) || run(7) || run(8) || run(5) || run(6) || run(3)) return 1;
  try {
    run(1, Motion::reference, false, 32);
    throw std::runtime_error("Smoke cropped to fit a small grid");
  } catch (const Error& e) {
    if (e.code != "smoke.capacity" || e.bytes < 64 * 512 * 190) throw;
  }
  // An ambient wind carries the pulse beyond the original source halo
  // in a single tick. No live plane may border a missing tile.
  {
    Callbacks cb;
    cb.read = [&](auto& b, void* p) { dir.read(b,p); };
    auto in=vsim::load(read("manifest.json"),read("scene.json"),cb.read);
    in.gravity={};
    in.initial.at("links").resize(0);
    auto& pieces=in.initial.at("pieces");
    pieces.get<uint8_t>("rigid.active")[0]=0;
    pieces.get<float>("P",3)[3]=100;
    std::fill_n(pieces.get<float>("P",3),3,0.f);
    std::fill_n(pieces.get<float>("scale",3),3,.01f);
    in.records={{"fire","wind","explosion",{"A"},
                 {{"amount",.01f},{"voxel",.2f},{"turbulence",0},{"start",0},{"duration",.01f},
                  {"wind_x",50},{"wind_y",0},{"wind_z",0},{"premixed",1}},
                 {{"area",1},{"life",3},{"fall",0},{"speed",3},{"burn",8},
                  {"cooling",.6f},{"heat",1200},{"soot",.3f}}}};
    in.grids={{"fire.0",.2f,{{column("density",BOTH),FieldClass::fog},
                              {column("vel",BOTH),FieldClass::vector},
                              {column("fuel",BOTH),FieldClass::fog},
                              {column("temperature",BOTH),FieldClass::fog},
                              {column("flame",BOTH),FieldClass::fog}}}};
    WorldInfo info{1,1,0,0,0};
    info.device=device;
    World w(info);
    w.load(std::move(in));
    bool crossed=false;
    cb.sample=[&](const Generation& g) {
      auto& grid=g.grids.at("fire.0");
      for (unsigned i=0;i<grid.values.count();++i) {
        if (grid.values.get<float>("temperature")[i]<=293.1f) continue;
        auto k=grid.keys.get<int32_t>("keys",3)+3*(i/512);
        crossed |= k[0]>=16;
        for (int a=0;a<3;++a) {
          int x=(i>>(3*a))&7;
          if (x!=0 && x!=7) continue;
          Key other{k[0],k[1],k[2]};
          other[a]+=x ? 8 : -8;
          if (grid.tile_row(other)==UINT32_MAX) throw std::runtime_error("Clipped pulse");
        }
      }
      return true;
    };
    if (!w.advance(1,cb) || !crossed) throw std::runtime_error("Lost fast pulse");
  }
  // The same box at two distances. Keep the outlet stationary and the
  // gas source cold to isolate the front, including its in-flight state.
  std::map<uint64_t,std::string> frontBlocks;
  std::string frontIndex;
  auto front = [&](float distance, float strength, bool retry=false, bool resume=false, double start=.01) {
    Callbacks cb;
    cb.read = [&](auto& b, void* p) { dir.read(b,p); };
    auto in=vsim::load(read("manifest.json"),read("scene.json"),cb.read);
    in.gravity={};
    in.clock=Clock(Rational("100000000"),{{6,Rational("1/10")}});
    in.initial.at("links").resize(0);
    auto& pieces=in.initial.at("pieces");
    pieces.get<uint8_t>("rigid.active")[0]=0;
    pieces.get<uint8_t>("rigid.active")[1]=1;
    auto pos=pieces.get<float>("P",3);
    std::fill_n(pos,6,0.f);
    pos[3]=distance;
    std::fill_n(pieces.get<float>("scale",3),6,1.f);
    Record fire{"fire","front","explosion",{"A"},
                {{"amount",1},{"voxel",.25f},{"turbulence",0},{"start",start},{"duration",.03f},
                 {"wind_x",0},{"wind_y",0},{"wind_z",0},{"blast_speed",10},{"blast_strength",strength}},
                {{"area",0},{"life",3},{"fall",0},{"speed",0},{"burn",8},
                 {"cooling",.6f},{"heat",1200},{"soot",.3f}}};
    in.records={fire};
    in.grids = {{"fire.0", .25f, {{column("density", BOTH), FieldClass::fog},
                                 {column("vel", BOTH), FieldClass::vector},
                                 {column("fuel", BOTH), FieldClass::fog},
                                 {column("temperature", BOTH), FieldClass::fog},
                                 {column("flame", BOTH), FieldClass::fog}}}};
    // An overflow after launch must neither recast nor lose pending hits.
    std::vector<std::unique_ptr<Module>> modules;
    if (retry) modules.push_back(std::make_unique<RetrySmoke>(smoke::create(fire,"retry.fire",64)));
    WorldInfo info{1,1,0,0,0};
    info.device=device;
    World w(info);
    w.load(std::move(in),{},std::move(modules));
    if (resume) w.restore(frontIndex,[&](const Block& b,void* dst) {
      if (b.pack.find("checkpoint-")!=0) return dir.read(b,dst);
      auto& data=frontBlocks.at(b.offset);
      if (data.size()!=b.bytes) throw std::runtime_error("Bad front checkpoint");
      std::memcpy(dst,data.data(),data.size());
    });
    std::vector<float> history;
    cb.sample=[&](const Generation& g) {
      auto& t=g.tables.at("pieces");
      if (start==.3 && g.tick.k==4 && !g.grids.at("fire.0").keys.count())
        throw std::runtime_error("Offset clock lost fire emission");
      if (g.tick.k>0) history.push_back(t.get<float>("P",3)[3]-distance);
      return true;
    };
    for (int k=resume ? 2 : 1;k<=6;++k) {
      if (!w.advance(k,cb)) throw std::runtime_error("Front stopped");
      if (k==1 && !retry && distance==4 && strength && frontIndex.empty())
        frontIndex=w.save([&](const Block& b,const void* data) {
          frontBlocks.emplace(b.offset,std::string(static_cast<const char*>(data),b.bytes));
        });
    }
    return history;
  };
  auto nearBox=front(2,100), farBox=front(4,100), cold=front(2,0);
  auto delayed=front(2,100,false,false,.3);
  if (delayed.at(4)!=0 || delayed.at(5)<=0) throw std::runtime_error("Offset clock lost front");
  auto resumed=front(4,100,false,true);
  if (nearBox.size()!=6 || nearBox[0]!=0 || nearBox[2]<=0 ||
      farBox[2]!=0 || farBox.back()<=0 || cold!=std::vector<float>(6,0))
    throw std::runtime_error("Front arrival or cold control");
  if (farBox!=front(4,100) || farBox!=front(4,100,true) ||
      resumed!=std::vector<float>(farBox.begin()+1,farBox.end()))
    throw std::runtime_error("Front changed on replay, retry or resume");
  // The same rigid pair with and without combustion. Tick one emits,
  // tick two receives its impulse even without a host publication callback.
  auto pulse = [&](float amount, bool publish, bool pinned = false) {
    Callbacks callbacks;
    callbacks.read = [&](auto& b, void* p) { dir.read(b, p); };
    auto in = vsim::load(read("manifest.json"), read("scene.json"), callbacks.read);
    auto& pieces = in.initial.at("pieces");
    pieces.get<float>("P", 3)[5] += 2;
    auto& links = in.initial.at("links");
    links.get<float>("frame_b_P", 3)[2] -= 1;
    links.get<float>("frame_a_P", 3)[2] += 1;
    links.get<float>("rigid.anchor_P", 3)[2] += 1;
    pieces.get<uint8_t>("rigid.active")[1] = !pinned;
    if (pinned) {
      links.get<float>("break_force")[0] = .001f;
      in.gravity = {};
    }
    in.records = {{"fire", "pulse", "explosion", {"A"},
                   {{"amount", amount}, {"voxel", .25f}, {"turbulence", 0}, {"start", 0},
                    {"duration", .04f}, {"wind_x", 0}, {"wind_y", 0}, {"wind_z", 0}},
                   {{"area", 1}, {"life", 3}, {"fall", 0}, {"speed", 3}, {"burn", 8},
                    {"cooling", .6f}, {"heat", 1200}, {"soot", .3f}}}};
    in.grids = {{"fire.0", .25f, {{column("density", BOTH), FieldClass::fog},
                                 {column("vel", BOTH), FieldClass::vector},
                                 {column("fuel", BOTH), FieldClass::fog},
                                 {column("temperature", BOTH), FieldClass::fog},
                                 {column("flame", BOTH), FieldClass::fog}}}};
    WorldInfo info{1, 1, 0, 0, 0};
    info.device = device;
    World w(info);
    w.load(std::move(in));
    if (publish) callbacks.sample = [](const Generation&) { return true; };
    if (!w.advance(1, callbacks)) throw std::runtime_error("Ignition failed");
    std::vector<float> positions;
    callbacks.sample = [&](const Generation& g) {
      if (g.grids.at("fire.0").schema.capacity > 512)
        throw std::runtime_error("Small fire reserved full host grid");
      auto& t = g.tables.at("pieces");
      auto p = t.get<float>("P", 3);
      if (pinned && g.tables.at("links").get<int64_t>("broken")[0] != (amount ? 2 : -1))
        throw std::runtime_error("Unexpected pinned bond failure tick");
      positions.assign(p, p+3*t.count());
      return true;
    };
    if (!w.advance(2, callbacks) || positions.empty()) throw std::runtime_error("Impulse failed");
    return positions;
  };
  if (argc==1) {
    // A row of sinks still needs dispatch and transport tiles but cannot
    // create a pressure plume. The same row of sources needs 8 tiles of
    // clearance at each end even on the very first tick.
    for (int mode : {2,1,3}) {
      auto in=vsim::load(read("manifest.json"),read("scene.json"),cb.read);
      Record fire{"fire","row","wood",{"A"},
                  {{"amount",0},{"voxel",.25f},{"turbulence",0},{"start",0},{"duration",0},
                   {"wind_x",0},{"wind_y",0},{"wind_z",0}},
                  {{"area",1},{"life",4},{"fall",0},{"speed",0},{"burn",5},{"cooling",.8f},
                   {"heat",2000},{"soot",1.2},{"decay",0},{"fade",0},{"burn_limit",100},{"flame_curl",0}}};
      MeshFlow row{};
      row.tick=1;
      row.sample[8]=.1f;
      row.sample[11]=mode==2 ? 293.f : 350.f;
      row.sample[13]=1;
      row.sample[14]=float(mode);
      for (int i=0;i<32;++i) row.particles.push_back({2.f*i+1,1,1,.125f,0,0,0,1});
      if (mode==3) {
        // A drain switches off before a geometry pulse in the same tick.
        // One outer step without an explicit switch would erase the pulse.
        in.clock=Clock(Rational("0"),{{1,Rational("1/20")}});
        row.sample[7]=.035f;
        row.sample[9]=1;
        row.sample[11]=293;
        row.sample[14]=1;
        fire.flows.push_back(row);
        row.sample[7]=0;
        row.sample[8]=.015f;
        row.sample[9]=0;
        row.sample[14]=2;
      }
      fire.flows.push_back(row);
      WorldInfo info{1,1,0,0,0};
      info.device=device;
      World w(info);
      std::vector<std::unique_ptr<Module>> modules;
      modules.push_back(smoke::create(fire,"fire.0",mode==2 ? 350 : 512));
      w.load(std::move(in),{},std::move(modules));
      Callbacks callbacks;
      callbacks.read=cb.read;
      callbacks.sample=[&](const Generation& g) {
        if (g.tick.k && mode==3) {
          auto& grid=g.grids.at("fire.0");
          auto rho=grid.values.get<float>("density");
          if (!grid.keys.count() || *std::max_element(rho,rho+512*grid.keys.count())<.9f)
            throw std::runtime_error("Inactive outflow removed a later pulse");
          return true;
        }
        if (g.tick.k && g.grids.at("fire.0").keys.count()!=(mode==2 ? 306 : 432))
          throw std::runtime_error("Incorrect particle pressure margin");
        return true;
      };
      if (!w.advance(1,callbacks)) throw std::runtime_error("Particle row advance");
    }
  }
  // A split wall spans a 16x8x8 domain. The lower panel is fixed,
  // the upper is bonded to it. Geometry emission ends on the first step.
  auto breach = [&](float fuel, float strength, bool sealed, float mass=30.f) {
    Callbacks callbacks;
    callbacks.read = [&](auto& b, void* p) { dir.read(b, p); };
    auto in = vsim::load(read("manifest.json"),read("scene.json"),callbacks.read);
    auto& pieces=in.initial.at("pieces");
    auto& links=in.initial.at("links");
    in.gravity={};
    in.clock=Clock(Rational("0"),{{20,Rational("1/20")}});
    auto pos=pieces.get<float>("P",3),scale=pieces.get<float>("scale",3);
    for (int i=0;i<2;++i) {
      pos[3*i]=-.125f; pos[3*i+1]=i ? .375f : 1.375f; pos[3*i+2]=.875f;
      scale[3*i]=.05f; scale[3*i+1]=1; scale[3*i+2]=2;
    }
    pieces.get<float>("mass")[0]=mass;
    auto anchor=links.get<float>("rigid.anchor_P",3);
    anchor[0]=-.125f; anchor[1]=anchor[2]=.875f;
    links.get<float>("break_force")[0]=strength;
    Record fire{"fire","room","explosion",{"C"},
                {{"amount",0},{"voxel",.25f},{"turbulence",0},{"start",0},{"duration",0},
                 {"wind_x",0},{"wind_y",0},{"wind_z",0}},
                {{"area",1},{"life",4},{"fall",0},{"speed",0},{"burn",15},{"cooling",.4f},
                 {"heat",2300},{"soot",3},{"decay",0},{"fade",0},{"burn_limit",100},{"flame_curl",0}}};
    // The sealed test checks the first rigid response. Vent the ends of
    // the longer shot so gas can pass through the breach.
    fire.closed=sealed ? 63 : 60;
    MeshFlow charge{};
    charge.tick=1;
    charge.sample[8]=.05f;
    charge.sample[10]=fuel;
    charge.sample[11]=fuel ? 1200 : 293;
    charge.sample[13]=1;
    charge.sample[14]=1;
    charge.particles.push_back({-.75f,1.25f,1.f,.75f,0,0,0,1});
    fire.flows.push_back(charge);
    in.records={fire};
    in.grids={{"fire.0",.25f,{{column("density",BOTH),FieldClass::fog},
                             {column("vel",BOTH),FieldClass::vector},
                             {column("fuel",BOTH),FieldClass::fog},
                             {column("temperature",BOTH),FieldClass::fog},
                             {column("flame",BOTH),FieldClass::fog}}}};
    in.grids.front().clip=std::array<Key,2>{{{-8,0,0},{7,7,7}}};
    WorldInfo info{1,1,0,0,0};
    info.device=device;
    World w(info);
    w.load(std::move(in));
    const int end=sealed ? 2 : 20;
    double farSide=0;
    callbacks.sample=[&](const Generation& g) {
      if (!g.tick.k) return true;
      auto& grid=g.grids.at("fire.0");
      double soot=0;
      float depth[8][16]{};
      for (uint32_t i=0;i<grid.keys.count();++i) {
        auto key=grid.keys.get<int32_t>("keys",3)+3*i;
        for (int j=0;j<512;++j) {
          int x=key[0]+j%8, y=key[1]+j/8%8;
          float density=grid.values.get<float>("density")[512*i+j];
          if (x>=1) soot+=density;
          if (x>=-8 && x<8 && y>=0 && y<8) depth[y][x+8]+=.25f*density;
        }
      }
      farSide=std::max(farSide,soot);
      auto broken=g.tables.at("links").get<int64_t>("broken")[0];
      auto x=g.tables.at("pieces").get<float>("P",3)[0];
      bool released=fuel && strength<1 && g.tick.k>=2;
      if (broken!=(released ? 2 : -1) || (!released && x!=-.125f) ||
          (released && g.tick.k==2 && x<=-.125f))
        throw std::runtime_error("Incorrect panel release or pressure timing");
      if (g.tick.k==end && fuel && !sealed && mass==30.f) {
        std::cout << "wall optical depth " << (released ? "breached" : "intact") << std::endl;
        for (int y=7;y>=0;--y) {
          for (auto d:depth[y]) std::cout << d << ' ';
          std::cout << std::endl;
        }
      }
      return true;
    };
    if (!w.advance(end,callbacks)) throw std::runtime_error("Room advance");
    return farSide;
  };
  breach(0,.001f,true);
  breach(2,.001f,true);
  // The same charge formerly caused runaway motion subdivision.
  breach(2,.001f,false,.25f);
  breach(2,.001f,false,2.f);
  // A lightweight panel clears a whole cell in the vented fixture.
  breach(2,.001f,false,30.f);
  auto shielded=breach(2,1e6f,false,5.f);
  auto exposed=breach(2,.001f,false,5.f);
  if (shielded!=0 || !(exposed>0)) throw std::runtime_error("Fractured wall shielding");
  std::cout << "downstream density sums " << shielded << " " << exposed << std::endl;
  // Timber post and lintel. The only authored burner sits on the post.
  std::map<uint64_t,std::string> timberBlocks;
  std::string timberIndex;
  auto house = [&](bool retry, bool resume) {
    Callbacks callbacks;
    callbacks.read = [&](auto& b, void* p) { dir.read(b, p); };
    auto in = vsim::load(read("manifest.json"), read("scene.json"), callbacks.read);
    auto& pieces = in.initial.at("pieces");
    in.gravity={};
    in.clock=Clock(Rational("0"),{{10,Rational("1/10")}});
    in.initial.at("materials").get<uint32_t>("chip")[0]=1;
    in.initial.at("links").resize(0);
    auto scale=pieces.get<float>("scale",3);
    scale[0]=scale[1]=.25f;
    scale[3]=1.5f;
    scale[4]=scale[5]=.25f;
    pieces.get<float>("P",3)[5]+=1.f;
    Record fire{"fire","house","wood",{"A"},
                {{"amount",1},{"voxel",.25f},{"turbulence",0},{"start",0},{"duration",.4f},
                 {"wind_x",0},{"wind_y",0},{"wind_z",0}},
                {{"area",1},{"life",4},{"fall",0},{"speed",.5f},{"burn",5},
                 {"cooling",.8f},{"heat",2000},{"soot",1.2f}}};
    auto feedback=std::make_shared<smoke::Feedback>();
    std::vector<std::unique_ptr<Module>> modules;
    modules.push_back(smoke::create(fire,"fire.0",256,feedback));
    if (retry) modules.front()=std::make_unique<RetrySmoke>(std::move(modules.front()));
    WorldInfo info{1,1,0,0,0};
    info.device=device;
    World w(info);
    w.load(std::move(in),{},std::move(modules));
    std::vector<smoke::Receiver> history;
    if (resume) w.restore(timberIndex,[&](const Block& b,void* dst) {
      if (b.pack.find("checkpoint-")!=0) return dir.read(b,dst);
      auto& data=timberBlocks.at(b.offset);
      if (data.size()!=b.bytes) throw std::runtime_error("Bad timber checkpoint");
      std::memcpy(dst,data.data(),data.size());
    });
    for (int k=resume ? 7 : 1;k<=10;++k) {
      if (!w.advance(k,callbacks)) throw std::runtime_error("House fire failed");
      auto& state=feedback->state[(k+1)&1];
      if (state.size()!=2) throw std::runtime_error("Missing timber receiver");
      if (!retry && k==6) timberIndex=w.save([&](const Block& b,const void* data) {
        timberBlocks.emplace(b.offset,std::string(static_cast<const char*>(data),b.bytes));
      });
      history.insert(history.end(),state.begin(),state.end());
    }
    return history;
  };
  auto timber=house(false,false);
  auto ignition=[&](size_t i) {
    for (;i<timber.size();i+=2) if (timber[i].remaining>0) return i/2+1;
    throw std::runtime_error("Timber failed to ignite");
  };
  if (ignition(0)>=ignition(1)) throw std::runtime_error("Timber ignition order");
  std::cout << "post and lintel ignition ticks " << ignition(0) << " " << ignition(1) << std::endl;
  for (auto replay:{house(true,false),house(false,true)}) {
    auto offset=timber.size()-replay.size();
    for (size_t i=0;i<replay.size();++i) {
      auto& a=timber[offset+i]; auto& b=replay[i];
      if (a.id!=b.id || a.impulse!=b.impulse || a.moment!=b.moment ||
          a.closing!=b.closing || a.magnitude!=b.magnitude || a.hot!=b.hot || a.remaining!=b.remaining)
        throw std::runtime_error("Coupling changed after retry or resume");
    }
  }
  auto hot = pulse(1, true);
  if (hot == pulse(0, true) || hot != pulse(1, false))
    throw std::runtime_error("Burn feedback missing or dependent on host publication");
  if (pulse(1, false, true) == pulse(0, false, true))
    throw std::runtime_error("Blast did not release a pinned member");
  auto& caps = static_cast<gpu::Backend&>(*device).caps;
  for (auto field : {&caps.device, &caps.driver, &caps.identity}) {
    auto saved = *field;
    *field += "-changed";
    bool refused = false;
    try {
      run(2);
    } catch (const Error& e) {
      if (e.code != "world.checkpoint") throw;
      refused = true;
    }
    *field = saved;
    if (!refused) throw std::runtime_error("Accepted incompatible GPU checkpoint");
  }
  for (auto motion : {Motion::wall, Motion::chip}) {
    baseline.clear();
    ticks.clear();
    catalog.clear();
    packs.clear();
    blocks.clear();
    if (run(1, motion) || run(3, motion)) return 1;
    ticks.at(2) = straight;
    packs = std::move(straight_pack);
    if (run(3, motion, true)) return 1;
  }
  double worst = 0;
  for (auto& item : twin) worst = std::max(worst, std::abs(item.second));
  std::cout << "twin error " << worst << std::endl;
  return worst > 1.e-4;
} catch (const Error& e) {
  std::cerr << e.code << " " << e.what() << " " << e.path << std::endl;
  return e.code == "gpu.absent" ? 77 : 1;
}
