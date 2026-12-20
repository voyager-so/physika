// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world/colliders.h"
#include "world/storage.h"
#include "solvers/pressure/solve.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace physika;
using namespace core;
using namespace world;
using namespace gpu;
void check(bool ok, int line) {
  if (!ok) throw std::runtime_error("collider test line " + std::to_string(line));
}
#define CHECK(x) check((x), __LINE__)
bool near(float x, float y) { return std::abs(x - y) < 0.0001f; }
constexpr Vec3 one{1, 1, 1};
constexpr Quat identity{0, 0, 0, 1};

struct Fixture {
  Device &device;
  Assets assets;
  std::vector<std::unique_ptr<Buffer>> storage;
  std::unique_ptr<Colliders> service;
  std::unique_ptr<world::Storage> arena;
  Views views;
  Chunks commands;
  uint64_t staged = 0;
  Step step{views, views, commands, [this](const View &v, ByteView src) {
              auto dst = v.pages.at(0);
              CHECK(dst.bytes >= src.size);
              dst.bytes = src.size;
              auto input = buffer(src.data, src.size, 1);
              staged += src.size;
              commands.push_back({"upload", uint32_t(src.size), {Copy{input.pages[0], dst}, Barrier{}}});
            }};
  explicit Fixture(Device &d) : device(d) {}
  View buffer(const void *data, size_t n, uint32_t stride) {
    auto &b =
        storage.emplace_back(device.allocate({n * stride, data ? Memory::upload : Memory::device}));
    if (data) std::memcpy(b->mapped(), data, n * stride);
    return {{b->view()}, n, stride, uint32_t(n)};
  }
  template <class T>
  View col(std::vector<T> data) {
    return buffer(data.data(), data.size(), sizeof(T));
  }
  template <class T>
  T *read(Page p) {
    auto &b = storage.emplace_back(device.allocate({p.bytes, Memory::readback}));
    commands.push_back({"read", uint32_t(p.bytes), {Copy{p, b->view()}, Barrier{}}});
    return static_cast<T *>(b->mapped());
  }
  void run() {
    auto receipt = device.executor().run(commands, device.completed(), 0, {});
    device.wait(receipt.signal);
    device.executor().collect();
    commands.clear();
  }
  void init(std::vector<Solid> list, ColliderDemand demand = {1, 16, 1024, 1024, 128, 24, 4}) {
    service = colliders(assets, list, demand, device.limits());
    service->warm(device);
    arena = std::make_unique<world::Storage>(device, service->plan(), 0);
    views = arena->views(0, 0);
    Views encoded;
    for (auto &[hash, bytes] : assets.all()) encoded[hex(hash)] = buffer(bytes.data(), bytes.size(), 1);
    service->bake(step, encoded);
    CHECK(staged <= service->uploads(0).bake);
    staged = 0;
  }
  Poses pose(std::vector<Id> ids, std::vector<Vec3> p, uint32_t jump = 0) {
    Poses result{};
    auto n = ids.size();
    result.pieces = {uint32_t(n),
                     {{"id", col(ids)},
                      {"P", col(p)},
                      {"orient", col(std::vector<Quat>(n, identity))},
                      {"scale", col(std::vector<Vec3>(n, one))},
                      {"jump", col(std::vector<uint32_t>(n, jump))}}};
    return result;
  }
  struct Contact {
    float *d;
    Vec3 *n, *v;
    Id *id;
  };
  Contact points(float t, std::vector<Vec3> x) {
    Contacts out{buffer(nullptr, x.size(), 4), buffer(nullptr, x.size(), 12),
                 buffer(nullptr, x.size(), 12), buffer(nullptr, x.size(), 8)};
    auto before = staged;
    service->points(step, t, col(x), uint32_t(x.size()), out);
    CHECK(staged - before <= service->uploads(0).points);
    return {read<float>(out.distance.pages[0]), read<Vec3>(out.normal.pages[0]),
            read<Vec3>(out.velocity.pages[0]), read<Id>(out.id.pages[0])};
  }
  std::pair<float *, float *> faces(float t, float previous = -1) {
    Grid g({"wall", 1, {}, 2});
    g.resize(2);
    int32_t keys[] = {-8, 0, 0, 0, 0, 0};
    std::copy_n(keys, 6, g.keys.get<int32_t>("keys", 3));
    g.rebuild();
    DeviceGrid grid{};
    grid.h = 1;
    auto &dir = grid.directory;
    dir.keys = buffer(keys, 2, 12);
    dir.lookup = buffer(g.lookup.get<uint32_t>("lookup", 2), g.lookup.count(), 8);
    dir.size = col<uint32_t>({2, uint32_t(g.lookup.count() - 1)}).pages[0];
    Walls out{buffer(nullptr, 2, face_slots * 4), buffer(nullptr, 2, face_slots * 4)};
    if (previous >= 0) {
      service->faces(step, previous, grid, out);
      out.substep = 1;
    }
    auto before = staged;
    service->faces(step, t, grid, out);
    CHECK(staged - before <= service->uploads(2).faces);
    return {read<float>(out.solid_frac.pages[0]), read<float>(out.solid_vel.pages[0])};
  }
};

// A closed room split by two thin panels at the sparse tile seam. Compare
// the GPU wrench with independent quadrature of the projected pressure.
void room(Device &device) {
  device.warm_group(pressure::Solver::kernels());
  auto run = [&](bool open, float expansion) {
    Fixture f(device);
    auto half = f.assets.insert(encode_shape({"BOX",2,{.05f,2,4}}));
    auto panel = f.assets.insert(encode_shape({"BOX",2,{.05f,.5f,1}}));
    auto empty=f.assets.insert(encode_shape({"EMPTY",2,{}}));
    f.init({{1,half,one,0},{4,empty,one,0},{2,half,one,0},{3,panel,one,0}});
    CHECK(f.service->receivers()==std::vector<Id>({1,2,3}));
    auto pose=f.pose({1,2,3},{{-.5f,1.5f,3.5f},{-.5f,open ? 15.5f : 5.5f,3.5f},{2.5f,5.5f,3.5f}});
    pose.pieces.columns.at("scale")=f.col<Vec3>({one,one,{1,2,1}});
    pose.pieces.columns.at("orient")=f.col<Quat>({identity,identity,{0,0,1,0}});
    f.service->prepare(f.step,{pose,pose,1,{}});
    Grid host({"room",1,{},2});
    host.resize(2);
    int32_t keys[]={-8,0,0,0,0,0};
    std::copy_n(keys,6,host.keys.get<int32_t>("keys",3));
    host.rebuild();
    DeviceGrid grid{};
    grid.h=1;
    auto& dir=grid.directory;
    dir.keys=f.buffer(keys,2,12);
    dir.lookup=f.buffer(host.lookup.get<uint32_t>("lookup",2),host.lookup.count(),8);
    dir.size=f.col<uint32_t>({2,uint32_t(host.lookup.count()-1)}).pages[0];
    auto& v=grid.fields;
    v["fraction"]=f.buffer(nullptr,2,6912);
    v["wall"]=f.buffer(nullptr,2,6912);
    f.service->faces(f.step,.5f,grid,{v["fraction"],v["wall"]});
    auto covered=f.read<float>(v["fraction"].pages[0]);
    f.run();
    std::vector<float> aperture(3456), mac(3456), rhs(1024);
    for (int tile=0;tile<2;++tile) for (int k=0;k<512;++k) {
      for (int a=0;a<3;++a) {
        auto j=1728*tile+512*a+k;
        if (((k>>(3*a))&7) || (tile && !a)) aperture[j]=1-covered[j];
      }
    }
    rhs[cell(-2,5,3)]=expansion;
    v["aperture"]=f.buffer(aperture.data(),2,6912);
    v["mac"]=f.buffer(nullptr,2,6912);
    f.step.upload(v["mac"],{mac.data(),mac.size()*4});
    v["expansion"]=f.buffer(rhs.data(),2,2048);
    v["pressure"]=f.buffer(nullptr,2,2048);
    pressure::Solver solver{device};
    constexpr float dt=.125f;
    solver.solve(f.step,grid,dt,1.2f);
    // Supply a known flux independent of the pressure solution to
    // verify that coupling reads whole-face flux, not open-face speed.
    // Raw expansion at the panel must not change work when the
    // projected field is uniform (zero compatible divergence).
    std::fill(rhs.begin(),rhs.end(),1.f);
    f.step.upload(v["expansion"],{rhs.data(),rhs.size()*4});
    std::vector<float> flux(3456, .375f);
    v["volume"]=f.buffer(flux.data(),2,6912);
    auto loads=f.buffer(nullptr,3,sizeof(world::PressureLoad));
    uint32_t zero[72]{};
    // The rotated panel has an off-axis centre of mass at y=5.25.
    float offset=.125f;
    std::memcpy(zero+2*24+14,&offset,sizeof(offset));
    f.step.upload(loads,{zero,sizeof(zero)});
    f.service->integrate(f.step,.5f,grid,dt,loads,nullptr);
    auto p=f.read<float>(v["pressure"].pages[0]);
    auto w=f.read<int64_t>(loads.pages[0]);
    f.run();
    // The panel behind the seam spans y=5,6 and z=3,4.
    double force=0, my=0, mz=0, closing=0, magnitude=0;
    for (int y=5;y<=6;++y) for (int z=3;z<=4;++z) {
      double j=dt*(p[512+cell(2,y,z)]-p[512+cell(3,y,z)]);
      force+=j;
      closing+=std::max(0.,j*.375);
      magnitude+=std::abs(j);
      my+=(z-3.5)*j;
      mz-=(y-5.25)*j;
    }
    CHECK(std::abs(force-w[24]*0x1p-32)<1.e-6);
    CHECK(std::abs(my-w[28]*0x1p-32)<1.e-6);
    CHECK(std::abs(mz-w[29]*0x1p-32)<1.e-6);
    CHECK(std::abs(closing-w[32]*0x1p-32)<1.e-6);
    CHECK(std::abs(magnitude-w[33]*0x1p-32)<1.e-6);
    if (!expansion) for (int i=0;i<3;++i)
      for (int j=0;j<6;++j) CHECK(!w[12*i+j]);
    if (open) {
      // All 64 patches contribute less than half a 32-bit fractional
      // work unit each. Their sum must survive the reduction.
      std::fill(mac.begin(),mac.end(),1.e-8f);
      f.step.upload(v["volume"],{mac.data(),mac.size()*4});
      f.step.upload(loads,{zero,sizeof(zero)});
      f.service->integrate(f.step,.5f,grid,dt,loads,nullptr);
      auto tiny=f.read<uint32_t>(loads.pages[0]);
      f.run();
      double work=tiny[64]*0x1p-32+tiny[68]*0x1p-64;
      CHECK(work>0 && std::abs(work-closing*1.e-8/.375)<1.e-14);

      // A stationary liquid with 1 m/s of available head on the second
      // tile can support the panel even with no incident face motion.
      std::fill(mac.begin(),mac.end(),0.f);
      std::fill(rhs.begin(),rhs.end(),0.f);
      for (int y=5;y<=6;++y) for (int z=3;z<=4;++z)
        rhs[512+cell(2,y,z)]=1.f;
      f.step.upload(v["pressure"],{rhs.data(),rhs.size()*4});
      v["incident_source"]=f.buffer(rhs.data(),2,2048);
      f.step.upload(v["volume"],{mac.data(),mac.size()*4});
      f.step.upload(loads,{zero,sizeof(zero)});
      f.service->integrate(f.step,.5f,grid,dt,loads,nullptr);
      auto head=f.read<int64_t>(loads.pages[0]);
      f.run();
      CHECK(std::abs(head[32]*0x1p-32-4*dt)<1.e-6);
    }
    return std::abs(force);
  };
  CHECK(run(false,0)==0);
  auto shielded=run(false,1), exposed=run(true,1);
  std::cout << "panel impulse sealed " << shielded << " breached " << exposed << std::endl;
  CHECK(shielded<1.e-6 && exposed>1.e-5);
}

void emitter_reach(Device &device) {
  Fixture f(device);
  auto shape = f.assets.insert(encode_shape({"SPHERE", 2, {1.f}}));
  f.init({{7, shape, one, 0, true}});
  auto pose = f.pose({7}, {{0, 0, 0}});
  f.service->prepare(f.step, {pose, pose, 1, {}});
  auto x = f.col<Vec3>({{.25f,0,0}, {1.49f,0,0}, {1.51f,0,0}, {1.5f,0,0}});
  Contacts out{f.buffer(nullptr,4,4), f.buffer(nullptr,4,12), f.buffer(nullptr,4,12),
               f.buffer(nullptr,4,12), 7, nullptr, 0, .5f};
  f.service->points(f.step, .5f, x, 4, out);
  auto id = f.read<uint32_t>(out.id.pages[0]);
  auto d = f.read<float>(out.distance.pages[0]);
  f.run();
  CHECK(id[0]==7 && near(d[0],-.75f));
  CHECK(id[3]==7 && near(d[1],.49f));
  CHECK(id[6]==0);
  CHECK(id[9]==7 && near(d[3],.5f));
}

void emitter_bounds(Device &device) {
  Fixture f(device);
  auto source = f.assets.insert(encode_shape({"BOX", 2, {.1f,.1f,.1f}}));
  auto floor = f.assets.insert(encode_shape({"BOX", 2, {500.f,500.f,.1f}}));
  f.init({{1,source,one,0,true},{2,floor,one,0}}, {.05f,0,0,0,0});
  auto pose = f.pose({1,2}, {{8,0,0},{0,0,-100}});
  auto sweep = f.service->prepare(f.step, {pose,pose,1,{}});
  f.run();
  CHECK(sweep.emitters.size()==1 && sweep.emitters[0].first==1);
  auto bounds=sweep.emitters[0].second;
  GridDecl grid{"fire.0",.1f,{}};
  grid.clip=std::array<Key,2>{{{80,-4,-4},{95,4,4}}};
  auto range=bounds->tiles(.05f,grid,0);
  CHECK(range && (*range)[0][0]==80 && (*range)[1][0]==80);
  grid.clip=std::array<Key,2>{{{0,-4,-4},{7,4,4}}};
  CHECK(!bounds->tiles(.05f,grid,0));
}

void returning(Device &device, uint32_t capacity) {
  Fixture f(device);
  auto shape = f.assets.insert(encode_shape({"BOX", 2, {.05f, 2, 2}}));
  Id id = (1ull << 42) + 3;
  f.init({{id, shape, one, 0}}, {1, 0, capacity, capacity, 4});
  auto start = f.pose({id}, {{-10.5f, 3, 3}});
  auto end = start;
  end.knots = {1,
               {{"id", f.col<Id>({id})},
                {"P", f.col<Vec3>({{9.5f, 3, 3}})},
                {"frac", f.col<float>({.5f})},
                {"orient", f.col<Quat>({identity})}}};
  auto sweep = f.service->prepare(f.step, {start, end, 2, {}});
  CHECK(f.staged <= f.service->uploads(0).prepare);
  auto required = f.read<uint32_t>(sweep.required);
  auto steps = f.read<uint32_t>(sweep.subdivisions);
  auto count = f.read<uint32_t>(sweep.tiles.count);
  auto keys = f.read<Key>(sweep.tiles.origins.pages[0]);
  f.run();
  CHECK(*steps == 40 && required[0] == 0 && required[1] == required[2] && required[1] > 1);
  CHECK(*count == std::min(capacity, required[1]));
  if (required[1] > capacity) return;
  for (int x = -16; x <= 8; x += 8) CHECK(std::find(keys, keys + *count, Key{x, 0, 0}) != keys + *count);
  auto topology = sparse({"swept", 1, {}, capacity}, capacity, device.limits());
  topology->warm(device);
  world::Storage directory(device, topology->plan(), 0);
  f.views.merge(directory.views(0, 0));
  auto grid = topology->bind(f.views);
  auto need = f.buffer(nullptr, 1, 4);
  topology->rebuild(f.step, sweep.tiles, grid.directory, need.pages[0]);
  auto size = f.read<uint32_t>(grid.directory.size);
  auto away = f.points(.25f, {{0, 3, 3}});
  auto back = f.points(.75f, {{0, 3, 3}});
  auto [frac, vel] = f.faces(.25f, .15f);
  f.run();
  CHECK(*size == *count);
  CHECK(*away.id == id && near(*away.d, .45f) && near(away.n[0][0], 1));
  CHECK(near(away.v[0][0], 20) && near(back.v[0][0], -20));
  auto index = face_slots + negative_face(0, cell(0, 3, 3));
  CHECK(frac[index] == 1 && near(vel[index], 20));
  CHECK(frac[high_face(0, 3, 3)] == 0);
  f.service->prepare(f.step, {start, end, 2, {}});
  auto replay = f.faces(.25f);
  f.run();
  CHECK(!std::memcmp(frac, replay.first, 2 * face_slots * 4));
  CHECK(!std::memcmp(vel, replay.second, 2 * face_slots * 4));
  end = f.pose({id}, {{9.5f, 3, 3}}, 1);
  auto jump = f.service->prepare(f.step, {start, end, 2, {}});
  steps = f.read<uint32_t>(jump.subdivisions);
  auto landed = f.points(.25f, {{9.5f, 3, 3}, {0, 3, 3}});
  f.run();
  CHECK(*steps == 1 && landed.d[0] < 0 && landed.d[1] > 8 && landed.v[0] == Vec3{});
  // Birth midway through an interval. Sampling the earlier, empty interval
  // must preserve the sweep for later poses.
  Poses empty{};
  end.knots = {2, {{"id", f.col<Id>({id,id})},
                   {"P", f.col<Vec3>({{8.5f,3,3},{9.5f,3,3}})},
                   {"frac", f.col<float>({.5f,1.f})},
                   {"orient", f.col<Quat>({identity,identity})}}};
  f.service->prepare(f.step,{empty,end,1,{}});
  auto before=f.points(.25f,{{9,3,3}});
  auto after=f.points(.75f,{{9,3,3}});
  auto endpoint=f.points(1,{{9.5f,3,3}});
  f.run();
  CHECK(*endpoint.id==id && *endpoint.d<0);
  CHECK(!*before.id && *after.id==id && *after.d<0 && near(after.v[0][0],2));
  end = f.pose({id}, {{3.5f, 3, 3}}, 1);
  end.knots = {1, {{"id", f.col<Id>({id})},
                   {"P", f.col<Vec3>({{3.5f,3,3}})},
                   {"frac", f.col<float>({1.f})},
                   {"orient", f.col<Quat>({identity})}}};
  f.service->prepare(f.step,{empty,end,1,{}});
  auto justBefore=f.points(.99f,{{3.5f,3,3}});
  auto exact=f.points(1,{{3.5f,3,3}});
  auto atBirth = f.faces(1, .99f);
  auto fresh = f.faces(1);
  f.run();
  CHECK(fresh.first[face_slots + negative_face(0, cell(4, 3, 3))] > 0);
  CHECK(!std::memcmp(atBirth.first, fresh.first, 2 * face_slots * 4));
  CHECK(!*justBefore.id && *exact.id==id && *exact.d<0);
}
void overlap(Device &device) {
  Fixture f(device);
  auto shape = f.assets.insert(encode_shape({"BOX", 2, {1, 1, 1}}));
  f.init({{5, shape, one, 0}, {2, shape, one, 0}});
  auto p = f.pose({2, 5}, {{-2, 2, 2}, {-2, 2, 2}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto a = f.points(.5f, {{-2, 2, 2}});
  auto [frac, v] = f.faces(.5f, .25f);
  f.run();
  CHECK(*a.id == 2 && near(*a.d, -1));
  auto index = negative_face(0, cell(-2, 2, 2));
  CHECK(frac[index] == 1 && v[index] == 0);
  // A stationary box shares its tile with a translating box. Preserve
  // the first surface while clearing the departing box's old faces.
  auto left = f.pose({2, 5}, {{-1, 2, 2}, {-7, 2, 2}});
  auto right = f.pose({2, 5}, {{-1, 2, 2}, {-5, 2, 2}});
  f.service->prepare(f.step, {left, right, 1, {}});
  auto cached = f.faces(1, 0);
  auto fresh = f.faces(1);
  f.run();
  CHECK(cached.first[negative_face(0, cell(-1, 2, 2))] == 1);
  CHECK(!std::memcmp(cached.first, fresh.first, 2 * face_slots * 4));
  CHECK(!std::memcmp(cached.second, fresh.second, 2 * face_slots * 4));
  auto q = f.pose({2, 5}, {{-2, 2, 2}, {20, 2, 2}});
  q.pieces.columns["orient"] = f.col<Quat>({{0, 0, 1, 0}, identity});
  f.service->prepare(f.step, {p, q, 1, {}});
  auto spin = f.points(.5f, {{-2, 3.5f, 2}});
  f.run();
  CHECK(near(*spin.d, .5f) && near(spin.v[0][0], -3.14159265f));
}
void releaseCorner(Device &device, bool slit) {
  Fixture f(device);
  // Floor and right wall are two faces of one shell. A narrowing
  // clearance below the box forces the marker to its right edge.
  // A seam just beside the contact is nearer than the actual side.
  // Its edge must not count as another wall.
  auto tank = slit ? f.assets.insert(encode_shape({"MESH", 2, {
      -8,0,-.125f, 2.25f,-8,-.125f, 2.25f,8,-.125f,
      -8,.675f,-.025f, 8,.675f,-.025f, 0,8,-.025f,
      -8,-.675f,-.025f, 8,-.675f,-.025f, 0,-8,-.025f}}))
      : f.assets.insert(encode_shape({"MESH", 2, {
      -8,0,-.125f, 3.002f,-8,-.125f, 3.002f,8,-.125f,
      3.002f,-8,-.125f, 8,0,-.125f, 3.002f,8,-.125f,
      4.125005f,-8,-8, 4.125005f,8,-8, 4.125005f,0,8}}));
  auto box = f.assets.insert(encode_shape({"BOX", 2, {2.25f, 5, 1}}));
  f.init({{1, tank, one, .25f}, {2, box, one, 0}});
  auto pose = f.pose({1, 2}, {{0,0,0}, {0,0,2.75f}});
  f.service->prepare(f.step, {pose, pose, 1, {}});
  auto x = f.col<Vec3>({{1,0,.8f}}), v = f.col<Vec3>({{0,0,0}});
  auto d = f.buffer(nullptr, 1, 44), n = f.buffer(nullptr, 1, 12), u = f.buffer(nullptr, 1, 12);
  f.service->project(f.step, 1, 1, 1, x.pages[0], v.pages[0], d.pages[0], n.pages[0], u.pages[0]);
  auto offset = f.read<float>(d.pages[0]), normal = f.read<float>(n.pages[0]);
  f.run();
  if (slit) {
    // These two coplanar lips constrain opposite horizontal directions.
    CHECK(near(offset[0], 2) && near(offset[2], .075f));
    CHECK(near(std::abs(normal[1]), .6f) && near(normal[1], -offset[4]));
    return;
  }
  CHECK(near(offset[0], 2) && near(offset[2], .2f));
  CHECK(near(normal[0] + offset[3], -1) && near(normal[2] + offset[5], 1));
}
void deform(Device &device) {
  Fixture f(device);
  auto mesh = f.assets.insert(encode_shape({"MESH", 2, {0, 0, 0, 0, 6, 0, 0, 0, 6}}));
  f.init({{1, mesh, one, .1f}});
  auto p = f.pose({1}, {{-2, 0, 0}});
  std::vector<Deformation> samples{{1, .25f, f.col<Vec3>({{2, 0, 0}, {2, 6, 0}, {2, 0, 6}})},
                                   {1, 1, f.col<Vec3>({{0, 0, 0}, {0, 6, 0}, {0, 0, 6}})}};
  auto sweep = f.service->prepare(f.step, {p, p, 1, samples});
  auto steps = f.read<uint32_t>(sweep.subdivisions);
  auto required = f.read<uint32_t>(sweep.required);
  auto a = f.points(.125f, {{-.8f, 1, 1}});
  auto b = f.points(.625f, {{-1.2f, 1, 1}});
  f.run();
  CHECK(*steps == 8 && required[0] == 1);
  CHECK(near(*a.d, .15f) && near(a.v[0][0], 8) && near(a.n[0][0], 1));
  CHECK(near(*b.d, .15f) && near(b.v[0][0], -8.f / 3) && near(b.n[0][0], -1));
}
void distantOverlap(Device &device) {
  Fixture f(device);
  auto thin = f.assets.insert(encode_shape({"BOX", 2, {.005f, .02f, .02f}}));
  auto wide = f.assets.insert(encode_shape({"BOX", 2, {.171514064f, .02f, .02f}}));
  f.init({{1, thin, one, 0}, {2, wide, one, 0}}, {.01f, 16, 1024, 1024, 128, 24, 4});
  Vec3 x{478705.96875f, 0, 0};
  auto a = f.pose({1, 2}, {x, {478705.8125f, 0, 0}});
  f.service->prepare(f.step, {a, a, 1, {}});
  auto h = f.points(.5f, {x});
  f.run();
  CHECK(*h.id == 2 && near(*h.d, -.015264064f));
}
void hierarchy(Device &device) {
  Fixture f(device);
  auto box = f.assets.insert(encode_shape({"BOX", 2, {1, 1, 1}}));
  auto cylinder = f.assets.insert(encode_shape({"CYLINDER", 0, {1, 3}}));
  auto sphere = f.assets.insert(encode_shape({"SPHERE", 2, {.5f}}));
  f.init({{11, box, one, 0},
          {2, cylinder, one, 0},
          {5, sphere, one, 0},
          {8, sphere, one, 0},
          {7, box, one, 0}});
  auto a = f.pose({2, 5, 7, 11}, {{20, 0, 0}, {0, 0, 0}, {-20, 0, 0}, {-40, 0, 0}});
  auto b = a;
  b.pieces.columns["scale"] = f.col<Vec3>({one, one, {2, 1, 1}, one});
  b.knots = {2,
             {{"id", f.col<Id>({5, 5})},
              {"P", f.col<Vec3>({{0, 0, -6}, {0, 0, 3}})},
              {"frac", f.col<float>({.25f, .5f})},
              {"orient", f.col<Quat>({identity, identity})}}};
  auto sweep = f.service->prepare(f.step, {a, b, 1, {}});
  auto steps = f.read<uint32_t>(sweep.subdivisions);
  auto h = f.points(.375f, {{23.5f, 0, 0}, {0, 0, -.5f}, {-18, 0, 0}, {-40, 0, 0}});
  f.run();
  CHECK(*steps == 36);
  CHECK(h.id[0] == 2 && near(h.d[0], .5f) && near(h.n[0][0], 1));
  CHECK(h.id[1] == 5 && near(h.d[1], .5f) && near(h.v[1][2], 36));
  CHECK(h.id[2] == 7 && near(h.d[2], .625f) && near(h.v[2][0], 1));
  CHECK(h.id[3] == 11 && near(h.d[3], -1));
  Poses empty{};
  f.service->prepare(f.step, {empty, empty, 0, {}});
  auto miss = f.points(1, {{0, 0, 0}});
  f.run();
  CHECK(*miss.d == std::numeric_limits<float>::max() && !*miss.id && *miss.v == Vec3{} &&
        *miss.n == Vec3{});
}
void closed(Device &device) {
  Fixture f(device);
  auto hull = f.assets.insert(encode_shape({"CONVEX_HULL", 2, {0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 3}}));
  f.init({{1, hull, one, 0}, {2, hull, one, 0}});
  auto a = f.pose({1, 2}, {{0, 0, 0}, {5, 0, 0}});
  auto sweep = f.service->prepare(f.step, {a, a, 0, {}});
  auto required = f.read<uint32_t>(sweep.required);
  auto h = f.points(.5f, {{.1f, .3f, .5f}, {4.8f, .3f, .5f}});
  f.run();
  CHECK(required[0] == 1);
  CHECK(h.id[0] == 1 && near(h.d[0], -.1f) && near(h.n[0][0], -1) && h.v[0] == Vec3{});
  CHECK(h.id[1] == 2 && near(h.d[1], .2f));
  // Resize can flatten a hull onto a plane between two cell centres.
  auto flat = f.pose({1, 2}, {{.625f, 0, 0}, {5, 0, 0}});
  flat.pieces.columns["scale"] = f.col<Vec3>({{0,1,1}, one});
  f.service->prepare(f.step, {a, flat, 1, {}});
  auto sheet = f.faces(1);
  f.run();
  CHECK(sheet.first[face_slots + negative_face(0, cell(1,1,1))] == 1);
  CHECK(sheet.first[face_slots + negative_face(0, cell(1,3,3))] == 0);
}
void compound(Device &device) {
  Fixture f(device);
  auto box = f.assets.insert(encode_shape({"BOX", 2, {1, .5f, .5f}}));
  auto group = [&](Hash h, Vec3 p, Quat q, float margin) {
    Shape shape{"COMPOUND"};
    shape.children.push_back({h, p, q, one, margin});
    return f.assets.insert(encode_shape(shape));
  };
  auto nested = group(group(box, {2, 0, 0}, identity, .25f), {1, 0, 0}, {0, 0, .708f, .708f}, 0);
  auto tri = f.assets.insert(encode_shape({"MESH", 2, {0, 0, 0, 0, 5, 0, 0, 0, 5}}));
  auto padded = group(tri, {0, 0, 0}, identity, .25f);
  auto tetra = f.assets.insert(
      encode_shape({"MESH", 2, {0, 0, 0, 0, 10, 0,  10, 0,  0, 0,  0, 0, 10, 0,  0, 0, 0, 10,
                                0, 0, 0, 0, 0,  10, 0,  10, 0, 10, 0, 0, 0,  10, 0, 0, 0, 10}}));
  auto closedChild = group(tetra, {0, 0, 0}, identity, .25f);
  f.init({{1, nested, one, 0}, {2, padded, one, 0}, {3, closedChild, one, 0}});
  auto p = f.pose({1, 2, 3}, {{0, 0, 0}, {30, 0, 0}, {50, 0, 0}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto h = f.points(.5f, {{1, 3.5f, 0}, {20, 1, 1}, {51, 1, 1}});
  f.run();
  CHECK(near(*h.d, .25f) && near(h.n[0][1], 1));
  CHECK(h.id[1] == 2 && near(h.d[1], 9.75f));
  CHECK(h.id[2] == 3 && near(h.d[2], -1.25f));
}
void overflow(Device &device) {
  Fixture f(device);
  auto mesh = f.assets.insert(encode_shape({"MESH", 2, {0, 0, 0, 100, 0, 100, 0, 100, 100}}));
  f.init({{1, mesh, one, .01f}}, {.01f, 16, 1, 1, 1});
  auto p = f.pose({1}, {{0, 0, 0}});
  auto sweep = f.service->prepare(f.step, {p, p, 1, {}});
  auto required = f.read<uint32_t>(sweep.required);
  f.run();
  CHECK(required[0] == 1251u * 1251u * 1251u);
}
void strips(Device &device) {
  Fixture f(device);
  auto mesh = f.assets.insert(encode_shape(
      {"MESH", 2, {0, 0, 0, 100, 0, 0, 0, 0, 1e-7f, 0, 1e-6f, 0, 100, 1e-6f, 0, 0, 1e-6f, 1e-7f}}));
  f.init({{1, mesh, one, .01f}}, {1e-7f, 16, 1, 1, 1});
  auto p = f.pose({1}, {{0, 0, 0}});
  auto sweep = f.service->prepare(f.step, {p, p, 1, {}});
  auto required = f.read<uint32_t>(sweep.required);
  f.run();
  CHECK(required[0] == 2 * (1 + uint32_t(100. / double(1e-7f) / 8)));
}
void growth(Device &device) {
  // Force three pages and a partial tail without a production-size allocation.
  Array mac{"grid/mac", 9, 6912, STATE};
  mac.page_bytes = 4 * mac.stride;
  mac.initial = 1;
  world::Storage arena(device, {mac}, 0);
  auto previous = arena.views(0, 0), next = arena.views(0, 1);
  auto resident = estimate(device, {mac}, 0).device;
  auto old = next.at(mac.name).pages.front().buffer;
  try {
    arena.reserve(next, "grid", 9, resident, resident);
    CHECK(false);
  } catch (const Error& e) {
    CHECK(e.code == "world.device_budget" && e.bytes > resident);
  }
  CHECK(next.at(mac.name).pages.front().buffer == old);
  arena.reserve(next, "grid", 9, resident, device.limits().budget);
  auto& grown = next.at(mac.name);
  CHECK(grown.capacity == 9 && grown.pages.size() == 3 && grown.pages[2].bytes == mac.stride);
  CHECK(arena.views(0, 0).at(mac.name).pages.front().buffer == previous.at(mac.name).pages.front().buffer);
}
void silhouette(Device &device) {
  Fixture f(device);
  auto sphere = f.assets.insert(encode_shape({"SPHERE", 2, {.5f}}));
  f.init({{1, sphere, one, 0}});
  // Closest quadrature sample is .6 from the sphere axis. No dual edge hits.
  auto p = f.pose({1}, {{0, 2.025f, 3.125f}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto result = f.faces(.5f);
  f.run();
  auto index = face_slots + negative_face(0, cell(0, 3, 3));
  CHECK(result.first[index] == 0);
  p = f.pose({1}, {{0, 2.126f, 3.125f}});
  f.service->prepare(f.step, {p, p, 1, {}});
  auto grazing = f.faces(.5f);
  f.run();
  CHECK(grazing.first[index] == 1.f / 16);
}
}  // namespace
int main() {
  try {
    auto device = physika::gpu::open(nullptr);
    if (device->limits().bindings < physika::gpu::collider_bindings) return 77;
    std::cout << device->limits().device << std::endl;
    if (device->limits().bindings >= pressure::Solver::bindings_count) room(*device);
    returning(*device, 1);
    returning(*device, 1024);
    overlap(*device);
    releaseCorner(*device, false);
    releaseCorner(*device, true);
    deform(*device);
    hierarchy(*device);
    distantOverlap(*device);
    closed(*device);
    compound(*device);
    overflow(*device);
    emitter_reach(*device);
    emitter_bounds(*device);
    strips(*device);
    silhouette(*device);
    growth(*device);
  } catch (const physika::core::Error &e) {
    std::cerr << e.what() << " " << e.path << std::endl;
    return e.code == "gpu.absent" ? 77 : 1;
  }
}
