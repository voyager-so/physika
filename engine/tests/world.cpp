// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world/runtime.h"
#include "solvers/rigid/solver.h"
#include "solvers/dust/powder.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace physika::world;
#define require(ok) require_at((ok), __LINE__)
static void require_at(bool ok, int line) {
  if (!ok)
    throw std::runtime_error("World invariant failed at line " + std::to_string(line));
}
template <class F> static void refuses(const std::string &code, F f) {
  try {
    f();
  } catch (const Error &e) {
    if (e.code == code)
      return;
    throw;
  }
  throw std::runtime_error("Expected " + code);
}
static Intent scene(std::filesystem::path path = ".") {
  auto read = [&](const char *name) {
    std::ifstream file(path / name, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  vsim::Directory dir{path};
  return vsim::load(read("manifest.json"), read("scene.json"), [&](auto &b, void *p) { dir.read(b, p); });
}

static void graph() {
  Declaration a, b, c;
  a.owns.push_back({"a", {column("P", PUBLISHED)}});
  b.owns.push_back({"b", {column("P", PUBLISHED)}});
  c.owns.push_back({"c", {column("P", PUBLISHED)}});
  a.reads.push_back({"b", "P"});
  b.reads.push_back({"c", "P"});
  require(schedule({a, b, c}) == std::vector<size_t>({2, 1, 0}));
  refuses("world.writers", [&] { schedule({a, b, c, c}); });
  refuses("world.missing_input", [&] { schedule({a, b}); });
  c.reads.push_back({"a", "P"});
  try {
    schedule({a, b, c});
  } catch (const Error &e) {
    require(e.code == "world.cycle" && std::strstr(e.what(), "a -> b -> c -> a"));
    return;
  }
  throw std::runtime_error("Accepted a cycle");
}

static void admission() {
  World world({1, 0, 0, 0, 0});
  auto in = scene();
  in.initial.at("pieces").get<uint32_t>("rigid.order")[1] = 0;
  refuses("rigid.invalid", [&] { world.load(std::move(in)); });
  World small({1, 2, 65536, 0, 0});
  refuses("world.memory", [&] { small.load(scene()); });
  world.load(scene());
  refuses("world.tick", [&] { world.advance(3, {}); });
  refuses("world.generation", [&] { world.lease(1); });
  refuses("world.lease", [&] { world.release(1, 0); });
}

static void joint_inputs() {
  auto reject = [](const char *name, int width, int index, float value) {
    auto in = scene("../joints.vsim");
    in.initial.at("links").get<float>(name, width)[index] = value;
    World world({1, 0, 0, 0, 0});
    refuses("rigid.invalid", [&] { world.load(std::move(in)); });
  };
  auto extreme = scene("../joints.vsim");
  extreme.initial.at("links").get<float>("rigid.limit3", 4)[0] = -1.e12f;
  try {
    World world({1, 0, 0, 0, 0});
    world.load(std::move(extreme));
    throw std::runtime_error("Accepted out-of-range joint limit");
  } catch (const Error &e) {
    require(e.code == "rigid.invalid" && e.path == "rigid.limit3" && !e.target.empty());
    require(e.fix.find("1e9") != std::string::npos);
  }
  reject("frame_b_orient", 4, 3, 0);
  reject("distance_limits", 2, 0, -1);
  reject("distance_limits", 2, 1, .5f);
  reject("swing_limits", 2, 4, 3.2f);
  reject("twist_limits", 2, 4, .6f);
  reject("linear_target", 3, 18, INFINITY);
  reject("angular_target", 3, 18, NAN);

  // A 1 kg body moving outward at 2 m/s and sideways at 5 m/s.
  // The distance reaction uses the axis before position correction.
  auto in = scene("../joints.vsim");
  auto &links = in.initial.at("links");
  links.get<float>("break_force")[0] = 100;
  auto v = in.initial.at("pieces").get<float>("v", 3);
  v[0] = 2;
  v[1] = 5;
  World world({1, 1, 0, 0, 0});
  world.load(std::move(in));
  Callbacks cb;
  cb.sample = [](const Generation &g) {
    if (g.tick.k) {
      auto &events = g.tables.at("events");
      require(events.count() == 1);
      auto j = events.get<float>("linear_impulse", 3);
      // Material ordering puts the static support at events.b.
      require(*events.get<Id>("b") == g.tables.at("pieces").get<Id>("id")[1]);
      require(std::abs(j[0] - 2) < 1.e-5f && j[1] == 0 && j[2] == 0);
    }
    return true;
  };
  require(world.advance(1, cb));
}

static bool skipped(const Generation &g) {
  return std::any_of(g.warnings.begin(), g.warnings.end(), [](auto &w) {
    return w.find("Metal or Vulkan GPU") != std::string::npos;
  });
}

static Stream add_effects(Intent &in) {
  in.streams.assign({{"debris", "chips", "debris"}});
  auto chip_stream = in.streams.find({"debris", "chips", "debris"});
  in.records.push_back({"debris", "chips", "concrete", {"A"}, {{"amount", 1}}});
  in.records.push_back(
      {"smoke", "cloud", "concrete_dust", {"A"}, {{"amount", 1}, {"voxel", .1f}, {"turbulence", .68f}},
       {{"area", .18f}, {"life", 2.6f}, {"fall", .16f}}});
  in.grids.push_back({"dust.0", .1f, {{column("density", BOTH), FieldClass::fog}, {column("vel", BOTH), FieldClass::vector}}});
  return chip_stream;
}

// A weak seam fails under gravity but a parallel weld still holds the
// panel. Compare a compound column with an axis-locked wall panel, which
// uses separate constraints. Neither failure exposes a new surface.
static void held_seam(bool wall, bool separate_support = false, bool release = false) {
  auto in = scene();
  auto &pieces = in.initial.at("pieces");
  pieces.get<float>("P", 3)[5] -= 1;
  if (wall) pieces.get<uint32_t>("rigid.locks")[0] = 1;
  auto &links = in.initial.at("links");
  auto duplicate_last = [&](Table &table) {
    auto row = table.count();
    table.reserve(row + 1);
    table.resize(row + 1);
    for (size_t i = 0; i < table.schema().columns.size(); ++i) {
      auto n = table.schema().columns[i].stride();
      auto p = static_cast<char *>(table.data(i)) + row * n;
      std::memcpy(p, p - n, n);
    }
    table.get<Id>("id")[row]++;
    table.get<uint32_t>("rigid.order")[row] = row;
    in.schemas.at(table.schema().name).capacity = row + 1;
  };
  duplicate_last(links);
  for (auto &span : in.lineage)
    if (span.first == links.get<Id>("id")[0]) ++span.count;
  if (separate_support) {
    duplicate_last(pieces);
    pieces.get<float>("P", 3)[6] += 1;
    links.get<Id>("b")[1] = pieces.get<Id>("id")[2];
  }
  links.get<float>("area")[0] = .5f;
  links.get<float>("break_force")[0] = 0;
  if (release) in.substeps = 1;
  links.get<float>("break_force")[1] = release ? 5 : 1000;
  add_effects(in);
  World world({1, 1, 0, 0, 0});
  world.load(std::move(in));
  Callbacks cb;
  cb.sample = [release](const Generation &g) {
    auto broken = g.tables.at("links").get<int64_t>("broken");
    if (release && g.tick.k == 2) {
      require(broken[0] == 1 && broken[1] == 2);
      auto &events = g.tables.at("events");
      unsigned openings = 0;
      for (uint32_t i = 0; i < events.count(); ++i)
        if (events.get<Id>("link")[i] && events.get<uint8_t>("rigid.emit")[i]) ++openings;
      require(openings == 2);
      return true;
    }
    require(broken[0] == (g.tick.k ? 1 : -1) && broken[1] == -1);
    auto &events = g.tables.at("events");
    require(g.tick.k != 1 || events.count());
    for (uint32_t i = 0; i < events.count(); ++i)
      require(!events.get<uint8_t>("rigid.emit")[i]);
    require(!g.tables.at("debris").count());
    require(!g.grids.at("dust.0").values.count());
    return true;
  };
  require(world.advance(2, cb));
}

static std::vector<Hash> effects(bool preallocated, bool trails_only=false) {
  std::vector<Hash> hashes;
  auto in = scene();
  auto &pieces = in.initial.at("pieces");
  auto &links = in.initial.at("links");
  // Allocation order need not equal creation order.
  std::swap(pieces.get<uint32_t>("rigid.order")[0], pieces.get<uint32_t>("rigid.order")[1]);
  auto id = pieces.get<Id>("id")[0];
  *links.get<float>("break_force") = INFINITY;
  *links.get<uint32_t>("type") = uint32_t(Link::glue);
  *links.get<float>("area") = .5f;
  *in.initial.at("materials").get<float>("strength") = 18;
  auto chip_stream = add_effects(in);
  if (trails_only) in.records.back().profile.at("area")=0;
  if (preallocated) {
    in.schemas.at("debris").capacity = 64;
    in.grids.front().capacity = 128;
  }
  World world({1, 1, 0, 0, 0});
  world.load(std::move(in));
  Callbacks cb;
  int samples = 0;
  bool gas = true;
  cb.sample = [&](const Generation &g) {
    if (!g.tick.k) gas = !skipped(g);
    require(g.tick.k == samples++ && g.serial == uint64_t(samples));
    auto &links = g.tables.at("links");
    require(*links.get<float>("break_force") == 9);
    require(*links.get<int64_t>("broken") == (!g.tick.k ? -1 : 1));
    require(g.tables.at("pieces").get<Id>("id")[0] == id);
    require(g.births.size() == size_t(g.tick.k == 1));
    if (g.tick.k) {
      require(g.knot_h == 0 && g.tables.at("knots").count() == 1);
      require(*g.tables.at("knots").get<float>("frac") == .5f);
      auto &chips = g.tables.at("debris");
      require(chips.count() == 12 && *chips.get<int64_t>("rigid.first") == g.tick.k);
      for (uint32_t i = 0; i < chips.count(); ++i)
        require(chips.get<Id>("id")[i] == make_id(chip_stream, i));
      if (g.tick.k == 1) {
        auto &span = g.births.front();
        require(span.first == make_id(chip_stream, 0) && span.count == 12 &&
                span.parent == *links.get<Id>("id") && span.cause == Cause::break_emit);
      }
      auto &grid = g.grids.at("dust.0");
      for (auto table : {&chips, &grid.keys, &grid.values}) {
        size_t index = 0;
        for (auto &c : table->schema().columns)
          hashes.push_back(hash({table->data(index++), c.stride()*table->count()}));
      }
      // The passive unit cube stays centred at (0, 0, 2). Check every
      // fully interior voxel, leaving the cut cells at its surface alone.
      if (gas && !trails_only) {
        auto density = grid.values.get<float>("density");
        uint32_t interior = 0;
        for (uint32_t i = 0; i < grid.keys.count(); ++i) {
          auto key = grid.keys.get<int32_t>("keys", 3) + 3*i;
          for (int j = 0; j < 512; ++j) {
            if (std::abs(key[0]+j%8) > 3 || std::abs(key[1]+j/8%8) > 3 ||
                std::abs(key[2]+j/64-20) > 3) continue;
            ++interior;
            require(density[512*i+j] == 0);
          }
        }
        require(interior > 0);
      }
      if (trails_only && gas && g.tick.k==2) {
        auto density=grid.values.get<float>("density");
        require(grid.values.count() && std::any_of(density,density+grid.values.count(),
                                                    [](float x){return x>0;}));
      }
      if (!trails_only || g.tick.k==2)
        require((grid.keys.count() > 0) == gas && grid.values.count() == 512 * grid.keys.count());
      if (g.tick.k == 1) {
        auto &events = g.tables.at("events");
        require(events.count() && *events.get<Id>("link") == *links.get<Id>("id"));
      }
    }
    return true;
  };
  require(world.advance(2, cb) && samples == 3);
  return hashes;
}

static void retries() {
  struct Producer : Module {
    int attempts = 0;
    Declaration declare(const Intent &, const WorldInfo &) const override { return {}; }
    void init(Context &) override {}
    StepResult step(Context &ctx, const Tick &) override {
      auto &out = ctx.next;
      auto &t = out.tables.at("b");
      require(!t.count() && out.warnings.size() == 1 && out.births.empty());
      out.warnings.push_back("producer");
      out.births.emplace_back();
      t.resize(1);
      if (++attempts == 1)
        return {StepResult::refine, {}};
      require(ctx.subdivisions == 16);
      if (t.capacity() < 4) {
        Demand demand;
        demand.rows["b"] = 4;
        return {StepResult::overflow, demand};
      }
      t.resize(4);
      return {};
    }
    void checkpoint(Checkpoint &, Context *) override {}
  };
  auto in = scene();
  WorldInfo info{};
  Ledger ledger;
  Tables inputs;
  HostField field;
  Read read;
  Declaration d;
  d.owns.push_back({"b", {column("P", PUBLISHED)}, 3});
  for (uint64_t budget : {47, 48, 72}) {
    Generation out{};
    out.warnings.push_back("upstream");
    out.tables.try_emplace("b", d.owns.front());
    Context ctx{in,     info,  ledger, nullptr, out,
                inputs, field, read,   budget,  [](Table &t, uint32_t n) { t.reserve(n); },
                {}};
    // A previous trajectory is freed, replaced and reconciled again on
    // publication. A repeated reconciliation must never charge twice.
    ctx.charged = 16;
    ctx.account(0);
    require(ctx.remaining == budget + 16);
    refuses("world.memory", [&] { ctx.account(budget + 17); });
    ctx.account(16);
    ctx.account(16);
    require(ctx.remaining == budget);
    ctx.charged = 0;
    ctx.subdivisions = 8; // sampled plan overrides the manifest default
    Producer p;
    if (budget < 48) {
      refuses("world.memory", [&] { execute(p, d, ctx); });
      continue;
    }
    execute(p, d, ctx);
    require(ctx.subdivisions == 8);
    require(p.attempts == 3 && out.tables.at("b").capacity() == (budget == 48 ? 4u : 6u));
    require(out.births.size() == 1 && out.warnings.size() == 2);
  }
}

// The fixed-break fixture has cubes and identity local rotations. Run it in
// both host frames, including the off-origin anchor, without solver swizzles.
static void twins(bool coupled) {
  std::vector<float> reference, axes;
  std::vector<Id> identities;
  std::vector<LineageSpan> lineage;
  std::map<std::pair<int64_t, Key>, float> density;
  std::map<int64_t, double> total;
  for (Up up : {Up::Z, Up::Y}) {
    auto in = scene();
    Frame to_host{Up::Z, up}, from_host{up, Up::Z};
    in.up = up;
    in.gravity = to_host.vector(in.gravity);
    auto rotate = [&](Table &table, const char *name) {
      auto p = table.get<float>(name, 3);
      for (uint32_t i = 0; i < table.count(); ++i, p += 3) {
        auto v = to_host.vector({p[0], p[1], p[2]});
        std::copy(v.begin(), v.end(), p);
      }
    };
    // The source fixture overlaps two cubes exactly. Separate them to avoid
    // an arbitrary contact normal when the weld breaks.
    in.initial.at("pieces").get<float>("P", 3)[5] += 2;
    // A rupture at the exact cube centre has six equally near escape faces.
    // Place the joint in the gap so the plume starts in free air.
    in.initial.at("links").get<float>("frame_b_P", 3)[2] -= 1;
    in.initial.at("links").get<float>("frame_a_P", 3)[2] += 1;
    in.initial.at("links").get<float>("rigid.anchor_P", 3)[2] += 1;
    rotate(in.initial.at("pieces"), "P");
    auto &links = in.initial.at("links");
    for (auto key : {"rigid.anchor_P", "frame_a_P", "frame_b_P"})
      rotate(links, key);
    add_effects(in);
    const float voxel = in.grids.front().h;
    if (!coupled) {
      in.records.pop_back();
      in.grids.clear();
    }
    auto births = in.lineage;
    World world({up == Up::Z ? 1u : 4u, 1, 0, 0, 0});
    world.load(std::move(in));
    bool gas = true;
    std::vector<float> motion, orientation, tolerance;
    std::vector<Id> ids;
    Callbacks cb;
    cb.sample = [&](const Generation &g) {
      auto &pieces = g.tables.at("pieces");
      require(*g.tables.at("links").get<int64_t>("broken") == (g.tick.k ? 1 : -1));
      births.insert(births.end(), g.births.begin(), g.births.end());
      // Reflection does not preserve the 8-cell sparse support at the
      // outer pressure boundary. After feedback, bound the difference in
      // one tick of surface travel to 0.1% of a voxel on these unit cubes.
      bool loaded = gas && coupled && g.tick.k>=2;
      float travel = .001f*voxel;
      for (uint32_t i = 0; i < pieces.count(); ++i) {
        ids.push_back(pieces.get<Id>("id")[i]);
        for (auto key : {"P", "v", "w"}) {
          auto p = pieces.get<float>(key, 3) + i * 3;
          auto v = from_host.vector({p[0], p[1], p[2]});
          motion.insert(motion.end(), v.begin(), v.end());
          tolerance.insert(tolerance.end(),3,!loaded ? 1e-6f :
                           key[0]=='P' ? travel : travel/g.tick.dt.seconds());
        }
        auto q = pieces.get<float>("orient", 4) + i * 4;
        auto r = from_host.rotation({q[0], q[1], q[2], q[3]});
        motion.insert(motion.end(), r.begin(), r.end());
        tolerance.insert(tolerance.end(),4,loaded ? travel : 1e-6f);
      }
      auto &chips = g.tables.at("debris");
      if (!g.tick.k) gas = coupled && !skipped(g);
      else require(chips.count() && (!coupled || (g.grids.at("dust.0").keys.count() > 0) == gas));
      for (uint32_t i = 0; i < chips.count(); ++i) {
        auto e = chips.get<float>("rigid.euler", 3) + 3*i;
        float a = std::cos(e[0]), b = std::sin(e[0]), c = std::cos(e[1]), d = std::sin(e[1]);
        float h = std::cos(e[2]), j = std::sin(e[2]);
        auto axis = from_host.vector({h*c, j*c, -d});
        auto thin = from_host.vector({h*d*a + j*b, j*d*a - h*b, c*a});
        orientation.insert(orientation.end(), axis.begin(), axis.end());
        orientation.insert(orientation.end(), thin.begin(), thin.end());
        auto p = chips.get<float>("P", 3) + 3*i;
        auto v = from_host.vector({p[0], p[1], p[2]});
        motion.insert(motion.end(), v.begin(), v.end());
        tolerance.insert(tolerance.end(),3,1e-6f);
      }
      if (!coupled) return true;
      auto &grid = g.grids.at("dust.0");
      auto values = grid.values.get<float>("density");
      for (uint32_t i = 0; i < grid.keys.count(); ++i) {
        auto p = grid.keys.get<int32_t>("keys",3) + 3*i;
        for (int j = 0; j < 512; ++j) {
          auto key = from_host.voxel({p[0]+j%8, p[1]+(j/8)%8, p[2]+j/64});
          if (up == Up::Z) total[g.tick.k] += values[512*i+j];
          density[{g.tick.k, key}] += (up == Up::Z ? 1 : -1) * values[512*i+j];
        }
      }
      return true;
    };
    require(world.advance(2, cb) && ids.size() == 6 && !births.empty());
    if (up == Up::Z) {
      reference = motion;
      axes = orientation;
      identities = ids;
      lineage = births;
    } else {
      require(reference.size() == motion.size());
      // Keep the local optical-depth check at emission. Turbulent transport
      // amplifies roundoff from changing axis order, so also bound the total
      // density error and the fraction redistributed across cells per tick.
      std::map<int64_t, double> drift, distance;
      for (auto &[cell, delta] : density) {
        auto tick = cell.first;
        if (tick <= 1) require(std::abs(delta) * voxel < 1.e-4f);
        drift[tick] += delta;
        distance[tick] += std::abs(delta);
      }
      for (auto [tick, error] : drift) {
        require(std::abs(error) <= total[tick] * 1.e-4);
        require(distance[tick] <= total[tick] * .02);
      }
      require(ids == identities && births.size() == lineage.size());
      require(!std::memcmp(births.data(), lineage.data(), births.size() * sizeof(LineageSpan)));
      for (size_t i = 0; i < motion.size(); ++i)
        require(std::abs(motion[i] - reference[i]) <= tolerance.at(i));
      require(orientation.size() == axes.size());
      for (size_t i = 0; i < axes.size(); ++i)
        require(std::abs(orientation[i] - axes[i]) <= 1e-5f);
    }
  }
}

// Fire along +X. A wide screen intercepts all rays to the offset box.
static void blast() {
  using namespace physika;
  enum class Motion { stationary, approach, retreat, rotating, closing_screen, opening_screen };
  auto shot = [](bool screen, float distance, float strength, bool welded=false,
                 float samples=16, Motion movement=Motion::stationary) {
    RigidSetup setup{};
    uint32_t rows[]{0,1,2};
    float zero[9]{};
    setup.rows=rows;
    setup.v=setup.w=zero;
    setup.settings.substeps=1;
    setup.settings.iterations=10;
    setup.settings.dt=.01f;
    setup.settings.time_scale=1;
    setup.settings.f1=2;
    auto box = [&](float x,float y,float width,bool active) {
      PieceSetup b{};
      b.id=setup.bodies.size()+1;
      b.active=active;
      b.mass=2;
      b.mask=1;
      b.xf={{x,y,0},{0,0,0,1},{1,1,1}};
      b.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.1f,width,width}});
      setup.bodies.push_back(std::move(b));
    };
    box(0,0,.1f,welded);
    box(movement==Motion::retreat ? distance+6 : distance,.35f,.5f,true);
    if (screen) box(1,movement==Motion::opening_screen ? 12 : 0,1,welded);
    if (welded) {
      LinkSetup weld{};
      weld.type="FIXED";
      weld.b=2;
      weld.nocoll=weld.enabled=weld.independent_limits=1;
      weld.xf.q[3]=1;
      setup.joints.push_back(weld);
    }
    rigid::Solver solver(std::move(setup),1);
    solver.begin_frame(0);
    dust::XYZ j{},m{};
    float intercepted=0;
    rigid::Solver::Front wave{0,{},strength,1,0,{}};
    auto prior=solver.blast_poses();
    if (movement==Motion::rotating) prior[1].rotation={0,0,.70710678f,.70710678f};
    if (movement==Motion::approach) prior[1].center[0]+=6;
    if (movement==Motion::retreat) prior[1].center[0]-=6;
    if (movement==Motion::closing_screen) prior[2].center[1]=12;
    if (movement==Motion::opening_screen) prior[2].center[1]=0;
    solver.blast(wave,prior,0,distance+1,[&](size_t piece,float d,dust::XYZ impulse,dust::XYZ moment) {
      require(piece!=0);
      if (piece==2) intercepted+=impulse[0];
      if (piece!=1) return;
      require(d>=distance-(movement==Motion::rotating ? .51f : .101f));
      for (int k=0;k<3;++k) {
        j[k]+=impulse[k];
        m[k]+=moment[k];
      }
    },samples);
    if (screen && movement==Motion::stationary) require(intercepted>0);
    if (movement==Motion::rotating) require(std::abs(j[1])>.1f);
    solver.pressure(1,{},{},0,0,j,m);
    auto motion=solver.motion(1,-1);
    for (int k=0;k<3;++k) require(std::abs(2*motion.v[k]-j[k])<1.e-5f);
    if ((screen && movement==Motion::stationary) || !strength || movement==Motion::retreat) {
      require(motion.v==dust::XYZ{} && motion.w==dust::XYZ{});
    } else {
      require(j[0]>0);
      if (distance<=4 && movement==Motion::stationary) require(m[2]>0 && motion.w[2]>0);
      require(std::abs(motion.w[2]*2*(.25f+.01f)/3-m[2])<1.e-4f);
    }
    return j[0];
  };
  require(shot(false,2,100)>shot(false,4,100));
  require(shot(true,2,100)==0);
  require(shot(true,2,100,true)==0);
  require(shot(false,2,0)==0);
  require(shot(false,2,100,false,16,Motion::rotating)>0);
  require(shot(false,2,100,false,16,Motion::approach)>0);
  require(shot(false,2,100,false,16,Motion::retreat)==0);
  // Both shields are clear at interception. Testing only at launch
  // or only at the end of the interval fails one of the two shots.
  require(shot(true,2,100,false,16,Motion::opening_screen)>0);
  require(shot(true,2,100,false,16,Motion::closing_screen)>0);
  // A distant square subtends less than one of the former global rays.
  // Normal incidence approaches projected area / (4 pi r^2).
  double previous=1;
  for (float n:{4.f,16.f,64.f}) {
    float j=shot(false,100,10000,false,n);
    std::cout << "blast_Ns " << n << " " << j << std::endl;
    double error=std::abs(j*4*3.141592653589793-1);
    require(error<previous);
    previous=error;
  }
  require(previous<.02);
  // An enclosing rod spends the whole front before angular refinement.
  for (bool compound:{false,true}) {
    RigidSetup setup{};
    uint32_t rows[]={0,1};
    float zero[6]{};
    setup.rows=rows;
    setup.v=setup.w=zero;
    setup.settings.substeps=setup.settings.iterations=setup.settings.f1=1;
    setup.settings.dt=.01f;
    setup.settings.time_scale=1;
    for (unsigned i=0;i<2;++i) {
      PieceSetup b{};
      b.id=i+1;
      b.mass=1;
      b.mask=1;
      b.xf={{0,0,0},{0,0,0,1},{1,1,1}};
      b.shape=std::make_shared<CollisionShape>(CollisionShape{"BOX",{.001f,.001f,1}});
      if (compound && i==1) {
        b.children=std::make_unique<std::vector<PieceSetup>>();
        for (float z:{0.f,3.f}) {
          PieceSetup child{};
          child.xf=b.xf;
          child.xf.p[2]=z;
          child.shape=b.shape;
          b.children->push_back(std::move(child));
        }
        b.shape=std::make_shared<CollisionShape>(CollisionShape{"COMPOUND",{}});
      }
      setup.bodies.push_back(std::move(b));
    }
    rigid::Solver solver(std::move(setup),1);
    solver.begin_frame(0);
    rigid::Solver::Front trapped{0,{},1,1,0,{}};
    require(!solver.blast(trapped,solver.blast_poses(),0,.25,
                          [](auto...){ require(false); },16,4096,8192));
  }
}

int main() {
  blast();
  using physika::dust::emission_step;
  require(emission_step(.95f,false,4)==3);
  require(emission_step(1.f,false,4)==3);
  require(emission_step(.24f,false,4)==0);
  for (int n:{1,3,10,37}) for (int k=1;k<n;++k) {
    float knot=float(k)/n;
    require(emission_step(knot,false,n)==k);
    require(emission_step(knot,true,n)==k-1);
    float hit=physika::dust::impact_time(float(k-1)/n,knot,std::nextafter(1.f,0.f));
    require(emission_step(hit,false,n)==k-1);
    require(emission_step(std::nextafter(knot,0.f),false,n)==k-1);
  }
  auto masonry = physika::dust::powder(0);
  require(masonry.mass(0,0)==0);
  require(masonry.mass(2,0)==2*masonry.mass(1,0));
  require(masonry.mass(0,2000)==2*masonry.mass(0,1000));
  require(masonry.mass(1,1000)==masonry.mass(1,0)+masonry.mass(0,1000));
  for (auto id : {1,2}) {
    auto light = physika::dust::powder(id);
    require(light.mass(1,0)*10 < masonry.mass(1,0));
    require(light.mass(0,1000)*10 < masonry.mass(0,1000));
  }
  retries();
  twins(false);
  twins(true);
  graph();
  admission();
  joint_inputs();
  held_seam(false);
  held_seam(true);
  held_seam(true, true);
  held_seam(true, false, true);
  require(effects(false) == effects(true));
  effects(false,true);
  std::cout << "PASS world\n";
}
