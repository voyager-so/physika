// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world/runtime.h"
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
static Intent scene() {
  auto read = [](const char *name) {
    std::ifstream file(name, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  vsim::Directory dir{"."};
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

static Stream add_effects(Intent &in) {
  in.streams.assign({{"debris", "chips", "debris"}});
  auto chip_stream = in.streams.find({"debris", "chips", "debris"});
  in.records.push_back({"debris", "chips", "concrete", {"A"}, {{"amount", 1}}});
  in.records.push_back(
      {"smoke", "cloud", "concrete_dust", {"A"}, {{"amount", 1}, {"voxel", .1f}, {"turbulence", .68f}}});
  in.grids.push_back({"dust.0", .1f, {{column("density", PUBLISHED), FieldClass::fog}}});
  return chip_stream;
}

static std::vector<Hash> effects(bool preallocated) {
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
  if (preallocated) {
    in.schemas.at("debris").capacity = 64;
    in.grids.front().capacity = 128;
  }
  World world({1, 1, 0, 0, 0});
  world.load(std::move(in));
  Callbacks cb;
  int samples = 0;
  cb.sample = [&](const Generation &g) {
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
      require(grid.keys.count() > 0 && grid.values.count() == 512 * grid.keys.count());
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
static void twins() {
  std::vector<float> reference, axes;
  std::vector<Id> identities;
  std::vector<LineageSpan> lineage;
  std::map<std::pair<int64_t, Key>, float> density;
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
    auto births = in.lineage;
    World world({up == Up::Z ? 1u : 4u, 1, 0, 0, 0});
    world.load(std::move(in));
    std::vector<float> motion, orientation;
    std::vector<Id> ids;
    Callbacks cb;
    cb.sample = [&](const Generation &g) {
      auto &pieces = g.tables.at("pieces");
      require(*g.tables.at("links").get<int64_t>("broken") == (g.tick.k ? 1 : -1));
      births.insert(births.end(), g.births.begin(), g.births.end());
      for (uint32_t i = 0; i < pieces.count(); ++i) {
        ids.push_back(pieces.get<Id>("id")[i]);
        for (auto key : {"P", "v", "w"}) {
          auto p = pieces.get<float>(key, 3) + i * 3;
          auto v = from_host.vector({p[0], p[1], p[2]});
          motion.insert(motion.end(), v.begin(), v.end());
        }
        auto q = pieces.get<float>("orient", 4) + i * 4;
        auto r = from_host.rotation({q[0], q[1], q[2], q[3]});
        motion.insert(motion.end(), r.begin(), r.end());
      }
      auto &chips = g.tables.at("debris");
      if (g.tick.k) require(chips.count() && g.grids.at("dust.0").keys.count());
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
      }
      auto &grid = g.grids.at("dust.0");
      auto values = grid.values.get<float>("density");
      for (uint32_t i = 0; i < grid.keys.count(); ++i) {
        auto p = grid.keys.get<int32_t>("keys",3) + 3*i;
        for (int j = 0; j < 512; ++j) {
          auto key = from_host.voxel({p[0]+j%8, p[1]+(j/8)%8, p[2]+j/64});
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
      for (auto &entry : density)
        require(std::abs(entry.second) < 1.e-4f);
      require(ids == identities && births.size() == lineage.size());
      require(!std::memcmp(births.data(), lineage.data(), births.size() * sizeof(LineageSpan)));
      for (size_t i = 0; i < motion.size(); ++i)
        require(std::abs(motion[i] - reference[i]) <= 1e-6f);
      require(orientation.size() == axes.size());
      for (size_t i = 0; i < axes.size(); ++i)
        require(std::abs(orientation[i] - axes[i]) <= 1e-5f);
    }
  }
}

int main() {
  retries();
  twins();
  graph();
  admission();
  require(effects(false) == effects(true));
  std::cout << "PASS world\n";
}
