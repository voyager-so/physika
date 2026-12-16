// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/effects.h"
#include "runtime.h"
#include "solvers/debris/population.h"
#include "solvers/dust/cloud.h"
#include "solvers/rigid/solver.h"
#include <chrono>
#include <numeric>
#include <sstream>
#include <unordered_map>

namespace physika::world {
namespace {
void check(bool valid, std::string_view path) {
  if (!valid)
    throw Error("rigid.invalid", "Invalid rigid input: " + std::string(path),
                "Check the rigid schema and values.", std::string(path));
}
uint32_t count(size_t n) {
  check(n <= UINT32_MAX, "row count");
  return static_cast<uint32_t>(n);
}
struct Order {
  std::vector<uint32_t> rows;
  std::vector<Id> ids;
  std::vector<uint32_t> by_id;
  void load(const Table &t) {
    auto order = t.get<uint32_t>("rigid.order");
    auto id = t.get<Id>("id");
    rows.resize(t.count(), absent);
    by_id.reserve(t.count());
    for (uint32_t r = 0; r < t.count(); ++r)
      if (order[r] != absent) {
        auto i = order[r];
        check(i < t.count() && rows[i] == absent && stream(id[r]), "rigid.order");
        rows[i] = r;
        by_id.push_back(i);
      }
    rows.resize(by_id.size());
    ids.reserve(rows.size());
    for (auto r : rows) {
      check(r != absent, "non-dense rigid.order");
      ids.push_back(id[r]);
    }
    auto less = [&](auto a, auto b) { return ids[a] < ids[b]; };
    if (!std::is_sorted(by_id.begin(), by_id.end(), less))
      std::sort(by_id.begin(), by_id.end(), less);
    for (size_t i = 1; i < by_id.size(); ++i)
      check(less(by_id[i - 1], by_id[i]), "duplicate id");
  }
  uint32_t find(Id id) const {
    auto it = std::lower_bound(by_id.begin(), by_id.end(), id, [&](auto i, Id key) { return ids[i] < key; });
    return it == by_id.end() || ids[*it] != id ? absent : *it;
  }
  uint32_t index(Id id) const {
    auto i = find(id);
    check(i != absent, "unknown or inactive target");
    return i;
  }
};
template <class A> void copy3(A &a, const float *p) { std::copy_n(p, 3, std::begin(a)); }
Xform transform(const float *p, const float *q, const float *s = nullptr) {
  Xform x{};
  copy3(x.p, p);
  std::copy_n(q, 4, x.q);
  float norm = 0;
  for (float v : x.q)
    norm += v * v;
  check(norm >= .99f && norm <= 1.01f, "orient");
  for (int j = 0; j < 3; ++j) {
    x.s[j] = s ? s[j] : 1;
    check(std::abs(x.p[j]) <= coordinate_limit && x.s[j] >= 0 && x.s[j] <= coordinate_limit, "transform");
  }
  return x;
}
void validate_dimensions(const CollisionShape &shape, const float *scale) {
  bool hull = shape.kind == "CONVEX_HULL";
  if (hull || shape.kind == "MESH") {
    size_t offset = hull ? 1 : 0;
    for (size_t i = offset; i < shape.data.size(); ++i) {
      auto v = shape.data[i];
      check(std::abs(v) <= coordinate_limit && std::abs(v * scale[(i - offset) % 3]) <= coordinate_limit,
            "collision vertex out of range");
    }
    return;
  }
  for (int k = 0; k < 3; ++k) {
    check(scale[k] > 0, "collision scale");
    if (shape.data.empty())
      continue;
    size_t axis = shape.kind == "BOX" ? k : (shape.kind != "SPHERE" && uint32_t(k) == shape.axis);
    float extent = shape.data.at(axis) * scale[k];
    check(extent > 0 && extent <= coordinate_limit, "collision dimensions");
  }
}
void validate_sample(const Table &t) {
  auto ordered = [&](auto *id) {
    for (uint32_t r = 1; r < t.count(); ++r)
      check(id[r - 1] < id[r], "duplicate or unordered track target");
  };
  if (t.schema().name == "rigid.field")
    ordered(t.get<uint32_t>("index"));
  else if (t.schema().name != "rigid.world")
    ordered(t.get<Id>("id"));
  size_t i = 0;
  for (auto &c : t.schema().columns) {
    if (c.type == Type::f32 && c.name != "break_force") {
      auto values = static_cast<const float *>(t.data(i));
      for (size_t j = 0; j < size_t(t.count()) * c.lanes; ++j)
        check(std::isfinite(values[j]), c.name);
    }
    ++i;
  }
}
using Shapes = std::map<Hash, std::shared_ptr<const CollisionShape>>;
void collision(PieceSetup &b, const Assets &assets, Hash hash, std::set<Hash> &path, Shapes &shapes) {
  check(path.size() < 64, "compound depth");
  if (auto it = shapes.find(hash); it != shapes.end()) {
    b.shape = it->second;
    check(b.shape->kind != "EMPTY" || !b.active, "active empty collision");
    validate_dimensions(*b.shape, b.xf.s);
    return;
  }
  check(path.insert(hash).second, "compound cycle");
  auto shape = decode_shape(assets.at(hash));
  check(shape.kind != "EMPTY" || !b.active, "active empty collision");
  if (shape.kind == "MESH" && shape.mean_square != std::array<double, 3>{-1, -1, -1})
    for (auto v : shape.mean_square)
      check(v >= 0 && v <= double(coordinate_limit) * coordinate_limit, "mesh moments");
  auto &d = shape.data;
  if (shape.kind == "CONVEX_HULL") {
    check(d.size() >= 3 && d.size() / 3 <= 16777216, "hull size");
    d.insert(d.begin(), float(d.size() / 3));
  } else if (shape.kind == "MESH")
    check(!d.empty(), "mesh size");
  else if (shape.kind == "COMPOUND")
    check(!shape.children.empty(), "empty compound");
  else
    for (auto v : d)
      check(v > 0 && v <= coordinate_limit, "collision dimensions");
  b.shape = std::make_shared<CollisionShape>(
      CollisionShape{shape.kind, std::move(d), shape.mean_square, shape.axis});
  validate_dimensions(*b.shape, b.xf.s);
  if (shape.children.empty())
    shapes.emplace(hash, b.shape);
  else
    b.children = std::make_unique<std::vector<PieceSetup>>();
  for (auto &c : shape.children) {
    auto &child = b.children->emplace_back();
    child.id = b.id;
    child.active = b.active;
    child.xf = transform(c.P.data(), c.orient.data(), c.scale.data());
    check(c.margin >= 0 && c.margin <= coordinate_limit, "child margin");
    child.margin = c.margin;
    child.use_margin = 1;
    collision(child, assets, c.shape, path, shapes);
  }
  path.erase(hash);
}
struct Rigid final : Module {
  Order pieces, links;
  std::vector<uint32_t> tracked, sorted;
  std::vector<float> forces;
  std::map<int, std::vector<std::pair<uint32_t, float>>> force_samples;

  std::unique_ptr<rigid::Solver> solver;
  std::map<size_t, std::string> field_types;
  size_t recorded = 0, chips = 0;
  int threads = 0;
  bool needs_host = false;
  bool host_sampled() const override { return needs_host; }

  Declaration declare(const Intent &in, const WorldInfo &) const override {
    Declaration d;
    d.resumable = true;
    check(in.clock.last() < INT32_MAX && in.substeps && in.substeps <= 32767 && in.iterations &&
              in.iterations <= 32767,
          "world");
    for (auto name :
         {"objects", "materials", "pieces", "links", "events", "event_sites", "knots"}) {
      auto it = in.schemas.find(name);
      check(it != in.schemas.end(), name);
      TableDecl t{name, {}};
      for (auto &c : it->second.columns)
        if (c.roles)
          t.columns.push_back(c);
      if (t.name == "events") {
        Table schema(t);
        schema.get<uint8_t>("rigid.emit");
        schema.get<float>("rigid.source_v", 3);
      }
      auto src = in.initial.find(name);
      if (d.owns.size() < 4)
        check(src != in.initial.end(), name);
      else
        check(src == in.initial.end() || src->second.count() == 0, "authored output table");
      if (src != in.initial.end())
        t.capacity = src->second.count();
      d.owns.push_back(std::move(t));
    }

    if (in.initial.count("impact.sources")) {
      for (auto name : {"impact.births", "impact.vertices", "impact.faces", "impact.poses"}) {
        auto &t = in.schemas.at(name);
        check(!in.initial.count(name), name);
        d.owns.push_back({name,t.columns});
      }
    }
    auto n = in.initial.at("pieces").count();
    check(n && n < (1u << 23), "piece count");
    d.demand.host = rigid::scratch_bytes + uint64_t(n) * 2048 + in.initial.at("links").count() * 1024ull;
    for (auto &tr : in.tracks) {
      check(tr.tick >= 0 && tr.tick <= in.clock.last() && tr.frac == (tr.tick ? 1.f : 0.f), tr.table);
      if (tr.table == "rigid.pose" || tr.table == "rigid.field" || tr.table == "rigid.deform")
        continue;
      check(tr.table == "rigid.world" || tr.table == "rigid.material" || tr.table == "rigid.resize" ||
                tr.table == "rigid.joint",
            tr.table);
      d.demand.host += uint64_t(tr.count) * (tr.table == "rigid.joint" ? 1024 : 128);
    }
    d.demand.disk = uint64_t(n) * 28 * (in.clock.last() + 1);
    return d;
  }
  void bodies(const Intent &, RigidSetup &);
  void joints(const Table &, std::vector<LinkSetup> &, Changes *change = nullptr);
  void sources(const Intent &, Settings &);
  void structural(Context &, RigidSetup &);
  void poses(Context &, RigidSetup *);
  Changes inputs(Context &);
  void fields(const Table &, const Assets &, Changes &);
  std::map<uint32_t, size_t> deformable;
  struct ShardRef { Id id; size_t source; };
  std::vector<ShardRef> shards;
  std::map<Id, size_t> sources_by_shard;
  size_t emitter(Id id) const {
    auto it = sources_by_shard.find(id);
    return it == sources_by_shard.end() ? pieces.index(id) : it->second;
  }
  Id endpoint(size_t index) const {
    return index < pieces.ids.size() ? pieces.ids[index] : shard_id(index);
  }
  Id shard_id(size_t index) const { return shards.at(index - pieces.ids.size()).id; }
  void publish_shards(Context &);
  struct ShardKnot {
    physika::Frame poses;
    size_t live;
    std::vector<debris::ColliderMotion> velocities;
  };
  std::vector<ShardKnot> paths;
  uint64_t path_bytes = 0;
  void sample_shards(uint64_t limit) {
    // Include departing shards and vector growth before allocating a knot.
    auto rows = solver->live_shards() + (paths.empty() ? 0 : paths.back().live);
    path_bytes += 2 * (sizeof(ShardKnot) + rows * (sizeof(physika::Frame::value_type) +
                                                  sizeof(debris::ColliderMotion)));
    if (retained() > limit)
      throw Error("world.memory", "Shard paths exceed host budget", "Increase the host budget.");
    auto &path = paths.emplace_back();
    path.poses = solver->shards();
    // Keep the departing body's velocity for its final sweep. Shard
    // indices increase monotonically, so new children follow the survivors.
    path.live = path.poses.size();
    if (paths.size() > 1) {
      auto &previous = paths[paths.size()-2];
      size_t cursor = 0;
      for (size_t j = 0; j < previous.live; ++j) {
        auto id = previous.poses[j].body;
        if (cursor < path.live && path.poses[cursor].body == id) ++cursor;
        else path.poses.push_back({id, solver->motion(id, -1).pose});
      }
    }
    for (auto &sample : path.poses) {
      auto m = solver->motion(sample.body, -1);
      path.velocities.push_back({{m.pose[0],m.pose[1],m.pose[2]}, m.v, m.w});
    }
  }
  void publish(Context &);
  void motion(Table &, uint32_t offset, float frac, int tick = -1);
  RigidSetup setup;
  void admit(const Intent &) override;
  void init(Context &) override;
  StepResult step(Context &, const Tick &) override;
  uint64_t retained() const override { return solver ? solver->shard_bytes() + path_bytes : 0; }
  int tick = 0;
  void checkpoint(Checkpoint &io, Context *restore) override {
    io(chips);
    io(shards);
    if (restore) for (auto &s : shards) sources_by_shard.emplace(s.id, s.source);
    if (restore) tick = int(restore->next.tick.k);
    size_t cursor = 0;
    solver->checkpoint(io, tick, [&](int k) {
      auto &ctx = *restore;
      auto available = std::min(ctx.remaining, io.headroom());
      auto tables = streamed_inputs(ctx.intent, cursor, k, ctx.read, available);
      Context history{ctx.intent, ctx.info, ctx.ledger, nullptr, ctx.next, tables, ctx.host_field,
                      ctx.read, available, ctx.grow, ctx.grow_grid};
      poses(history, nullptr);
      solver->sample_inputs(k, inputs(history));
    });
  }
  std::string diagnostics() const override;
};

void Rigid::bodies(const Intent &in, RigidSetup &scene) {
  auto &t = in.initial.at("pieces");
  pieces.load(t);
  check(!pieces.rows.empty(), "no active pieces");
  auto &mat = in.initial.at("materials");
  auto chip = mat.get<uint32_t>("chip");
  auto p = t.get<float>("P", 3), q = t.get<float>("orient", 4), scale = t.get<float>("scale", 3);
  auto velocity = t.get<float>("v", 3), spin_rate = t.get<float>("w", 3);
  auto proto = t.get<uint32_t>("proto"), material = t.get<uint32_t>("material");
  auto mass = t.get<float>("mass"), friction = t.get<float>("rigid.friction"),
       rest = t.get<float>("rigid.restitution");
  auto linear = t.get<float>("rigid.linear_damping"), angular = t.get<float>("rigid.angular_damping");
  auto sleep = t.get<float>("rigid.linear_sleep"), spin = t.get<float>("rigid.angular_sleep");
  auto margin = t.get<float>("rigid.margin");
  auto parent = t.get<Id>("rigid.parent");
  auto mask = t.get<uint32_t>("rigid.mask"), locks = t.get<uint32_t>("rigid.locks");
  auto active = t.get<uint8_t>("rigid.active"), mode = t.get<uint8_t>("rigid.mode"),
       dynamic = t.get<uint8_t>("rigid.dynamic");
  auto deact = t.get<uint8_t>("rigid.sleep"), start = t.get<uint8_t>("rigid.start_asleep"),
       use = t.get<uint8_t>("rigid.use_margin");
  scene.bodies.reserve(pieces.rows.size());
  std::set<Hash> path;
  Shapes shapes;
  for (auto r : pieces.rows) {
    auto i = count(scene.bodies.size());
    auto &b = scene.bodies.emplace_back();
    check(proto[r] < in.prototypes.size() && material[r] < mat.count() && chip[material[r]] < 3,
          "piece reference");
    check(active[r] <= 1 && dynamic[r] <= 1 && deact[r] <= 1 && start[r] <= 1 && use[r] <= 1 &&
              std::isfinite(sleep[r]) && std::isfinite(spin[r]),
          "piece flags and sleep");
    check(mode[r] <= 2 && locks[r] < 64 && mass[r] >= 1e-12f && mass[r] <= coordinate_limit &&
              friction[r] >= 0 && std::isfinite(friction[r]) && rest[r] >= 0 && rest[r] <= 1 &&
              linear[r] >= 0 && linear[r] <= 1 && angular[r] >= 0 && angular[r] <= 1 && margin[r] >= 0 &&
              margin[r] <= coordinate_limit && sleep[r] >= 0 && spin[r] >= 0,
          "piece properties");
    auto v = velocity + 3 * r, w = spin_rate + 3 * r;
    for (int k = 0; k < 3; ++k) {
      check(std::abs(v[k]) <= coordinate_limit && std::abs(w[k]) <= coordinate_limit, "initial velocity");
      if (v[k] != 0 || w[k] != 0)
        b.sampled = true;
    }
    b.id = pieces.ids[i];
    b.active = active[r];
    b.mass = mass[r];
    b.friction = friction[r];
    b.restitution = rest[r];
    b.lin_damp = linear[r];
    b.ang_damp = angular[r];
    b.linear_sleep = sleep[r];
    b.angular_sleep = spin[r];
    b.kinematic = mode[r];
    b.deact = deact[r];
    b.start_deact = start[r];
    b.use_margin = use[r];
    b.has_dynamic_sample = dynamic[r];
    b.mask = mask[r];
    b.locks = locks[r];
    b.margin = margin[r];
    b.chip_material = chip[material[r]];
    b.xf = transform(p + 3 * r, q + 4 * r, scale + 3 * r);
    if (parent[r])
      b.parent = pieces.index(parent[r]);
    if (b.kinematic)
      tracked.push_back(i);
    if (b.recorded())
      ++recorded;
    if (!in.records.empty() && (b.kinematic || b.recorded()))
      sorted.push_back(i);
    collision(b, in.assets, in.prototypes[proto[r]].collision, path, shapes);
    if (!active[r] && b.shape->kind == "MESH")
      deformable.emplace(i, b.shape->data.size());
  }
  auto cmp = [&](auto a, auto b) { return pieces.ids[a] < pieces.ids[b]; };
  std::sort(sorted.begin(), sorted.end(), cmp);
  std::sort(tracked.begin(), tracked.end(), cmp);
}

void Rigid::joints(const Table &t, std::vector<LinkSetup> &out, Changes *change) {
  static const std::array<const char *, 10> types{"FIXED",   "POINT",          "HINGE", "SLIDER", "PISTON",
                                                  "GENERIC", "GENERIC_SPRING", "MOTOR", "FIXED",  "POINT"};
  if (!change) {
    links.load(t);
    out.resize(links.rows.size());
  }
  auto enabled = t.get<uint8_t>("rigid.enabled"), nocoll = t.get<uint8_t>("rigid.nocoll");
  auto force = t.get<float>("break_force");
  auto motors = t.get<uint8_t>("rigid.motor_enabled", 2);
  auto velocity = t.get<float>("rigid.motor_velocity", 2), impulse = t.get<float>("rigid.motor_impulse", 2);
  std::array<const float *, 6> limits;
  for (int k = 0; k < 6; ++k)
    limits[k] = t.get<float>("rigid.limit" + std::to_string(k), 4);
  auto id = t.get<Id>("id");
  auto a = change ? nullptr : t.get<Id>("a"), b = change ? nullptr : t.get<Id>("b");
  auto type = change ? nullptr : t.get<uint32_t>("type");
  auto anchor = change ? nullptr : t.get<float>("rigid.anchor_P", 3);
  auto rotation = change ? nullptr : t.get<float>("rigid.anchor_orient", 4);
  for (uint32_t n = 0; n < (change ? t.count() : links.rows.size()); ++n) {
    auto r = change ? n : links.rows[n];
    auto i = change ? links.index(id[r]) : n;
    auto &c = change ? change->joints.emplace(i, out[i]).first->second : out[i];
    if (!change) {
      c.a = pieces.index(a[r]);
      c.b = pieces.index(b[r]);
      check(c.a != c.b && type[r] < types.size(), "link endpoints/type");
      check(setup.bodies[c.a].recorded() || setup.bodies[c.b].recorded(),
            "constraint needs a dynamic endpoint");
      c.type = types[type[r]];
      c.xf = transform(anchor + 3 * r, rotation + 4 * r);
    }
    check(force[r] >= 0 && enabled[r] <= 1 && nocoll[r] <= 1, "constraint settings");
    c.enabled = enabled[r];
    c.nocoll = nocoll[r];
    if (!c.material_strength) {
      c.breaking = std::isfinite(force[r]);
      c.force = force[r];
    }
    for (int k = 0; k < 6; ++k) {
      auto f = limits[k] + 4 * r;
      check(std::abs(f[0]) <= coordinate_limit && std::abs(f[1]) <= coordinate_limit && f[2] >= 0 &&
                f[2] <= coordinate_limit && f[3] >= 0 && f[3] <= coordinate_limit,
            "invalid constraint limits or spring");
      c.axes[k] = {f[0], f[1], f[2], f[3]};
    }
    for (int k = 0; k < 2; ++k) {
      auto j = 2 * r + k;
      check(motors[j] <= 1 && std::abs(velocity[j]) <= coordinate_limit && impulse[j] >= 0 &&
                impulse[j] <= coordinate_limit,
            "invalid motor");
      c.motors[k] = {motors[j], velocity[j], impulse[j]};
    }
  }
}

void Rigid::sources(const Intent &in, Settings &s) {
  if (in.records.empty()) {
    check(in.grids.empty(), "unexpected grid");
    return;
  }
  std::unordered_map<Id, const Object *> objects;
  for (auto &o : in.objects)
    objects.emplace(o.id, &o);
  for (auto &rec : in.records) {
    std::string material = rec.material;
    if (material.size() > 5 && material.substr(material.size() - 5) == "_dust")
      material.resize(material.size() - 5);
    for (auto &c : material)
      if (c >= 'a' && c <= 'z')
        c -= 32;
    auto amount = rec.parameters.at("amount");
    Sources *sources;
    if (rec.kind == "debris") {
      auto &d = s.chips.emplace_back();
      d.amount = amount;
      d.stream = in.streams.find({"debris", rec.name, "debris"});
      d.material = effects::debris_material(material);
      check(d.material >= 0 && effects::debris_amount(amount), "debris");
      s.debris = std::max(s.debris, amount);
      sources = &d;
    } else {
      check(rec.kind == "smoke", "intent kind");
      auto &d = s.dust.emplace_back();
      d.amount = amount;
      d.voxel = rec.parameters.at("voxel");
      d.turbulence = rec.parameters.at("turbulence");
      d.material = material;
      check(effects::smoke_amount(amount) && effects::smoke_voxel(d.voxel) &&
                effects::smoke_turbulence(d.turbulence) && effects::smoke_material(material) >= 0,
            "smoke");
      sources = &d;
    }
    auto name = rec.kind + ":" + rec.name;
    auto digest = hash({name.data(), name.size()});
    for (unsigned j = 0; j < 8; ++j)
      sources->random_key |= uint64_t(digest[j]) << (8*j);
    std::set<std::string> keys(rec.targets.begin(), rec.targets.end());
    for (auto &o : in.objects) {
      auto index = pieces.find(o.piece);
      if (index == absent)
        continue;
      size_t depth = 0;
      for (auto id = o.id; id;) {
        check(++depth <= objects.size() && objects.count(id), "object ancestry");
        auto &ancestor = *objects.at(id);
        if (keys.count(ancestor.key)) {
          sources->ids.insert(index);
          break;
        }
        id = ancestor.parent;
      }
    }
    check(!sources->ids.empty(), "empty effect targets");
  }
  check(s.dust.size() == in.grids.size(), "smoke grid count");
  for (size_t i = 0; i < s.dust.size(); ++i) {
    auto name = "dust." + std::to_string(i);
    auto grid = std::find_if(in.grids.begin(), in.grids.end(), [&](auto &g) { return g.name == name; });
    check(grid != in.grids.end() && grid->h == s.dust[i].voxel && grid->fields.size() == 1 &&
              grid->fields[0].kind == FieldClass::fog && grid->fields[0].column.name == "density" &&
              grid->fields[0].column.roles == PUBLISHED,
          "smoke grid");
  }
}

void Rigid::structural(Context &ctx, RigidSetup &scene) {
  auto &in = ctx.intent;
  auto &s = scene.settings;
  s.seed = in.seed;
  s.f1 = int(in.clock.last());
  s.iterations = in.iterations;
  s.substeps = in.substeps;
  copy3(s.gravity, in.gravity.data());
  // Only span boundaries and explicit world samples can change the step.
  int k = 1;
  for (auto &span : in.clock.spans()) {
    if (k > 1)
      scene.changes[k];
    k += int(span.ticks);
  }
  for (auto &tr : in.tracks) {
    if (tr.table == "rigid.pose" || tr.table == "rigid.deform")
      continue;
    auto t = vsim::sample(tr, in.schemas.at(tr.table), ctx.read, ctx.remaining);
    validate_sample(t);
    auto &c = scene.changes[int(tr.tick)];
    if (tr.table == "rigid.world") {
      check(t.count() == 1, "world sample");
      copy3(c.gravity, t.get<float>("gravity", 3));
      c.substeps = *t.get<uint32_t>("substeps");
      c.iterations = *t.get<uint32_t>("iterations");
      check(c.substeps > 0 && c.substeps <= 32767 && c.iterations > 0 && c.iterations <= 32767,
            "world sample");
    } else if (tr.table == "rigid.joint") {
      joints(t, scene.joints, &c);
      for (auto &[i, j] : c.joints)
        force_samples[int(tr.tick)].emplace_back(i, j.force);
    } else if (tr.table == "rigid.field") {
      Changes sample;
      fields(t, in.assets, sample);
      for (auto &[index, field] : sample.fields) {
        scene.has_fields |= field.contributes();
        needs_host |= field.host_sampled() && field.contributes();
      }
    } else
      for (uint32_t r = 0; r < t.count(); ++r) {
        auto i = pieces.index(t.get<Id>("id")[r]);
        if (tr.table == "rigid.resize") {
          copy3(c.sizes[i], t.get<float>("scale", 3) + 3 * r);
          auto &kind = scene.bodies[i].shape->kind;
          validate_dimensions(*scene.bodies[i].shape, c.sizes[i].data());
          bool flat = kind == "CONVEX_HULL" || kind == "MESH";
          for (auto v : c.sizes[i])
            check((flat ? v >= 0 : v > 0) && v <= coordinate_limit && kind != "COMPOUND", "resize");
        } else {
          auto &m = c.materials[i];
          m = {t.get<float>("mass")[r], t.get<float>("rigid.friction")[r],
               t.get<float>("rigid.restitution")[r], t.get<float>("rigid.linear_damping")[r],
               t.get<float>("rigid.angular_damping")[r]};
          check(m.mass >= 1e-12f && m.mass <= coordinate_limit && m.friction >= 0 && m.restitution >= 0 &&
                    m.restitution <= 1 && m.linear >= 0 && m.linear <= 1 && m.angular >= 0 && m.angular <= 1,
                "material sample");
        }
      }
  }
  if (auto it = scene.changes.find(0); it != scene.changes.end()) {
    auto &c = it->second;
    if (c.substeps) {
      copy3(s.gravity, c.gravity);
      s.substeps = c.substeps;
      s.iterations = c.iterations;
    }
    for (auto &[i, m] : c.materials) {
      auto &b = scene.bodies[i];
      b.mass = m.mass;
      b.lin_damp = m.linear;
      b.ang_damp = m.angular;
      b.friction = m.friction;
      b.restitution = m.restitution;
    }
    for (auto &[i, scale] : c.sizes)
      std::copy_n(scale.data(), 3, scene.bodies[i].xf.s);
    for (auto &[i, j] : c.joints)
      scene.joints[i] = j;
    scene.changes.erase(it);
  }
  auto initial = in.clock.at(s.f1 ? 1 : 0).dt;
  s.time_scale = initial.seconds();
  s.dt = initial.seconds(s.substeps);
  auto validate_time = [](const Settings &settings, const Rational &duration) {
    auto dt = settings.dt;
    check(duration.str() == "0" || (dt > 0 && std::isfinite(dt) && std::isfinite(1.f / dt)),
          "invalid time scale");
    for (float g : settings.gravity)
      check(std::abs(g) <= coordinate_limit && std::isfinite(g * dt), "gravity and time step out of range");
  };
  validate_time(s, initial);
  Settings current = s;
  for (auto &[tick, c] : scene.changes) {
    if (!c.substeps)
      copy3(c.gravity, current.gravity);
    auto dt = in.clock.at(tick).dt;
    c.time_scale = dt.seconds();
    c.dt = dt.seconds(c.substeps ? c.substeps : current.substeps);
    c.apply_world(current);
    validate_time(current, dt);
  }
}

void Rigid::poses(Context &ctx, RigidSetup *scene) {
  auto it = ctx.inputs.find("rigid.pose");
  if (it == ctx.inputs.end()) {
    check(tracked.empty(), "missing pose sample");
    return;
  }
  auto &t = it->second;
  check(t.count() == tracked.size(), "pose count");
  auto id = t.get<Id>("id");
  auto mode = t.get<uint8_t>("mode");
  auto p = t.get<float>("P", 3), q = t.get<float>("orient", 4), s = t.get<float>("scale", 3);
  auto rp = t.get<float>("relative_P", 3), rq = t.get<float>("relative_orient", 4),
       rs = t.get<float>("relative_scale", 3);
  for (uint32_t r = 0; r < t.count(); ++r) {
    auto i = tracked[r];
    check(pieces.ids[i] == id[r] && mode[r] <= 2, "pose target");
    auto xf = transform(p + 3 * r, q + 4 * r, s + 3 * r);
    auto rel = transform(rp + 3 * r, rq + 4 * r, rs + 3 * r);
    if (scene) {
      auto &b = scene->bodies[i];
      float dot = 0, u = 0, v = 0;
      for (int d = 0; d < 4; ++d) {
        dot += xf.q[d] * b.xf.q[d];
        u += xf.q[d] * xf.q[d];
        v += b.xf.q[d] * b.xf.q[d];
      }
      check(std::equal(xf.p, xf.p + 3, b.xf.p) && std::abs(dot) >= .99999f * std::sqrt(u * v),
            "initial track pose differs from piece");
      check(b.accepts_mode(mode[r]), "invalid Animated flag");
      b.samples = std::make_unique<PieceSetup::Track>();
      b.samples->track.fill(xf);
      b.samples->animated.fill(mode[r]);
      b.samples->relative.fill(rel);
    } else
      solver->sample_pose(i, xf, rel, mode[r]);
  }
}
Hash hash_at(const Table &t, const char *name, uint32_t r) {
  Hash h;
  std::memcpy(h.data(), t.get<uint32_t>(name, 4) + 4 * r, 16);
  return h;
}
void Rigid::fields(const Table &t, const Assets &assets, Changes &changes) {
  static const std::array<const char *, 13> types{"NONE",     "FORCE",   "WIND",      "VORTEX",     "MAGNET",
                                                  "HARMONIC", "CHARGE",  "LENNARDJ",  "TURBULENCE", "DRAG",
                                                  "GUIDE",    "TEXTURE", "FLUID_FLOW"};
  static const std::array<const char *, 11> shapes{
      "POINT",          "LINE",    "PLANE", "POINTS", "PARTICLE_POINT", "PARTICLE_LINE",
      "PARTICLE_PLANE", "SURFACE", "CURVE", "EDGES",  "CURVE_EDGES"};
  static const std::array<const char *, 3> falloffs{"SPHERE", "TUBE", "CONE"};
  for (uint32_t r = 0; r < t.count(); ++r) {
    auto index = t.get<uint32_t>("index")[r];
    auto &f = changes.fields[index];
    auto owner = t.get<Id>("owner")[r];
    f.owner = owner ? pieces.index(owner) : absent;
    check(t.get<uint32_t>("type")[r] < types.size() && t.get<uint32_t>("shape")[r] < shapes.size() &&
              t.get<uint32_t>("falloff")[r] < falloffs.size(),
          "field type");
    f.type = types.at(t.get<uint32_t>("type")[r]);
    f.shape = shapes.at(t.get<uint32_t>("shape")[r]);
    f.falloff = falloffs.at(t.get<uint32_t>("falloff")[r]);
    f.side = t.get<int32_t>("side")[r];
    f.inverse_square = t.get<uint8_t>("inverse_square")[r];
    f.global = t.get<uint8_t>("global")[r];
    f.project = t.get<uint8_t>("project")[r];
    f.seed = t.get<uint32_t>("seed")[r];
    auto value = [&](auto name) { return t.get<float>(name)[r]; };
    f.fps = value("fps");
    f.weight = value("weight");
    f.strength = value("strength");
    f.damping = value("damping");
    f.flow = value("flow");
    f.size = value("size");
    f.noise = value("noise");
    copy3(f.origin, t.get<float>("origin", 3) + 3 * r);
    copy3(f.axis, t.get<float>("axis", 3) + 3 * r);
    auto range = [&](auto name) {
      auto v = t.get<float>(name, 3) + 3 * r;
      return Field::Range{v[0], v[1], v[2]};
    };
    f.distance = range("distance");
    f.radial = range("radial");
    auto h = hash_at(t, "payload", r);
    check(f.side >= -1 && f.side <= 1 && f.global <= 1 && f.inverse_square <= 1 &&
              t.get<uint8_t>("project")[r] <= 1 && (f.type != "TURBULENCE" || h != Hash{}),
          "invalid field shape or payload");
    if (h != Hash{}) {
      auto bytes = assets.at(h);
      auto p = static_cast<const std::byte *>(bytes.data);
      if (f.type == "TURBULENCE") {
        check(bytes.size >= 256, "permutation");
        std::memcpy(f.permutation.data(), p, 256);
        p += 256;
        bytes.size -= 256;
      }
      check(!bytes.size || (f.stride() && bytes.size % (12 * f.stride()) == 0), "field geometry");
      f.geometry = {p, bytes.size / 12};
      for (size_t i = 0; i < f.geometry.size(); ++i)
        for (float x : f.geometry[i])
          check(std::isfinite(x), "field vertex");
    }
    if (!f.contributes())
      f.type = "NONE";
    check(f.type == "NONE" || f.fps >= 1, "field rate");
  }
}

Changes Rigid::inputs(Context &ctx) {
  Changes changes;
  for (auto &[name, t] : ctx.inputs)
    validate_sample(t);
  auto &assets = ctx.intent.assets;
  if (auto it = ctx.inputs.find("rigid.deform"); it != ctx.inputs.end()) {
    auto &t = it->second;
    for (uint32_t r = 0; r < t.count(); ++r) {
      auto i = pieces.index(t.get<Id>("id")[r]);
      auto shape = decode_shape(assets.at(hash_at(t, "shape", r)));
      check(shape.kind == "MESH" && deformable.count(i) && shape.data.size() == deformable.at(i), "deform");
      changes.meshes[i] = {shape.kind, std::move(shape.data), shape.mean_square};
    }
  }
  if (auto it = ctx.inputs.find("rigid.field"); it != ctx.inputs.end()) {
    fields(it->second, assets, changes);
    for (auto &[index, f] : changes.fields)
      field_types[index] = f.type;
  }
  return changes;
}

void Rigid::motion(Table &t, uint32_t offset, float frac, int tick) {
  auto p = t.get<float>("P", 3), q = t.get<float>("orient", 4);
  auto v = t.get<float>("v", 3), w = t.get<float>("w", 3);
  bool knot = frac > 0;
  auto id = t.get<Id>("id");
  auto fractions = knot ? t.get<float>("frac") : nullptr;
  auto scale = knot ? nullptr : t.get<float>("scale", 3);
  auto mass = knot ? nullptr : t.get<float>("mass");
  auto flags = knot ? nullptr : t.get<uint32_t>("flags");
  auto turn = knot ? nullptr : t.get<float>("turn", 4);
  auto n = knot ? sorted.size() : pieces.ids.size();
  for (size_t j = 0; j < n; ++j) {
    auto i = knot ? sorted[j] : j;
    auto row = knot ? j * (solver->settings().substeps - 1) + offset : pieces.rows[i];
    auto m = solver->motion(i, tick);
    std::copy_n(m.pose.data(), 3, p + 3 * row);
    std::copy_n(m.pose.data() + 3, 4, q + 4 * row);
    std::copy_n(m.v.data(), 3, v + 3 * row);
    std::copy_n(m.w.data(), 3, w + 3 * row);
    if (knot) {
      id[row] = pieces.ids[i];
      fractions[row] = frac;
    } else {
      mass[row] = m.mass;
      std::copy_n(m.scale.data(), 3, scale + 3 * row);
      flags[row] = m.alive ? alive | (m.asleep ? asleep : 0) | (m.kinematic ? kinematic : 0) : 0;
      std::fill_n(turn + 4 * row, 3, 0.f);
      turn[4 * row + 3] = 1;
    }
  }
}

void density(Grid &grid, const dust::Tiles &tiles) {
  std::vector<const dust::Tiles::value_type *> ordered;
  ordered.reserve(tiles.size());
  for (auto &tile : tiles)
    ordered.push_back(&tile);
  std::sort(ordered.begin(), ordered.end(), [](auto a, auto b) {
    auto &x = a->first, &y = b->first;
    return std::tie(x[2], x[1], x[0]) < std::tie(y[2], y[1], y[0]);
  });
  auto n = count(ordered.size());
  grid.resize(n);
  auto key = grid.keys.get<int32_t>("keys", 3);
  auto out = grid.values.get<float>("density");
  for (auto tile : ordered) {
    key = std::copy_n(tile->first.data(), 3, key);
    for (int z = 0; z < 8; ++z)
      for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
          out[cell(x, y, z)] = tile->second[64 * x + 8 * y + z];
    out += 512;
  }
  grid.rebuild();
}

void Rigid::publish_shards(Context &ctx) {
  auto &g = ctx.next;
  auto births = solver->births();
  auto poses = solver->shards();
  auto table = [&](const char *name, size_t n) -> Table & {
    auto &t = g.tables.at(name);
    ctx.grow(t,count(n));
    t.resize(count(n));
    return t;
  };
  size_t nv = 0, nf = 0;
  for (auto &b : births) {
    nv += b.solid->xyz.size()/3;
    nf += b.solid->source.size();
  }
  auto &t = table("impact.births",births.size());
  auto &v = table("impact.vertices",nv);
  auto &f = table("impact.faces",nf);
  auto &p = table("impact.poses",poses.size());
  size_t vi = 0, fi = 0;
  std::map<Stream,uint64_t> next;
  for (size_t i = 0; i < births.size(); ++i) {
    auto &b = births[i];
    auto &s = *b.solid;
    auto root = pieces.ids.at(b.root);
    auto parent = b.parent == b.root ? root : shard_id(b.parent);
    auto stream_id = stream(root);
    auto &seq = next.try_emplace(stream_id,ctx.ledger.next(stream_id)).first->second;
    check(b.index == pieces.ids.size() + shards.size(), "shard order");
    auto id = make_id(stream_id,seq++);
    g.births.push_back({id,1,Cause::fracture,parent,ctx.ledger.lookup(root).root,g.tick.k});
    shards.push_back({id,b.root});
    sources_by_shard.emplace(id, b.root);
    t.get<Id>("id")[i] = id;
    t.get<Id>("parent")[i] = parent;
    t.get<float>("mass")[i] = b.mass;
    t.get<uint32_t>("points")[i] = count(s.xyz.size()/3);
    t.get<uint32_t>("faces")[i] = count(s.source.size());
    std::copy(s.xyz.begin(),s.xyz.end(),v.get<float>("P",3)+3*vi);
    std::copy(s.triangles.begin(),s.triangles.end(),f.get<uint32_t>("vertices",3)+3*fi);
    std::copy(s.source.begin(),s.source.end(),f.get<int32_t>("source")+fi);
    vi += s.xyz.size()/3;
    fi += s.source.size();
  }
  for (size_t i = 0; i < poses.size(); ++i) {
    auto &sample = poses[i];
    p.get<Id>("id")[i] = shard_id(sample.body);
    std::copy_n(sample.transform.data(),3,p.get<float>("P",3)+3*i);
    std::copy_n(sample.transform.data()+3,4,p.get<float>("orient",4)+4*i);
  }
}

void Rigid::publish(Context &ctx) {
  if (ctx.next.tables.count("impact.births")) publish_shards(ctx);
  auto &g = ctx.next;
  int k = int(g.tick.k);
  this->tick = k;
  auto &s = solver->settings();
  // A slot retains static columns across uses. Only link break state and
  // sampled forces need carrying forward, all active motion is overwritten.
  if (ctx.previous)
    for (auto name : {"objects", "materials", "pieces", "links"}) {
      auto &dst = g.tables.at(name);
      const auto &src = ctx.previous->tables.at(name);
      bool first_use = dst.count() == 0;
      if (!first_use && dst.schema().name != "links")
        continue;
      dst.resize(src.count());
      size_t i = 0;
      for (auto &c : dst.schema().columns) {
        if (!first_use && c.name != "broken" && c.name != "break_force") {
          ++i;
          continue;
        }
        auto j = src.index(c.name);
        check(src.schema().columns[j].stride() == c.stride(), name);
        if (src.count())
          std::memcpy(dst.data(i), src.data(j), c.stride() * src.count());
        ++i;
      }
    }
  auto &link = g.tables.at("links");
  auto broken = link.get<int64_t>("broken");
  auto force = link.get<float>("break_force");
  if (!k)
    for (size_t i = 0; i < forces.size(); ++i)
      force[links.rows[i]] = forces[i];
  if (auto it = force_samples.find(k); it != force_samples.end())
    for (auto [i, f] : it->second)
      force[links.rows[i]] = f;
  motion(g.tables.at("pieces"), 0, 0, k);
  if (k == s.f1) {
    if (!solver->stats().capped_velocity.ids.empty())
      g.warnings.emplace_back("A body reached Jolt's linear or angular speed limit");
    if (!solver->stats().fast_kinematic.ids.empty())
      g.warnings.emplace_back("A fast Animated body can miss collisions between substeps");
  }
  auto events = solver->take_dust();
  // Extra reporting events never participate in emission order or consume random draws.
  for (auto &e : solver->reports()) {
    e.emit = false;
    events.push_back(std::move(e));
  }
  dust::prepare(events, [&](const dust::Event &e) {
    return std::make_tuple(e.link == size_t(-1) ? UINT64_MAX : links.ids.at(e.link),
                           endpoint(e.a), endpoint(e.b));
  });
  auto &t = g.tables.at("events"), &sites = g.tables.at("event_sites");
  size_t n = 0;
  for (auto &e : events)
    n += e.rim.size();
  ctx.grow(t, count(events.size()));
  t.resize(count(events.size()));
  ctx.grow(sites, count(n));
  sites.resize(count(n));
  auto site_p = sites.get<float>("P", 3), area = sites.get<float>("area");
  auto kind = t.get<uint32_t>("kind"), start = t.get<uint32_t>("site_first"),
       size = t.get<uint32_t>("site_count");
  auto tick = t.get<int64_t>("tick");
  auto a = t.get<Id>("a"), b = t.get<Id>("b"), which = t.get<Id>("link");
  auto pos = t.get<float>("P", 3), normal = t.get<float>("N", 3), v = t.get<float>("v", 3);
  auto impulse = t.get<float>("impulse"), frac = t.get<float>("frac");
  auto speed = t.get<float>("rigid.speed"), yield = t.get<float>("rigid.yield"),
       closing = t.get<float>("rigid.closing");
  auto mat = t.get<uint32_t>("material");
  auto emit = t.get<uint8_t>("rigid.emit");
  auto velocity = t.get<float>("rigid.source_v", 3);
  uint32_t cursor = 0;
  for (size_t i = 0; i < events.size(); ++i) {
    auto &e = events[i];
    bool fracture = e.link != size_t(-1);
    if (fracture)
      broken[links.rows.at(e.link)] = k;
    which[i] = fracture ? links.ids.at(e.link) : 0;
    kind[i] = uint32_t(fracture || e.closing < 0 ? Event::fracture_break : Event::impact);
    a[i] = endpoint(e.a);
    b[i] = endpoint(e.b);
    tick[i] = k;
    frac[i] = e.birth;
    impulse[i] = e.impulse;
    speed[i] = e.speed;
    yield[i] = e.yield;
    closing[i] = e.closing;
    mat[i] = e.material;
    emit[i] = e.emit;
    std::copy_n(e.velocity.data(), 3, velocity + 3*i);
    std::copy_n(e.position.data(), 3, pos + 3 * i);
    std::copy_n(e.normal.data(), 3, normal + 3 * i);
    std::copy_n(e.relative.data(), 3, v + 3 * i);
    start[i] = cursor;
    size[i] = count(e.rim.size());
    for (auto &point : e.rim) {
      std::copy_n(point.data(), 3, site_p + 3 * cursor);
      area[cursor++] = 0;
    }
  }
}

void Rigid::admit(const Intent &in) {
  bodies(in, setup);
  if (in.initial.count("impact.sources")) {
    auto &t = in.initial.at("impact.sources");
    auto &points = in.initial.at("impact.points");
    auto &triangles = in.initial.at("impact.triangles");
    auto xyz = points.get<float>("P",3);
    auto indices = triangles.get<uint32_t>("vertices",3);
    size_t v = 0, f = 0;
    for (uint32_t r = 0; r < t.count(); ++r) {
      auto &b = setup.bodies.at(pieces.index(t.get<Id>("id")[r]));
      check(!b.impact, "duplicate impact source");
      auto &s = b.impact = std::make_shared<fracture::Solid>();
      s->minimum = t.get<float>("minimum")[r];
      s->stress = t.get<float>("stress")[r];
      s->toughness = t.get<float>("work")[r];
      s->seed = t.get<uint32_t>("seed")[r];
      size_t nv = t.get<uint32_t>("points")[r], nf = t.get<uint32_t>("faces")[r];
      check(nv && nf && v+nv <= points.count() && f+nf <= triangles.count(), "impact ranges");
      s->xyz.assign(xyz+3*v,xyz+3*(v+nv));
      s->triangles.assign(indices+3*f,indices+3*(f+nf));
      fracture::validate(s);
      v += nv;
      f += nf;
    }
    check(v == points.count() && f == triangles.count(), "impact geometry");
  }
  auto &link = in.initial.at("links");
  joints(link, setup.joints);
  auto &materials = in.initial.at("materials");
  auto strength = materials.get<float>("strength");
  auto area = link.get<float>("area");
  auto material = link.get<uint32_t>("material");
  auto type = link.get<uint32_t>("type");
  for (size_t i = 0; i < links.rows.size(); ++i) {
    auto r = links.rows[i];
    check(material[r] < materials.count() && area[r] >= 0 && std::isfinite(area[r]), "link material or area");
    auto &joint = setup.joints[i];
    if (type[r] == uint32_t(Link::glue) && area[r] > 0 && strength[material[r]] > 0) {
      joint.material_strength = true;
      joint.force = area[r] * strength[material[r]];
      check(std::isfinite(joint.force), "glue strength");
      joint.breaking = true;
    }
    forces.push_back(joint.force);
  }
  sources(in, setup.settings);
}
void Rigid::init(Context &ctx) {
  structural(ctx, setup);
  poses(ctx, &setup);
  auto initial = inputs(ctx);
  for (auto &[i, mesh] : initial.meshes)
    setup.bodies[i].shape = std::make_shared<CollisionShape>(std::move(mesh));
  threads = ctx.info.threads;

  // Keep the reverse id map only for streamed changes that still need it.
  if (ctx.intent.records.empty() && deformable.empty() && !setup.has_fields &&
      std::none_of(ctx.intent.tracks.begin(), ctx.intent.tracks.end(),
                   [](auto &t) { return t.table == "rigid.field"; }))
    decltype(pieces.by_id){}.swap(pieces.by_id);
  decltype(links.by_id){}.swap(links.by_id);
  auto &initial_pieces = ctx.next.tables.at("pieces");
  setup.rows = pieces.rows.data();
  setup.v = initial_pieces.get<float>("v", 3);
  setup.w = initial_pieces.get<float>("w", 3);
  solver = std::make_unique<rigid::Solver>(std::move(setup), threads);
  solver->sample_inputs(0, std::move(initial));
  ctx.subdivisions = solver->settings().substeps;
  publish(ctx);
}
StepResult Rigid::step(Context &ctx, const Tick &tick) {
  poses(ctx, nullptr);
  int k = int(tick.k);
  solver->sample_inputs(k, inputs(ctx));
  HostSampler host = [&](int tick, size_t i, const auto &p) {
    std::vector<std::array<float, 4>> out(p.size());
    check(bool(ctx.host_field), "host field callback");
    auto request = "{\"tick\":" + std::to_string(tick) + ",\"index\":" + std::to_string(i) + ",\"type\":\"" +
                   field_types.at(i) + "\"}";
    if (!p.empty())
      ctx.host_field(request, p.front().data(), p.size(), out.front().data());
    return out;
  };
  solver->begin_frame(k - 1);
  decltype(paths){}.swap(paths);
  path_bytes = 0;
  int steps = solver->settings().substeps;
  ctx.subdivisions = steps;
  auto &knots = ctx.next.tables.at("knots");
  // Record the full trajectory when a volume consumes the moving solids.
  auto n = ctx.intent.records.empty() || !solver->settings().dt ? 0 : count(sorted.size() * (steps - 1));
  ctx.grow(knots, n);
  knots.resize(n);
  if (ctx.next.tables.count("impact.births") && !ctx.intent.records.empty())
    sample_shards(ctx.remaining + ctx.charged);
  if (!ctx.intent.records.empty())
    ctx.next.knot_h = 0;
  for (int j = 0; j < steps; ++j) {
    solver->step(k - 1, j, host);
    if (!paths.empty()) sample_shards(ctx.remaining + ctx.charged);
    if (n && j + 1 < steps)
      motion(knots, j, float(j + 1) / steps);
  }
  publish(ctx);
  return {};
}
std::string Rigid::diagnostics() const {
  if (!solver)
    return "{}";
  auto &s = solver->stats();
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "{\"bodies\":" << pieces.ids.size() << ",\"recorded\":" << recorded
      << ",\"constraints\":" << s.constraints << ",\"broken\":" << s.broken
      << ",\"steps_per_frame\":" << solver->settings().substeps << ",\"slop\":" << s.slop
      << ",\"surface_recoveries\":" << s.recoveries << ",\"chips\":" << chips;
  auto list = [&](auto key, const auto &values) {
    out << ",\"" << key << "\":[";
    bool first = true;
    for (auto v : values) {
      if (!first)
        out << ',';
      out << v;
      first = false;
    }
    out << ']';
  };
  list("emitted_chips", s.emitted_chips);
  list("outside", s.outside.ids);
  list("moving", s.moving.ids);
  list("fast", s.fast_kinematic.ids);
  list("capped", s.capped_velocity.ids);
  return out.str() + "}";
}

std::vector<ColumnRef> emission_inputs() {
  std::vector<ColumnRef> inputs;
  for (auto c : {"rigid.emit", "rigid.source_v", "rigid.speed", "rigid.yield", "rigid.closing",
                 "P", "frac", "a", "b", "link", "material", "site_first", "site_count"})
    inputs.push_back({"events", c});
  inputs.push_back({"event_sites", "P"});
  for (auto table : {"pieces", "knots"})
    for (auto c : {"P", "orient", "v", "w"}) inputs.push_back({table, c});
  return inputs;
}
std::vector<dust::Event> emissions(const Rigid &rigid, const Generation &g) {
  auto &t = g.tables.at("events");
  auto sites = g.tables.at("event_sites").get<float>("P", 3);
  auto emit = t.get<uint8_t>("rigid.emit");
  auto link = t.get<Id>("link"), a = t.get<Id>("a"), b = t.get<Id>("b");
  auto frac = t.get<float>("frac"), speed = t.get<float>("rigid.speed");
  auto yield = t.get<float>("rigid.yield"), closing = t.get<float>("rigid.closing");
  auto material = t.get<uint32_t>("material");
  auto p = t.get<float>("P", 3), v = t.get<float>("rigid.source_v", 3);
  auto start = t.get<uint32_t>("site_first"), length = t.get<uint32_t>("site_count");
  std::vector<dust::Event> events;
  for (uint32_t r = 0; r < t.count(); ++r) {
    if (!emit[r]) continue;
    auto &e = events.emplace_back();
    e.link = link[r];
    e.ordinal = count(events.size() - 1);
    e.incident_a = a[r];
    e.incident_b = b[r];
    e.a = rigid.emitter(a[r]);
    e.b = rigid.emitter(b[r]);
    e.birth = frac[r];
    e.speed = speed[r];
    e.yield = yield[r];
    e.closing = closing[r];
    e.material = material[r];
    copy3(e.position, p + 3*r);
    copy3(e.velocity, v + 3*r);
    auto first = start[r];
    e.rim.resize(length[r]);
    for (auto &point : e.rim) copy3(point, sites + 3*first++);
  }
  return events;
}

// The end pose lives on pieces. Interior poses are grouped by ID in knots.
void colliders(const Rigid &rigid, const Generation &g, int knot, physika::Frame &poses,
               std::vector<debris::ColliderMotion> *motion = nullptr) {
  auto &t = g.tables.at(knot < 0 ? "pieces" : "knots");
  auto p = t.get<float>("P", 3), q = t.get<float>("orient", 4);
  auto v = t.get<float>("v", 3), w = t.get<float>("w", 3);
  auto stride = rigid.solver->settings().substeps - 1;
  poses.resize(rigid.sorted.size());
  for (size_t j = 0; j < rigid.sorted.size(); ++j) {
    auto i = rigid.sorted[j];
    auto row = knot < 0 ? rigid.pieces.rows[i] : j*stride + knot;
    auto &x = poses[j];
    x.body = i;
    std::copy_n(p + 3*row, 3, x.transform.data());
    std::copy_n(q + 4*row, 4, x.transform.data()+3);
    if (motion) {
      copy3((*motion)[i].p, x.transform.data());
      copy3((*motion)[i].v, v + 3*row);
      copy3((*motion)[i].w, w + 3*row);
    }
  }
  if (!rigid.paths.empty()) {
    auto &path = rigid.paths.at(knot == -2 ? 0 : knot == -1 ? rigid.paths.size()-1 : knot+1);
    poses.insert(poses.end(), path.poses.begin(), path.poses.end());
    if (motion) {
      for (size_t j = 0; j < path.poses.size(); ++j) {
        auto id = path.poses[j].body;
        if (motion->size() <= id) motion->resize(id+1);
        (*motion)[id] = path.velocities[j];
      }
    }
  }
}

struct DebrisModule final : Module {
  Rigid &rigid;
  std::unique_ptr<debris::Population> population;
  // Keep the completed solve across publication retries. Never advance twice.
  int64_t simulated = 0;
  std::vector<LineageSpan> births;
  uint64_t retained() const override { return population ? population->allocated() : 0; }
  explicit DebrisModule(Rigid &r) : rigid(r) {}
  Declaration declare(const Intent &in, const WorldInfo &) const override {
    Declaration d;
    d.resumable = true;
    d.reads = emission_inputs();
    auto t = in.schemas.at("debris");
    check(!in.initial.count("debris") || !in.initial.at("debris").count(), "authored debris");
    auto empty = t;
    empty.capacity = 0;
    Table(empty).get<Id>("id");
    d.owns.push_back(std::move(t));
    return d;
  }
  void init(Context &ctx) override {
    if (rigid.solver->settings().debris > 0)
      population = std::make_unique<debris::Population>(*rigid.solver);
    ctx.next.tables.at("debris").resize(0);
  }
  StepResult step(Context &ctx, const Tick &tick) override {
    if (!population) return {};
    if (simulated != tick.k) {
      simulate(ctx, tick);
      simulated = tick.k;
    }
    auto &debris = ctx.next.tables.at("debris");
    if (population->size() > debris.capacity()) {
      StepResult retry{StepResult::overflow};
      retry.need.rows["debris"] = population->size();
      return retry;
    }
    auto &g = ctx.next;
    g.births.insert(g.births.end(), births.begin(), births.end());
    rigid.chips += population->size();
    population->publish(tick.k, debris);
    births.clear();
    return {};
  }
  void simulate(Context &ctx, const Tick &tick) {
    auto &g = ctx.next;
    auto &s = rigid.solver->settings();
    int k = int(tick.k);
    auto events = emissions(rigid, g);
    std::vector<std::vector<dust::Event>> groups(s.substeps);
    for (auto &e : events) {
      int step = int(std::round(e.birth*s.substeps)) - (e.closing < 0);
      groups.at(step).push_back(std::move(e));
    }
    std::map<Stream, uint64_t> next;
    auto birth = [&](const dust::Event &e, size_t source, uint32_t n) {
      auto stream = s.chips[source].stream;
      auto &seq = next.try_emplace(stream, ctx.ledger.next(stream)).first->second;
      auto &targets = s.chips[source].ids;
      bool second = e.closing >= 0 && !targets.count(e.a) && targets.count(e.b);
      Id parent = e.link ? e.link : second ? e.incident_b : e.incident_a;
      // The shard itself may have been born in this uncommitted tick.
      Id ancestor = e.link ? e.link : rigid.pieces.ids[second ? e.b : e.a];
      auto first = make_id(stream, seq);
      births.push_back({first, n, e.link || e.closing < 0 ? Cause::break_emit : Cause::impact_emit,
                          parent, ctx.ledger.lookup(ancestor).root, tick.k});
      seq += n;
      return first;
    };
    if (s.dt) {
      std::vector<debris::ColliderMotion> motion(rigid.pieces.ids.size());
      physika::Frame poses;
      auto limit = ctx.remaining + retained();
      bool started = false;
      for (int j = 0; j < s.substeps; ++j) {
        if (population->size()) {
          if (!started) {
            colliders(rigid, j ? g : *ctx.previous, j ? j-1 : -2, poses);
            population->begin(poses);
            started = true;
          }
          colliders(rigid, g, j+1 == s.substeps ? -1 : j, poses, &motion);
          population->advance(j, poses, motion);
        }
        population->emit(groups[j], k-1, birth, limit);
      }
    }
  }
  void checkpoint(Checkpoint &io, Context *) override {
    if (population) population->checkpoint(io);
  }
};
struct DustModule final : Module {
  Rigid &rigid;
  std::vector<dust::Cloud> clouds;
  std::vector<dust::Tiles> pending;
  uint64_t retained() const override {
    uint64_t bytes = 0;
    for (auto &cloud : clouds) bytes += cloud.allocated();
    return bytes;
  }
  explicit DustModule(Rigid &source) : rigid(source) {}
  Declaration declare(const Intent &in, const WorldInfo &) const override {
    Declaration d;
    d.grids = in.grids;
    d.resumable = true;
    d.reads = emission_inputs();
    return d;
  }
  void init(Context &ctx) override {
    clouds.resize(ctx.intent.grids.size());
    step(ctx, ctx.next.tick);
  }
  StepResult step(Context &ctx, const Tick &tick) override {
    if (pending.empty()) simulate(ctx, tick);
    StepResult result;
    for (size_t i = 0; i < pending.size(); ++i) {
      auto name = "dust." + std::to_string(i);
      if (pending[i].size() > ctx.next.grids.at(name).schema.capacity) {
        result.kind = StepResult::overflow;
        result.need.rows[name] = count(pending[i].size());
      }
    }
    // Tile maps coexist with the output allocation during a growth retry.
    for (auto &tiles : pending)
      result.need.host += tiles.size() * (sizeof(dust::Tiles::value_type) + 64);
    if (result.need.host > ctx.remaining)
      throw BudgetError("smoke.memory", result.need.host, "Insufficient space for dust tiles");
    if (result.kind == StepResult::overflow) return result;
    for (size_t i = 0; i < pending.size(); ++i)
      density(ctx.next.grids.at("dust." + std::to_string(i)), pending[i]);
    pending.clear();
    return {};
  }
  void simulate(Context &ctx, const Tick &tick) {
    auto &g = ctx.next;
    auto &s = rigid.solver->settings();
    auto &solids = rigid.solver->solids();
    physika::Frame poses;
    if (g.tables.at("knots").count())
      for (int j = 0; j < s.substeps-1; ++j) {
        colliders(rigid, g, j, poses);
        solids.record(poses);
      }
    colliders(rigid, g, -1, poses);
    solids.update(poses, {}, !tick.k);
    auto events = emissions(rigid, g);
    dust::Budget budget{};
    budget.limit = std::min(budget.limit, ctx.remaining + retained());
    for (auto &cloud : clouds)
      budget.add(sizeof(dust::Cloud) + 65536 + cloud.allocated());
    for (size_t i = 0; i < clouds.size(); ++i) {
      auto &d = s.dust[i];
      std::vector<dust::Event> selected;
      for (auto &event : events)
        if (d.matches(event.a, event.b))
          selected.push_back(event);
      budget.record = i;
      dust::Tree tree(budget);
      pending.push_back(clouds[i].frame(s, d, std::move(selected), solids, ctx.info.threads, tick.k, tree));
    }
  }
  void checkpoint(Checkpoint &io, Context *restore) override {
    for (auto &cloud : clouds) cloud.checkpoint(io);
    if (restore) {
      physika::Frame poses;
      if (restore->next.tables.count("impact.births")) rigid.sample_shards(restore->remaining);
      colliders(rigid, restore->next, -1, poses);
      rigid.solver->solids().update(poses, {}, true);
    }
  }
};
} // namespace
void add_modules(std::vector<std::unique_ptr<Module>> &modules, const Intent &in) {
  auto rigid = std::make_unique<Rigid>();
  auto &source = *rigid;
  modules.push_back(std::move(rigid));
  modules.push_back(std::make_unique<DebrisModule>(source));
  if (!in.grids.empty()) modules.push_back(std::make_unique<DustModule>(source));
}
} // namespace physika::world
