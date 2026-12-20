// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/effects.h"
#include "runtime.h"
#include "field_record.h"
#include "kernels/program_ops.h"
#include "solvers/debris/population.h"
#include "solvers/smoke/module.h"
#include "solvers/liquid/module.h"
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
  if (t.schema().name == "rigid.field" || t.schema().name == "fluid.field")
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
  std::vector<std::shared_ptr<smoke::Feedback>> gas, liquids;
  struct Impulse { Vec3 linear{}, angular{}; };
  std::vector<rigid::Solver::Front> waves;
  std::vector<Impulse> pending;
  void apply_pressure(const std::vector<std::shared_ptr<smoke::Feedback>> &grids, unsigned parity,
                      const std::vector<Impulse> &arrived) {
    // Every grid samples the same collider receiver list. Apply one
    // combined wrench so overlapping grids share one velocity budget.
    auto &first=grids.front()->state[parity];
    for (size_t i=0;i<first.size();++i) {
      auto body=first[i];
      for (size_t j=1;j<grids.size();++j) {
        const auto &other=grids[j]->state[parity].at(i);
        check(other.id==body.id,"fluid receiver order");
        for(int a=0;a<3;++a) {
          body.impulse[a]+=other.impulse[a];
          body.moment[a]+=other.moment[a];
        }
        body.closing+=other.closing;
        body.magnitude+=other.magnitude;
      }
      auto index=piece_index(body.id);
      auto blast=index<arrived.size() ? arrived[index] : Impulse{};
      solver->pressure(index,body.impulse,body.moment,body.closing,body.magnitude,
                       blast.linear,blast.angular);
    }
  }
  void finish_interval(Generation &g) override {
    if (liquids.empty() || !solver->settings().dt) return;
    apply_pressure(liquids,g.serial&1,{});
    // Positions and knots describe the completed sweep. Publish the
    // corrected velocities and activation state before checkpointing.
    motion(g.tables.at("pieces"),0,0);
    if (g.tables.count("impact.poses")) shard_velocities(g.tables.at("impact.poses"));
  }
  bool skip_gas = false;
  bool needs_host = false;
  bool host_sampled() const override { return needs_host; }

  Declaration declare(const Intent &in, const WorldInfo &) const override {
    Declaration d;
    if (skip_gas) d.grids = in.grids;  // Keep empty grids for take readers.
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
      for (auto name : {"impact.births", "impact.vertices", "impact.faces", "impact.poses", "impact.motion"}) {
        if (std::string_view(name)=="impact.motion" && !in.schemas.count(name)) continue;
        auto &t = in.schemas.at(name);
        check(!in.initial.count(name), name);
        d.owns.push_back({name,t.columns});
      }
    }
    auto n = in.initial.at("pieces").count();
    check(n && n < (1u << 23), "piece count");
    // Estimate resident body and link storage including active solver
    // scratch. Contact capacity is address space, touched as pairs form.
    d.demand.host = (4ull << 20) + uint64_t(n) * 6144 + in.initial.at("links").count() * 1280ull;
    for (auto &p : in.programs)
      d.demand.host += FP_LIMIT*16 + 4ull*p.targets.size();
    for (auto &tr : in.tracks) {
      check(tr.tick >= 0 && tr.tick <= in.clock.last() && tr.frac == (tr.tick ? 1.f : 0.f), tr.table);
      if (tr.table == "rigid.load") check(tr.tick > 0 && tr.count <= n, "load interval");
      if (streamed(tr.table))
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
  std::map<Id, size_t> shard_rows;
  size_t piece_index(Id id) const {
    auto it = shard_rows.find(id);
    return it == shard_rows.end() ? pieces.index(id) : pieces.ids.size()+it->second;
  }
  size_t emitter(Id id) const {
    auto it = shard_rows.find(id);
    return it == shard_rows.end() ? pieces.index(id) : shards.at(it->second).source;
  }
  Id endpoint(size_t index) const {
    return index < pieces.ids.size() ? pieces.ids[index] : shard_id(index);
  }
  Id shard_id(size_t index) const { return shards.at(index - pieces.ids.size()).id; }
  void shard_velocities(Table &p) {
    auto linear=p.has("v") ? p.get<float>("v",3) : nullptr;
    auto angular=p.has("w") ? p.get<float>("w",3) : nullptr;
    if (!linear && !angular) return;
    auto ids=p.get<Id>("id");
    for (uint32_t i=0;i<p.count();++i) {
      auto m=solver->motion(piece_index(ids[i]),-1);
      if (linear) std::copy_n(m.v.data(),3,linear+3*i);
      if (angular) std::copy_n(m.w.data(),3,angular+3*i);
    }
  }
  void publish_shards(Context &);
  struct ShardKnot {
    physika::Frame poses;
    size_t live;
    std::vector<debris::ColliderMotion> velocities;
  };
  std::vector<ShardKnot> paths;
  std::vector<size_t> impact_roots;
  struct Sample { Id id; float frac; std::array<float,7> pose; debris::ColliderMotion velocity; };
  std::vector<Sample> root_samples;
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
      path.velocities.push_back({m.v, m.w});
    }
  }
  void publish(Context &);
  void motion(Table &, uint32_t offset, float frac, int tick = -1);
  RigidSetup setup;
  void admit(const Intent &) override;
  void init(Context &) override;
  StepResult step(Context &, const Tick &) override;
  uint64_t retained() const override {
    uint64_t bytes=waves.capacity()*sizeof(rigid::Solver::Front);
    for (auto& w:waves) bytes+=w.open.capacity()*sizeof(rigid::Solver::Beam);
    return solver ? bytes + solver->shard_bytes() + path_bytes + solver->contact_bytes() + pending.capacity()*sizeof(Impulse) : 0;
  }
  int tick = 0;
  void checkpoint(Checkpoint &io, Context *restore) override {
    io(chips);
    io(shards);
    io(pending);
    size_t count=waves.size();
    io(count);
    if (io.reading()) {
      io.admit(count,sizeof(size_t),sizeof(rigid::Solver::Front));
      waves.resize(count);
    }
    for (auto& w:waves) {
      io(w.outlet); io(w.origin); io(w.strength); io(w.speed); io(w.start); io(w.open);
      if (io.reading()) for (auto& beam:w.open)
        io.require(beam.face>=0 && beam.face<6 && std::abs(beam.u)<=1 && std::abs(beam.v)<=1 &&
                   beam.half>0 && beam.half<=1);
    }
    if (restore) for (size_t i=0;i<shards.size();++i) shard_rows.emplace(shards[i].id,i);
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
    if (b.kinematic || b.recorded())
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
  static const std::array<const char *, 12> types{"FIXED",   "POINT",          "HINGE", "SLIDER", "PISTON",
                                                  "GENERIC", "GENERIC_SPRING", "MOTOR", "FIXED",  "POINT",
                                                  "DISTANCE", "CONE_TWIST"};
  if (!change) {
    links.load(t);
    out.resize(links.rows.size());
  }
  auto enabled = t.get<uint8_t>("rigid.enabled"), nocoll = t.get<uint8_t>("rigid.nocoll");
  auto force = t.get<float>("break_force");
  auto torque = !change && t.has("break_torque") ? t.get<float>("break_torque") : nullptr;
  auto motors = t.get<uint8_t>("rigid.motor_enabled", 2);
  auto velocity = t.get<float>("rigid.motor_velocity", 2), impulse = t.get<float>("rigid.motor_impulse", 2);
  std::array<const float *, 6> limits;
  for (int k = 0; k < 6; ++k)
    limits[k] = t.get<float>("rigid.limit" + std::to_string(k), 4);
  auto id = t.get<Id>("id");
  auto a = change ? nullptr : t.get<Id>("a"), b = change ? nullptr : t.get<Id>("b");
  auto type = change ? nullptr : t.get<uint32_t>("type");
  auto optional = [&](const char *name, int width) {
    return !change && t.has(name) ? t.get<float>(name, width) : nullptr;
  };
  auto pa = optional("frame_a_P", 3), qa = optional("frame_a_orient", 4);
  auto pb = optional("frame_b_P", 3), qb = optional("frame_b_orient", 4);
  auto anchor = optional("rigid.anchor_P", 3), rotation = optional("rigid.anchor_orient", 4);
  // ABI 2 Blender scenes publish derived local frames alongside their
  // authored world anchor. Only anchor-free scenes author the local pair.
  if (!change && t.count() && ((anchor || rotation) ? !(anchor && rotation) : !(pa && qa && pb && qb)))
    throw Error("rigid.invalid", "Incomplete link frames",
                "Supply both frame_a and frame_b P/orient pairs or just rigid.anchor_P and rigid.anchor_orient.", "links");
  auto distance = optional("distance_limits", 2), swing = optional("swing_limits", 2);
  auto twist = optional("twist_limits", 2), linear = optional("linear_target", 3);
  auto angular = optional("angular_target", 3);
  constexpr float pi = 3.14159265358979323846f;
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
      if (torque) {
        check(torque[r] >= 0, "break_torque");
        c.torque = torque[r];
        c.independent_limits = type[r] == uint32_t(Link::fixed);
      }
      c.local_frames = !anchor;
      c.xf = transform((anchor ? anchor : pa) + 3 * r, (rotation ? rotation : qa) + 4 * r);
      if (!anchor) c.frame_b = transform(pb + 3 * r, qb + 4 * r);
      if (c.type == "DISTANCE") {
        if (!distance || !(0 <= distance[2*r] && distance[2*r] <= distance[2*r+1] &&
                           distance[2*r+1] <= coordinate_limit))
          throw Error("rigid.invalid", "Invalid distance constraint",
                      "Supply distance_limits [min, max] in metres with 0 <= min <= max within scene bounds.",
                      "links.distance_limits");
        std::copy_n(distance + 2*r, 2, c.distance);
      }
      if (c.type == "CONE_TWIST") {
        for (int j = 0; j < 2; ++j) {
          c.swing[j] = swing ? swing[2*r+j] : pi;
          c.twist[j] = twist ? twist[2*r+j] : (j ? pi : -pi);
          if (!(c.swing[j] >= 0 && c.swing[j] <= pi && std::abs(c.twist[j]) <= pi))
            throw Error("rigid.invalid", "Invalid cone angles",
                        "Use swing angles in [0, pi] and twist bounds in [-pi, pi] radians.", "links");
        }
        if (c.twist[0] > c.twist[1])
          throw Error("rigid.invalid", "Reversed twist limits", "Order twist_limits from low to high.", "links.twist_limits");
      }
      if (c.type == "GENERIC_SPRING") {
        if (linear) copy3(c.linear_target, linear + 3*r);
        if (angular) copy3(c.angular_target, angular + 3*r);
        for (int j = 0; j < 3; ++j)
          if (!(std::abs(c.linear_target[j]) <= coordinate_limit && std::abs(c.angular_target[j]) <= coordinate_limit))
            throw Error("rigid.invalid", "Invalid spring equilibrium",
                        "Supply finite linear_target and angular_target within scene bounds.", "links");
      }
    }
    check(force[r] >= 0 && enabled[r] <= 1 && nocoll[r] <= 1, "constraint settings");
    c.enabled = enabled[r];
    c.nocoll = nocoll[r];
    if (!c.material_strength) {
      c.breaking = std::isfinite(force[r]) || std::isfinite(c.torque);
      c.force = force[r];
    }
    for (int k = 0; k < 6; ++k) {
      auto f = limits[k] + 4 * r;
      if (!(std::abs(f[0]) <= coordinate_limit && std::abs(f[1]) <= coordinate_limit && f[2] >= 0 &&
            f[2] <= coordinate_limit && f[3] >= 0 && f[3] <= coordinate_limit))
        throw Error("rigid.invalid", std::to_string(id[r]) + ": invalid constraint limits or spring",
                    "Keep limits between -1e9 and 1e9 and stiffness and damping between 0 and 1e9.",
                    "rigid.limit" + std::to_string(k), std::to_string(id[r]));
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
  size_t fires = 0;
  size_t grid_index = 0;
  for (auto &rec : in.records) {
    if (rec.kind=="liquid") continue;
    if (rec.kind == "fire") {
      auto key = "fire." + std::to_string(fires++);
      auto grid = std::find_if(in.grids.begin(), in.grids.end(), [&](auto &g) { return g.name == key; });
      check(grid != in.grids.end() && grid->h == rec.parameters.at("voxel"), "fire grid");
      continue;
    }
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
      auto name = "dust." + std::to_string(grid_index++);
      auto grid = std::find_if(in.grids.begin(), in.grids.end(), [&](auto &g) { return g.name == name; });
      if (grid != in.grids.end() && grid->fields.size() == 1)
        throw Error("smoke.legacy", "This export contains a density-only dust grid.",
                    "Re-export the scene with Physika 0.3 and rebake.", name);
      check(grid != in.grids.end() && grid->h == rec.parameters.at("voxel") &&
                grid->fields.size() == 2 && grid->fields[0].kind == FieldClass::fog &&
                grid->fields[0].column.name == "density" &&
                grid->fields[0].column.roles == BOTH, "smoke grid");
      auto &v = grid->fields[1];
      check(grid->fields[0].background == Vec3{} && v.background == Vec3{},
            "smoke background");
      check(v.kind == FieldClass::vector && v.column.name == "vel" && v.column.roles == BOTH,
            "smoke velocity");
      continue;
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
  check(grid_index + fires == in.grids.size(), "smoke grid count");
}

void Rigid::structural(Context &ctx, RigidSetup &scene) {
  auto &in = ctx.intent;
  auto &s = scene.settings;
  s.seed = in.seed;
  s.contact = in.contact;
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
    if (streamed(tr.table) && tr.table != "rigid.field")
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
          check(m.mass >= 1e-12f && m.mass <= coordinate_limit && m.friction >= 0 && std::isfinite(m.friction) && m.restitution >= 0 &&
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
  for (uint32_t r = 0; r < t.count(); ++r) {
    auto owner = t.get<Id>("owner")[r];
    auto &f = changes.fields[t.get<uint32_t>("index")[r]];
    f = decode_field(t, assets, r);
    f.owner = owner ? pieces.index(owner) : absent;
  }
}

Changes Rigid::inputs(Context &ctx) {
  Changes changes;
  for (auto &[name, t] : ctx.inputs)
    validate_sample(t);
  auto &assets = ctx.intent.assets;
  if (auto it = ctx.inputs.find("rigid.load"); it != ctx.inputs.end()) {
    const auto &t = it->second;
    auto ids = t.get<Id>("id");
    for (uint32_t row = 0; row < t.count(); ++row) {
      auto i = pieces.index(ids[row]);
      auto &load = changes.loads[i];
      auto read = [&](auto &v, const char *name) {
        std::copy_n(t.get<float>(name,3) + 3ull*row, 3, v.begin());
        for (auto x : v) check(std::abs(x) <= coordinate_limit, name);
      };
      read(load.force, "force");
      read(load.torque, "torque");
      read(load.end_force, "end_force");
      read(load.end_torque, "end_torque");
    }
  }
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
    shard_rows.emplace(id, shards.size()-1);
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
  // Include the final departing sample and first child sample at the same
  // substep boundary. The playback table still contains only live endpoints.
  if (g.tables.count("impact.motion")) {
    size_t samples=root_samples.size();
    for (auto &path:paths) samples+=path.poses.size();
    auto &motion=table("impact.motion",samples);
    size_t row=0;
    auto v = motion.has("v") ? motion.get<float>("v",3) : nullptr;
    auto w = motion.has("w") ? motion.get<float>("w",3) : nullptr;
    auto write=[&](Id id,float frac,const auto &xf,const debris::ColliderMotion &velocity) {
      if (v) std::copy_n(velocity.v.data(),3,v+3*row);
      if (w) std::copy_n(velocity.w.data(),3,w+3*row);
      motion.get<Id>("id")[row]=id;
      motion.get<float>("frac")[row]=frac;
      std::copy_n(xf.data(),3,motion.get<float>("P",3)+3*row);
      std::copy_n(xf.data()+3,4,motion.get<float>("orient",4)+4*row++);
    };
    for (auto &s:root_samples) write(s.id,s.frac,s.pose,s.velocity);
    for (size_t i=0;i<paths.size();++i)
      for (size_t j=0;j<paths[i].poses.size();++j) {
        auto &s=paths[i].poses[j];
        write(shard_id(s.body),float(i)/solver->settings().substeps,s.transform,paths[i].velocities[j]);
      }
  }
  for (size_t i = 0; i < poses.size(); ++i) {
    auto &sample = poses[i];
    p.get<Id>("id")[i] = shard_id(sample.body);
    std::copy_n(sample.transform.data(),3,p.get<float>("P",3)+3*i);
    std::copy_n(sample.transform.data()+3,4,p.get<float>("orient",4)+4*i);
  }
  shard_velocities(p);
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
  // Keep ordinary impacts in their original buffer. Report-only rows
  // never participate in emission order or consume random draws.
  auto &events = solver->reports();
  for (auto &e : events) e.emit = dust::Emission::none;
  {
    auto emissions = solver->take_dust();
    if (events.empty()) events = std::move(emissions);
    else for (auto &e : emissions) events.push_back(std::move(e));
  }
  dust::prepare(events, [&](const dust::Event &e) {
    return std::make_tuple(e.link == size_t(-1) ? UINT64_MAX : links.ids.at(e.link),
                           endpoint(e.a), endpoint(e.b));
  });
  auto &t = g.tables.at("events"), &sites = g.tables.at("event_sites");
  size_t n = 0;
  for (auto &e : events)
    n += e.rim.size();
  // These two tables are replaced in full. Growing a recycled generation
  // must not copy its old rows into the new allocation.
  t.resize(0);
  sites.resize(0);
  ctx.grow(t, count(events.size()));
  t.resize(count(events.size()));
  ctx.grow(sites, count(n));
  sites.resize(count(n));
  auto site_v = sites.has("v") ? sites.get<float>("v",3) : nullptr;
  auto site_p = sites.get<float>("P", 3), area = sites.get<float>("area");
  auto kind = t.get<uint32_t>("kind"), start = t.get<uint32_t>("site_first"),
       size = t.get<uint32_t>("site_count");
  auto tick = t.get<int64_t>("tick");
  auto a = t.get<Id>("a"), b = t.get<Id>("b"), which = t.get<Id>("link");
  auto pos = t.get<float>("P", 3), normal = t.get<float>("N", 3), v = t.get<float>("v", 3);
  auto linear = t.has("linear_impulse") ? t.get<float>("linear_impulse",3) : nullptr;
  auto angular = t.has("angular_impulse") ? t.get<float>("angular_impulse",3) : nullptr;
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
    if (fracture && !e.opening)
      broken[links.rows.at(e.link)] = k;
    which[i] = fracture ? links.ids.at(e.link) : 0;
    kind[i] = uint32_t(e.opening ? Event::emission : fracture || e.closing < 0 ? Event::fracture_break :
                       e.emit != dust::Emission::none ? Event::emission : Event::impact);
    a[i] = endpoint(e.a);
    b[i] = endpoint(e.b);
    tick[i] = k;
    frac[i] = e.birth;
    impulse[i] = e.impulse;
    if (linear) std::copy_n(e.linear.data(),3,linear + 3*i);
    if (angular) std::copy_n(e.angular.data(),3,angular + 3*i);
    speed[i] = e.speed;
    yield[i] = e.yield;
    closing[i] = e.closing;
    mat[i] = e.material;
    emit[i] = static_cast<uint8_t>(e.emit);
    std::copy_n(e.velocity.data(), 3, velocity + 3*i);
    std::copy_n(e.position.data(), 3, pos + 3 * i);
    std::copy_n(e.normal.data(), 3, normal + 3 * i);
    std::copy_n(e.relative.data(), 3, v + 3 * i);
    start[i] = cursor;
    size[i] = count(e.rim.size());
    for (auto &point : e.rim) {
      std::copy_n(point.data(), 3, site_p + 3 * cursor);
      if (site_v) {
        const auto &velocity = e.site_velocity.empty() ? e.velocity : e.site_velocity.at(cursor-start[i]);
        std::copy_n(velocity.data(), 3, site_v + 3*cursor);
      }
      area[cursor++] = e.site_area;
    }
  }
  // Keep this scratch charged through both output allocations above.
  std::vector<dust::Event>().swap(events);
}

void Rigid::admit(const Intent &in) {
  bodies(in, setup);
  for (auto &program : in.programs)
    setup.programs.push_back(compile(program, [&](Id id) { return pieces.index(id); }));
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
      impact_roots.push_back(pieces.index(t.get<Id>("id")[r]));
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
  if (skip_gas) ctx.next.warnings.emplace_back("Skipped smoke, fire and dust because no usable GPU was found. A Metal or Vulkan GPU is required.");
  setup.settings.event_consumers = ctx.info.event_consumers;
  // External loads address individual pieces. Topology must not depend on
  // which future samples are present when resuming a prefix.
  setup.has_fields = !setup.programs.empty() || ctx.intent.schemas.count("rigid.load") != 0;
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
  std::copy_n(solver->settings().gravity,3,ctx.next.gravity.begin());
  // Use scene-relative clock endpoints with one rounding per boundary.
  // Accumulating rounded dt can move ignition across a substep boundary.
  auto& origin=ctx.intent.clock.start();
  bool fronts=!pending.empty() || std::any_of(gas.begin(),gas.end(),
      [](const auto& g) { return !g->outlets.empty(); });
  double elapsed=fronts ? tick.boundary(origin,0,1) : 0;
  double until=fronts ? tick.boundary(origin,1,1) : 0;
  // Gas and blast arrivals are carried over from the committed interval.
  if (solver->settings().dt && !gas.empty()) {
    apply_pressure(gas,ctx.previous->serial&1,pending);
    if (waves.empty()) decltype(pending){}.swap(pending);
    else pending.clear();
  }
  decltype(paths){}.swap(paths);
  path_bytes = 0;
  int steps = solver->settings().substeps;
  ctx.subdivisions = steps;
  std::copy_n(solver->settings().gravity, 3, ctx.gravity.begin());
  auto &knots = ctx.next.tables.at("knots");
  // Record the full trajectory when a volume consumes the moving solids.
  auto n = (ctx.intent.records.empty() && !ctx.info.pose_h) || !solver->settings().dt ? 0 : count(sorted.size() * (steps - 1));
  ctx.grow(knots, n);
  knots.resize(n);
  root_samples.clear();
  std::vector<size_t> live;
  if (ctx.next.tables.count("impact.births") && (!ctx.intent.records.empty() || ctx.info.pose_h)) {
    path_bytes=uint64_t(steps+1)*impact_roots.size()*sizeof(Sample);
    sample_shards(ctx.remaining + ctx.charged);
    root_samples.reserve(size_t(steps+1)*impact_roots.size());
    for (auto i:impact_roots) {
      auto m=solver->motion(i,-1);
      if (m.alive) {
        live.push_back(i);
        root_samples.push_back({pieces.ids[i],0,m.pose,{m.v,m.w}});
      }
    }
  }
  if (!ctx.intent.records.empty() || ctx.info.pose_h)
    ctx.next.knot_h = 0;
  float start = ctx.intent.programs.empty() ? 0 : ctx.intent.clock.at(k-1).time.seconds();
  for (int j = 0; j < steps; ++j) {
    for (auto& g:gas) {
      if (g->outlets.empty() || g->start<elapsed || g->start>=until) continue;
      auto boundary=[&](int i) { return tick.boundary(origin,i,steps); };
      if (g->start<boundary(j) || g->start>=boundary(j+1)) continue;
      for (auto id:g->outlets) {
        auto index=pieces.find(id);
        if (index==absent) continue; // Retired descendants remain in the object registry.
        auto outlet=solver->motion(index,-1);
        if (!outlet.alive) continue;
        auto& p=outlet.pose;
        waves.push_back({index,{p[0],p[1],p[2]},g->strength,g->speed,g->start,{}});
      }
    }
    if (!waves.empty()) ctx.account(retained()+solver->blast_count()*sizeof(rigid::Solver::Pose));
    auto prior=waves.empty() ? std::vector<rigid::Solver::Pose>{} : solver->blast_poses();
    solver->step(k - 1, j, host, start);
    if (!waves.empty()) {
      // Index loads by the same stable piece slots used for the poses.
      // Charge both vectors before growth, including newly born shards.
      auto count=solver->blast_count();
      auto accumulate=[&](size_t piece,float,Vec3 impulse,Vec3 moment) {
        if (pending.size()<count) {
          pending.reserve(count);
          pending.resize(count);
        }
        auto& sum=pending[piece];
        for (int a=0;a<3;++a) {
          sum.linear[a]+=impulse[a];
          sum.angular[a]+=moment[a];
        }
      };
      waves.erase(std::remove_if(waves.begin(),waves.end(),[&](auto& wave) {
        auto left=tick.boundary(origin,j,steps),right=tick.boundary(origin,j+1,steps);
        if (wave.start>left) {
          auto end=solver->motion(wave.outlet,-1);
          float f=float((wave.start-left)/(right-left));
          if (end.alive) for (int axis=0;axis<3;++axis)
            wave.origin[axis]+=f*(end.pose[axis]-wave.origin[axis]);
        }
        ctx.account(retained());
        auto growth=count>pending.capacity() ? count*sizeof(Impulse) : 0;
        return !solver->blast(wave,prior,left,right,accumulate,rigid::Solver::blast_samples,ctx.remaining,growth);
      }),waves.end());
      decltype(prior){}.swap(prior);
    }
    // Bound accumulated onsets even on long ticks with high pair turnover.
    ctx.account(retained());
    if (!paths.empty()) sample_shards(ctx.remaining + ctx.charged);
    live.erase(std::remove_if(live.begin(),live.end(),[&](size_t i) {
      auto m=solver->motion(i,-1);
      root_samples.push_back({pieces.ids[i],float(j+1)/steps,m.pose,{m.v,m.w}});
      return !m.alive;
    }),live.end());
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
  if (skip_gas)
    out << R"(,"gas_skipped":true)";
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
  std::shared_ptr<std::vector<debris::Trail>> trails;
  std::unique_ptr<debris::Population> population;
  // Keep the completed solve across publication retries. Never advance twice.
  int64_t simulated = 0;
  std::vector<LineageSpan> births;
  uint64_t retained() const override { return (population ? population->allocated() : 0) +
        (trails ? trails->capacity()*sizeof(debris::Trail) : 0); }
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
    if (trails) trails->clear();
    auto events = emissions(rigid, g);
    std::vector<std::vector<dust::Event>> groups(s.substeps);
    for (auto &e : events) {
      int step = dust::emission_step(e.birth, e.closing < 0, s.substeps);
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
          if (trails) {
            size_t need=trails->size()+population->size();
            if (need>trails->capacity()) {
              auto capacity=std::max(need,2*trails->capacity());
              if (retained()+capacity*sizeof(debris::Trail)>limit)
                throw Error("world.memory","Debris paths exceed host budget","Reduce debris or increase host budget");
              trails->reserve(capacity);
            }
          }
          population->advance(j, poses, motion, trails.get());
        }
        auto pathBytes=trails ? trails->capacity()*sizeof(debris::Trail) : 0;
        population->emit(groups[j], k-1, birth, limit-pathBytes);
      }
    }
  }
  void checkpoint(Checkpoint &io, Context *) override {
    if (population) population->checkpoint(io);
  }
};
} // namespace
void add_modules(std::vector<std::unique_ptr<Module>> &modules, const Intent &in, bool skip_gas) {
  auto rigid = std::make_unique<Rigid>();
  rigid->skip_gas = skip_gas;
  auto &source = *rigid;
  modules.push_back(std::move(rigid));
  auto chips = std::make_unique<DebrisModule>(source);
  auto& population = *chips;
  modules.push_back(std::move(chips));
  auto receiver = [&]() {
    auto feedback = std::make_shared<smoke::Feedback>();
    feedback->local_center=[&source](Id id) {
      return source.solver->local_center(source.piece_index(id));
    };

    return feedback;
  };
  size_t liquid_index=0;
  for (auto &r:in.records) if (r.kind=="liquid") {
    source.liquids.push_back(receiver());
    modules.push_back(liquid::create(r,"liquid."+std::to_string(liquid_index++),source.liquids.back()));
  }
  if (skip_gas) return;
  auto add_gas = [&](const Record& r, std::string name) {
    auto feedback = receiver();
    source.gas.push_back(feedback);
    if (r.kind=="smoke") {
      if (!population.trails) population.trails=std::make_shared<std::vector<debris::Trail>>();
      feedback->trails=population.trails;
    }
    modules.push_back(smoke::create(r,std::move(name),smoke::max_tiles,feedback));
  };
  size_t i = 0, fires = 0;
  for (auto &r : in.records) {
    if (r.kind == "fire") {
      add_gas(r,"fire." + std::to_string(fires++));
      continue;
    }
    if (r.kind != "smoke") continue;
    auto name = "dust." + std::to_string(i++);
    add_gas(r,name);
  }
}
} // namespace physika::world
