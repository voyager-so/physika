// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/checkpoint.h"
#include <Jolt/Jolt.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include "solvers/dust/event.h"
#include <functional>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "solvers/rigid/setup.h"
#include "equilibrium.h"

namespace physika::fracture {
class Glue final : public JPH::ContactListener {
  using Index = unsigned;
  using Vec = JPH::Vec3;
  using Set = std::vector<Index>;
  struct Bond {
    Index a, b;
    float limit;
    Vec anchor;
    size_t link;
    float radius2 = 0;
    bool live = true;
    Index other(Index i) const { return a == i ? b : a; }
  };
  struct Piece {
    JPH::BodyCreationSettings rest;
    Set edges;
    Vec center, reference, arm, torque = Vec::sZero();
    JPH::Mat44 inertia;
    Vec impact = Vec::sZero(), release = Vec::sZero();
    float share = 0;
    int depth = -1;
    bool loaded = false, pinned = false, check_weight = false, zero = false;
  };
  JPH::PhysicsSystem& sys;
  std::vector<JPH::BodyID>& ids;
  const std::vector<PieceSetup>& records;
  std::vector<Piece> pieces;
  std::vector<Bond> bonds;
  std::unordered_map<Index, Set> groups;
  struct Reaction {
    Index piece;
    Vec force, torque, point, normal;
    float friction;
    Vec support;
  };
  struct Structure {
    std::vector<Reaction> supports;
    Equilibrium balance;
    Set edges;
    std::vector<std::pair<Index, Index>> tips;
  };
  std::unordered_map<Index, Structure> structures;
  void balance_supports(const std::vector<Reaction>&, std::vector<Equilibrium::Vector>&);
  std::vector<Reaction> reactions;
  struct Hit {
    Index driver, piece;
    const JPH::Body* cast;
    Vec normal, point;
    float demand, release;
  };
  struct Motion {
    Vec momentum;
    double energy;
    Index parent;
    Vec delta = Vec::sZero(), requested = Vec::sZero();
    double lost = 0, cost = 0;
  };
  struct Exchange {
    Index a, b;
    const JPH::Body* cast;
  };
  unsigned pinned_groups = 0;
  std::vector<Exchange> exchanges;
  std::map<Index, Motion> incoming;
  void remember(const JPH::Body&);
  std::vector<Hit> hits;
  std::vector<bool> resolved;
  std::vector<JPH::SubShapeID> cast_shapes;
  std::mutex guard;
  std::exception_ptr callback_error;
  void capture_error();
  void collect();
  void release();
  float dt, step_start = 0, step_end = 0;
  Set fragments;
  static constexpr size_t event_limit = 262144;
  bool overflow = false;
  Set ruptures;
  // A split consumes a body ID and creates children in partition order.
  // Keep one entry per failed edge, grouped by substep.
  Set split_log;
  void rebuild(const Set& dirty, bool restoring);
  std::vector<std::pair<Index, dust::Event>> cast_dust;
  void fail(Index edge);

  Index leaf(const JPH::Body&, JPH::SubShapeID) const;
  void hit(Index, const JPH::Body&, const JPH::Body&, Vec, Vec, float, float);
  void OnContactAdded(const JPH::Body&, const JPH::Body&, const JPH::ContactManifold&,
                      JPH::ContactSettings&) override;
  void OnContactPersisted(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& m,
                          JPH::ContactSettings& s) override {
    OnContactAdded(a, b, m, s);
  }
  int load(const Set&);
  std::vector<Set> partition(const Set&);
  void build(const Set&, const JPH::Body* parent);

 public:
  Glue(JPH::PhysicsSystem&, std::vector<JPH::BodyID>&, const std::vector<PieceSetup>&, float);
  using MassFor = std::function<JPH::MassProperties(const JPH::Shape*, float)>;
  size_t assemble(std::vector<LinkSetup>&, const MassFor&);
  void pose(Index, const JPH::Body&, JPH::RVec3&, JPH::Quat&) const;
  void gravity_changed() {
    for (auto& group : groups)
      if (pieces[group.first].pinned) pieces[group.first].check_weight = true;
  }
  std::vector<dust::Event> events;
  void enable_dust(const std::vector<LinkSetup>&);
  void mark_fragment(Index i, int delta = 1) {
    if (!fragments.empty() && records[i].recorded()) fragments[i] += delta;
  }
  std::vector<dust::Event> reports;
  void rupture(Vec point, Index i, Index j, size_t link, bool emit, float impulse = 0);
  void set_step(float seconds, int index, int count) {
    dt = seconds;
    step_start = float(index) / count;
    step_end = float(index + 1) / count;
  }
  void emit_break(dust::Event event, bool emit);
  struct Before {
    Vec v = Vec::sZero(), w = Vec::sZero();
    Vec at(Vec arm) const { return v + w.Cross(arm); }
  };
  std::vector<Before> before;
  struct Strike { Index body, other; Vec point, normal; float impulse, energy, width; };
  std::vector<Strike> strikes;
  void track_impacts() {
    if (!fragments.empty()) fragments.resize(records.size());
    before.resize(records.size());
    cast_shapes.resize(records.size());
    resolved.resize(records.size());
    sys.SetContactListener(this);
  }
  void candidate(Index i, JPH::SubShapeID shape) { cast_shapes[i] = shape; }
  JPH::SubShapeID confirm(Index i) {
    resolved[i] = true;
    return cast_shapes[i];
  }
  void reaction(const JPH::Body&, JPH::SubShapeID, Vec, Vec, Vec, const JPH::Body* other = nullptr,
                Vec point = Vec::sZero(), Vec normal = Vec::sZero(), float friction = 0, Vec support = Vec::sZero(), std::optional<float> cast_speed = {});
  int advance();
  void topology(core::Checkpoint&);
  void restore_splits(size_t& cursor);
  void checkpoint(core::Checkpoint&);
};
}  // namespace physika::fracture
