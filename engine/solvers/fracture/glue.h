// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/checkpoint.h"
#include <Jolt/Jolt.h>
#include <Jolt/Core/UnorderedMap.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>

#include "solvers/dust/event.h"
#include <atomic>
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
    float force, torque;
    bool independent;
    float radius2 = 0;
    bool live = true;
    Index other(Index i) const { return a == i ? b : a; }
  };
  struct Piece {
    JPH::BodyCreationSettings rest;
    Set edges;
    Vec center, reference, arm, torque = Vec::sZero();
    JPH::Mat44 inertia;
    JPH::Quat rotation = JPH::Quat::sIdentity();
    Vec impact = Vec::sZero(), release = Vec::sZero(), spin = Vec::sZero();
    Vec pending = Vec::sZero(), pending_torque = Vec::sZero();
    float share = 0;
    int depth = -1;
    bool structural = false, merged = false;
    bool loaded = false, pinned = false, check_weight = false, zero = false;
  };
  JPH::PhysicsSystem& sys;
  std::vector<JPH::BodyID>& ids;
  const std::vector<PieceSetup>& records;
  core::ContactRules contact;
  const bool has_impact;
  std::vector<Piece> pieces;
  std::vector<Bond> bonds;
  std::unordered_map<Index, Set> groups;
  struct Reaction {
    Index piece;
    Vec force, torque, point, normal;
    float friction;
    Vec support;
    bool cast;
    Index support_body;
    float area, height;
  };
  struct Structure {
    std::map<Index, std::vector<Reaction>> supports;
    Equilibrium balance;
    Set edges, order;
    std::vector<std::pair<Index, Index>> tips;
  };
  std::unordered_map<Index, Structure> structures;
  void balance_supports(const std::vector<Reaction>&, std::vector<Equilibrium::Vector>&);
  std::vector<std::vector<Reaction>> reactions;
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
  std::vector<std::optional<Motion>> incoming;
  void remember(const JPH::Body&);
  std::vector<Hit> hits;
  std::vector<bool> resolved;
  std::vector<JPH::SubShapeID> cast_shapes;
  // A pair belongs to one stripe regardless of manifold or worker order.
  struct Patch {
    uint64_t pair;
    float fraction;
    dust::XYZ point, normal, impulse, relative;
    bool initial;
    std::unique_ptr<dust::Event> powder;
  };
  // The map is frozen during Update. Multiple manifolds can mark one
  // episode concurrently. Only the joined solver thread moves entries.
  struct Episode {
    std::atomic<bool> seen{false};
    Episode() = default;
    Episode& operator=(const Episode& e) {
      seen.store(e.seen.load(std::memory_order_relaxed), std::memory_order_relaxed);
      return *this;
    }
    Episode(const Episode& e) : seen(e.seen.load(std::memory_order_relaxed)) {}
  };
  struct PairHash {
    uint64_t operator()(uint64_t key) const { return JPH::Hash64(key); }
  };
  struct alignas(64) Stripe {
    std::mutex lock;
    JPH::UnorderedMap<uint64_t, Episode, PairHash> active;
    std::vector<Patch> onset;
    std::vector<Exchange> exchanges;
  };
  std::array<Stripe, 128> contacts;
  Stripe& stripe(uint64_t pair) {
    return contacts[((pair >> 32) * 31 + pair) % contacts.size()];
  }
  void finish_contacts();
  std::mutex guard;
  std::exception_ptr callback_error;
  void capture_error();
  bool grouped(Index root) const {
    return root < pieces.size() && (pieces[root].pinned || pieces[root].merged);
  }
  void collect(Structure&);
  void collect_hits();
  void release();
  size_t first_event = 0;
  float dt, step_start = 0, step_end = 0;
  Set fragments;
  static constexpr size_t event_limit = 262144;
  struct Rupture { Index edge; Vec linear, angular; };
  std::vector<Rupture> ruptures;
  Set closed_bonds;
  // A split consumes a body ID and creates children in partition order.
  // Keep one entry per failed edge, grouped by substep.
  Set split_log;
  void rebuild(const Set& dirty, bool restoring);
  void hit(Index, const JPH::Body&, const JPH::Body&, Vec, Vec, float, float);
  void OnContactAdded(const JPH::Body&, const JPH::Body&, const JPH::ContactManifold&,
                      JPH::ContactSettings&) override;
  void OnContactPersisted(const JPH::Body& a, const JPH::Body& b, const JPH::ContactManifold& m,
                          JPH::ContactSettings& s) override {
    OnContactAdded(a, b, m, s);
  }
  void load(const Set&, Structure&, std::vector<Rupture>&);
  std::vector<Set> partition(const Set&);
  void build(const Set&, const JPH::Body* parent);

 public:
  Glue(JPH::PhysicsSystem&, std::vector<JPH::BodyID>&, const std::vector<PieceSetup>&, const Settings&, bool has_impact);
  using MassFor = std::function<JPH::MassProperties(const JPH::Shape*, float)>;
  size_t assemble(std::vector<LinkSetup>&, const MassFor&);
  void update_damping(Index i, float linear, float angular) {
    if (i >= pieces.size() || pieces[i].edges.empty()) return;
    pieces[i].rest.mLinearDamping = linear;
    pieces[i].rest.mAngularDamping = angular;
  }
  bool structural_pin(Index i) const {
    return i < pieces.size() && pieces[i].pinned && pieces[i].structural;
  }
  void initial_motion(Index i, Vec& v, Vec& w) const {
    if (i < pieces.size() && !pieces[i].edges.empty()) {
      v = pieces[i].rest.mLinearVelocity;
      w = pieces[i].rest.mAngularVelocity;
    }
  }
  const JPH::Shape* collider(Index i,const JPH::Body& body) const {
    return i<pieces.size() && !pieces[i].edges.empty() ? pieces[i].rest.GetShape() : body.GetShape();
  }
  bool receiver(Index i) const;
  Index leaf(const JPH::Body&, JPH::SubShapeID) const;
  Vec sample(Index i, Vec& center) const;
  void apply(Index i, Vec force, Vec torque);
  JPH::Vec3 pose(Index, const JPH::Body&, JPH::RVec3&, JPH::Quat&) const;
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
  uint64_t contact_bytes() const {
    uint64_t bytes = reports.capacity() * sizeof(dust::Event) + incoming.capacity() * sizeof(std::optional<Motion>);
    bytes += reactions.capacity() * sizeof(std::vector<Reaction>);
    for (const auto& rows : reactions) bytes += rows.capacity() * sizeof(Reaction);
    for (const auto &s : contacts) {
      bytes += s.exchanges.capacity() * sizeof(Exchange);
      bytes += s.onset.capacity() * sizeof(Patch);
      // Include the two iterators per bucket and list sentinel used by
      // MSVC. This is a conservative estimate on single-link tables.
      bytes += s.active.bucket_count() * 2 * sizeof(void*);
      bytes += (s.active.size() + 1) * (sizeof(decltype(s.active)::value_type) + 2 * sizeof(void*));
    }
    return bytes;
  }
  void rupture(Vec point, Index i, Index j, size_t link, bool emit, Vec linear = Vec::sZero(), Vec angular = Vec::sZero(), bool opening = false);
  void set_step(float seconds, int index, int count) {
    ++substep;
    if (pinned_groups) incoming.resize(records.size());
    dt = seconds;
    for (auto& [root, part] : groups)
      pieces[root].rotation = pieces[root].pinned ? JPH::Quat::sIdentity()
          : sys.GetBodyInterfaceNoLock().GetRotation(ids[root]);
    first_event = events.size();
    step_start = float(index) / count;
    step_end = float(index + 1) / count;
  }
  void emit_break(dust::Event event, bool emit);
  void assign_cut_work();
  struct Before {
    Vec v = Vec::sZero(), w = Vec::sZero();
    Vec at(Vec arm) const { return v + w.Cross(arm); }
  };
  std::vector<Before> before;
  struct Strike { Index body, other; Vec point, normal; float impulse, energy, width; };
  std::vector<Strike> strikes;
  void track_impacts() {
    // Only runtime-born shards grow the records after dust admission.
    if (!fragments.empty()) fragments.resize(records.size(), 1);
    first_active.resize(records.size(), substep);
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
  // Sleeping pairs enter discrete collision detection only on wake.
  // A cast can wake a body after this step's discrete phase has ended.
  uint64_t substep = 0;
  std::vector<uint64_t> first_active;
  void before_reshape(Index i);
  bool initial(Index i) const { return !first_active[i] || first_active[i] == substep; }
  bool needs_manifold() const { return !groups.empty() || !fragments.empty(); }
  bool touch(const JPH::Body&, JPH::SubShapeID, const JPH::Body&, JPH::SubShapeID,
             float gap, Index& i, Index& j, bool& reactions);
  float dissipated_share(Index, Index, float closing, std::optional<float> recovered) const;
  void onset(const JPH::Body&, Index, const JPH::Body&, Index, Vec, Vec, Vec, Vec, float fraction, bool seeded,
             JPH::SubShapeID, JPH::SubShapeID, const Vec* corners, uint32_t count, std::optional<float> recovered = {});
  bool patch(const JPH::Body&, JPH::SubShapeID, const JPH::Body&, JPH::SubShapeID,
             Vec, Vec, Vec, Vec, float fraction, std::optional<float> recovered = {});
  void reaction(const JPH::Body&, JPH::SubShapeID, JPH::SubShapeID, Vec, Vec, Vec, const JPH::Body* other = nullptr,
                Vec point = Vec::sZero(), Vec normal = Vec::sZero(), float friction = 0, Vec support = Vec::sZero(), std::optional<float> cast_speed = {}, float area = 0, Vec centroid = Vec::sZero(), std::optional<float> recovered = {});
  Vec local_center(Index) const;
  void pressure(Index, Vec impulse, Vec moment, double closing, double magnitude, Vec blast, Vec spin_load);
  using ForEach = std::function<void(size_t, const std::function<void(size_t)>&)>;
  int advance(const ForEach&);
  void topology(core::Checkpoint&);
  void restore_splits(size_t& cursor);
  void checkpoint(core::Checkpoint&);
};
}  // namespace physika::fracture
