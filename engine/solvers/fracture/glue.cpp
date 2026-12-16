// SPDX-License-Identifier: MIT OR Apache-2.0
#include "glue.h"
#include "solvers/dust/sweep.h"
#include "solvers/rigid/iterations.h"
#include "solvers/rigid/inertia.h"

#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>

#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <tuple>

JPH_NAMESPACE_BEGIN
thread_local const Body* physika_cast = nullptr;
void physika_candidate(ContactListener* listener, const Body& body, SubShapeID sub) {
  if (listener) static_cast<physika::fracture::Glue*>(listener)->candidate(body.GetUserData(), sub);
}
void physika_resolved(ContactListener* listener, const Body& a, const Body& b, SubShapeID sub,
                      Vec3 ra, Vec3 rb, Vec3 impulse, Vec3 normal, float approach) {
  auto& glue = *static_cast<physika::fracture::Glue*>(listener);
  auto first = glue.confirm(a.GetUserData());
  glue.reaction(a, first, a.GetRotation().Conjugated() * ra, impulse, Vec3::sZero(), &b, Vec3::sZero(), -normal, 0, Vec3::sZero(), approach);
  glue.reaction(b, sub, b.GetRotation().Conjugated() * rb, -impulse, Vec3::sZero(), &a, Vec3::sZero(), normal, 0, Vec3::sZero(), approach);
}
void physika_reaction(ContactListener* listener, const Body& body, SubShapeID sub, Vec3 r, Vec3 f, Vec3 m,
                      const Body& other, Vec3 point, Vec3 normal, float friction, Vec3 share) {
  static_cast<physika::fracture::Glue*>(listener)->reaction(body, sub, r, f, m, &other, point, normal, friction, share);
}
JPH_NAMESPACE_END

namespace physika::fracture {
using namespace JPH;
Glue::Glue(PhysicsSystem& s, std::vector<BodyID>& i, const std::vector<PieceSetup>& r, float step)
    : sys(s), ids(i), records(r), dt(step) {}

size_t Glue::assemble(std::vector<LinkSetup>& joints,
                      const MassFor& mass_for) {
  if (joints.empty()) return 0;
  // Exclude entire mechanisms if any endpoint needs a separate Jolt joint.
  const Index n = ids.size();
  std::vector<Set> neighbors(n);
  std::vector<bool> excluded(n);
  Set queue;
  auto exclude = [&](Index i) {
    if (records[i].recorded() && !excluded[i]) {
      excluded[i] = true;
      queue.push_back(i);
    }
  };
  for (Index i = 0; i < n; ++i)
    if (records[i].sampled || records[i].locks) exclude(i);
  for (auto& j : joints)
    if (j.enabled) {
      Index a = j.a, b = j.b;
      auto &x = records[a], &y = records[b];
      if (j.type != "FIXED" || !j.breaking || !j.nocoll || x.kinematic || y.kinematic ||
          (x.recorded() && y.recorded() && x.mask != y.mask)) {
        exclude(a);
        exclude(b);
      } else if (x.recorded() && y.recorded()) {
        neighbors[a].push_back(b);
        neighbors[b].push_back(a);
      }
    }
  for (size_t k = 0; k < queue.size(); ++k)
    for (Index i : neighbors[queue[k]]) exclude(i);
  Set members;
  auto& bi = sys.GetBodyInterfaceNoLock();
  for (auto& j : joints)
    if (j.enabled) {
      Index a = j.a, b = j.b;
      if (!records[a].recorded()) std::swap(a, b);
      if (!records[a].recorded() || excluded[a] || excluded[b]) continue;
      if (pieces.empty()) pieces.resize(n);
      for (Index i : {a, b})
        if (records[i].recorded()) {
          auto& p = pieces[i];
          if (p.edges.empty()) {
            members.push_back(i);
            auto* body = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
            p.rest = body->GetBodyCreationSettings();
            p.center = body->GetCenterOfMassPosition();
            // Use the original tensor, before the motion solver diagonalizes
            // it and regularizes very small principal moments.
            auto mp = mass_for(p.rest.GetShape(), records[i].mass);
            p.rest.mMassPropertiesOverride = mp;
            mp.Rotate(Mat44::sRotation(p.rest.mRotation));
            p.inertia = mp.mInertia;
            bi.RemoveBody(ids[i]);
            bi.DestroyBody(ids[i]);
          }
          p.edges.push_back(bonds.size());
        }
      bonds.push_back({a, b, j.break_force() * dt, Vec(j.xf.p[0], j.xf.p[1], j.xf.p[2]), size_t(&j - joints.data())});
      if (j.force == 0) pieces[a].zero = true;
      j.enabled = 0;
    }
  if (!members.empty()) {
    for (auto& part : partition(members)) build(part, nullptr);
    resolved.resize(n);
    cast_shapes.resize(n);
    sys.SetContactListener(this);
  }
  return bonds.size();
}

std::vector<Glue::Set> Glue::partition(const Set& members) {
  std::vector<Set> children;
  for (Index i : members) pieces[i].depth = -1;
  for (Index start : members) {
    if (pieces[start].depth >= 0) continue;
    Set part{start};
    pieces[start].depth = 0;
    bool pinned = false;
    for (size_t k = 0; k < part.size(); ++k) {
      Index i = part[k];
      for (Index e : pieces[i].edges)
        if (bonds[e].live) {
          Index j = bonds[e].other(i);
          if (!records[j].recorded())
            pinned = true;
          else if (pieces[j].depth < 0) {
            pieces[j].depth = 0;
            part.push_back(j);
          }
        }
    }
    for (Index i : part) pieces[i].pinned = pinned;
    children.push_back(std::move(part));
  }
  return children;
}

void Glue::build(const Set& part, const Body* parent) {
  auto& bi = sys.GetBodyInterfaceNoLock();
  Index root = part.front();
  BodyCreationSettings s = pieces[root].rest;
  s.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;
  bool pinned = pieces[root].pinned;
  // Store compound geometry in the root's rest frame, including Jolt's
  // own shape-weighted centre. Never rotate an absolute world coordinate.
  Vec origin = s.mPosition;
  auto local = [&](Index i) {
    auto& r = pieces[i].rest;
    return (r.mPosition - origin) + r.mRotation * r.GetShape()->GetCenterOfMass();
  };
  // Determine point-set rank before the parallel axis theorem rounds
  // a collinear set's zero moment up to a tiny positive value.
  bool point_line = part.size() > 1;
  DVec3 direction = DVec3::sZero();
  if (part.size() > 1) {
    StaticCompoundShapeSettings compound;
    double mass = 0;
    DVec3 moment = DVec3::sZero();
    for (Index i : part) {
      auto& p = pieces[i];
      compound.AddShape(p.rest.mPosition - origin, p.rest.mRotation, p.rest.GetShape(), i);
      moment += DVec3(local(i)) * records[i].mass;
      mass += records[i].mass;
      s.mAllowSleeping &= p.rest.mAllowSleeping;
      if (p.rest.mMotionQuality == EMotionQuality::Discrete) s.mMotionQuality = EMotionQuality::Discrete;
    }
    Vec center(moment / mass);
    auto result = compound.Create();
    if (!result.IsValid()) throw std::runtime_error(result.GetError().c_str());
    s.SetShape(new OffsetCenterOfMassShape(result.Get(), center - result.Get()->GetCenterOfMass()));
    s.mRotation = Quat::sIdentity();
    if (s.GetShape()->GetInnerRadius() == 0) s.mMotionQuality = EMotionQuality::Discrete;
    s.mUseManifoldReduction = false;
    MassProperties total;
    total.mMass = mass;
    for (Index i : part) {
      auto& p = pieces[i];
      if (point_line) {
        DVec3 delta = DVec3(local(i)) - DVec3(local(root));
        if (direction == DVec3::sZero()) direction = delta;
        point_line = p.inertia.GetDiagonal3() == Vec3::sZero() &&
                     direction.Cross(delta) == DVec3::sZero();
      }
      MassProperties mp;
      mp.mMass = records[i].mass;
      mp.mInertia = p.inertia;
      p.arm = local(i) - center;
      mp.Translate(p.arm);
      total.mInertia += mp.mInertia;
    }
    total.mInertia(3, 3) = 1;
    s.mMassPropertiesOverride = total;
  }
  s.mNumVelocityStepsOverride = rigid::velocity_override(s.GetShape(), sys.GetPhysicsSettings().mNumVelocitySteps);
  if (part.size() == 1) pieces[root].arm = Vec::sZero();
  if (parent) {
    // Only a merged group uses the root's rest frame. A single mesh can
    // itself carry a center-of-mass offset.
    if (parent->GetShape() != pieces[parent->GetUserData()].rest.GetShape()) {
      Vec delta = (origin - pieces[parent->GetUserData()].rest.mPosition) -
                  parent->GetShape()->GetCenterOfMass();
      Vec arm = parent->GetRotation() * delta;
      s.mPosition = parent->GetCenterOfMassPosition() + arm;
      s.mRotation = (parent->GetRotation() * s.mRotation).Normalized();
      s.mLinearVelocity = parent->GetPointVelocityCOM(arm + s.mRotation * s.GetShape()->GetCenterOfMass());
    } else {
      s.mLinearVelocity = parent->GetLinearVelocity();
    }
    s.mAngularVelocity = parent->GetAngularVelocity();
  }
  if (pinned) {
    ++pinned_groups;
    s.mMotionType = EMotionType::Kinematic;
    s.mCollideKinematicVsNonDynamic = true;
    s.mMotionQuality = EMotionQuality::Discrete;
  }
  bool awake = parent || std::any_of(part.begin(), part.end(),
                                     [&](Index i) { return !records[i].deact || !records[i].start_deact; });
  // Removal of a transient upward load can expose an overload next step.
  pieces[root].check_weight = pinned && awake;
  pieces[root].zero =
      !parent && std::any_of(part.begin(), part.end(), [&](Index i) { return pieces[i].zero; });
  if (parent && parent->IsKinematic() && !pinned) {
    // Prescribed motion cannot transfer momentum through Jolt's solver.
    Vec impulse = Vec::sZero();
    for (Index i : part) impulse += pieces[i].release;
    s.mLinearVelocity += impulse / s.mMassPropertiesOverride.mMass;
  }
  for (Index i : part) {
    pieces[i].release = Vec::sZero();
    pieces[i].share = 0;
  }
  // A line of point fragments can have a singular tensor even when
  // none of the world-space diagonal entries are zero.
  Mat44 axes;
  Vec3 principal;
  auto& mass = s.mMassPropertiesOverride;
  bool singular = mass.DecomposePrincipalMomentsOfInertia(axes, principal) && principal.ReduceMin() <= 0;
  if (point_line) {
    singular = true;
    axes = Mat44::sIdentity();
    principal = Vec3::sZero();
    if (direction != DVec3::sZero()) {
      // Either sign describes the bond. Avoid the antiparallel case,
      // where a float dot product can lose a small tilt from -X.
      if (direction.GetX() < 0) direction = -direction;
      axes = Mat44::sRotation(Quat::sFromTo(Vec3::sAxisX(), Vec3(direction.Normalized())));
      float radial = mass.mInertia.GetDiagonal3().Dot(Vec3::sReplicate(.5f));
      principal = Vec3(0, radial, radial);
    }
  }
  if (singular) mass.mInertia = Mat44::sIdentity();
  BodyID id = bi.CreateAndAddBody(s, !pinned && awake ? EActivation::Activate : EActivation::DontActivate);
  if (id.IsInvalid()) throw std::runtime_error("cannot allocate fragment body");
  if (singular)
    rigid::set_principal(sys.GetBodyLockInterfaceNoLock().TryGetBody(id)->GetMotionProperties(),
                         mass.mMass, principal, axes.GetQuaternion());
  for (Index i : part) ids[i] = id;
  if (pinned || part.size() > 1) groups[root] = part;
}

void Glue::pose(Index i, const Body& body, RVec3& p, Quat& q) const {
  if (i >= pieces.size() || pieces[i].edges.empty() ||
      body.GetShape() == pieces[i].rest.GetShape())
    return;
  Vec offset = (pieces[i].rest.mPosition - pieces[body.GetUserData()].rest.mPosition) -
               body.GetShape()->GetCenterOfMass();
  p = body.GetCenterOfMassPosition() + q * offset;
  q = (q * pieces[i].rest.mRotation).Normalized();
}

Glue::Index Glue::leaf(const Body& a, SubShapeID sub) const {
  Index i = a.GetUserData();
  if (groups.count(i) && groups.at(i).size() > 1) {
    auto* offset = static_cast<const OffsetCenterOfMassShape*>(a.GetShape());
    auto* compound = static_cast<const CompoundShape*>(offset->GetInnerShape());
    SubShapeID rest;
    i = compound->GetSubShape(compound->GetSubShapeIndexFromID(sub, rest)).mUserData;
  }
  return i;
}

// A zero inverse moment represents a locked principal axis. Its spin
// contributes neither angular momentum nor rotational kinetic energy.
static Vec3 principal_momentum(Vec3 spin, Vec3 inverse) {
  Vec3 momentum = Vec3::sZero();
  for (int i = 0; i < 3; ++i)
    if (inverse[i] > 0) momentum.SetComponent(i, spin[i] / inverse[i]);
  return momentum;
}

static float kinetic(const Body& body) {
  if (!body.IsDynamic()) return 0;
  auto* mp = body.GetMotionProperties();
  float linear = body.GetLinearVelocity().LengthSq() / mp->GetInverseMass();
  // Jolt stores zero inverse inertia when all angular axes are locked.
  if (body.GetAngularVelocity() == Vec3::sZero()) return .5f * linear;
  Vec3 spin = (body.GetRotation() * mp->GetInertiaRotation()).Conjugated() * body.GetAngularVelocity();
  return .5f * (linear + spin.Dot(principal_momentum(spin, mp->GetInverseInertiaDiagonal())));
}

// Under guard. All discrete callbacks precede CCD, and all cast queries
// precede CCD resolution. Keep the earliest velocity sample for each body.
void Glue::remember(const Body& body) {
  Index i = body.GetUserData();
  if (incoming.count(i)) return;
  incoming.emplace(i, Motion{body.GetLinearVelocity() / body.GetMotionProperties()->GetInverseMass(),
                             kinetic(body), i});
}

void Glue::hit(Index i, const Body& a, const Body& b, Vec point, Vec normal, float speed, float restitution) {
  if (!groups.count(a.GetUserData()) || a.IsDynamic()) return;
  float closing = (b.GetPointVelocity(point) - a.GetPointVelocity(point)).Dot(normal);
  auto inverse_mass = [&](const Body& body) {
    if (!body.IsDynamic()) return 0.f;
    Vec arm = (point - body.GetCenterOfMassPosition()).Cross(normal);
    return body.GetMotionProperties()->GetInverseMass() + arm.Dot(body.GetInverseInertia().Multiply3x3(arm));
  };
  // Two prescribed motions have infinite effective mass. Use the
  // driver's authored momentum for failure, and entrain only the struck
  // material when it detaches from the fixed support.
  float impulse = b.IsDynamic() ? 0 : speed * records[b.GetUserData()].mass;
  bool bounce = b.IsDynamic() && closing > sys.GetPhysicsSettings().mMinVelocityForRestitution;
  float retained = bounce ? std::max(0.f, 1.f - restitution) : 1.f;
  float release = retained * speed / (1.f / records[i].mass + inverse_mass(b));
  std::lock_guard<std::mutex> lock(guard);
  if (release > 0 && b.IsDynamic()) remember(b);
  hits.push_back({Index(b.GetUserData()), i, physika_cast, normal, point, impulse, release});
}

void Glue::collect() {
  auto key3 = [](Vec v) { return std::make_tuple(v.GetX(), v.GetY(), v.GetZ()); };
  std::sort(reactions.begin(), reactions.end(), [&](const Reaction& a, const Reaction& b) {
    return std::make_tuple(a.piece, key3(a.force), key3(a.torque), key3(a.point), key3(a.normal), a.friction, key3(a.support)) <
           std::make_tuple(b.piece, key3(b.force), key3(b.torque), key3(b.point), key3(b.normal), b.friction, key3(b.support));
  });
  for (auto& r : reactions) {
    if (r.normal != Vec::sZero()) {
      auto* body = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[r.piece]);
      structures[body->GetUserData()].supports.push_back(r);
    }
    if (r.force == Vec::sZero() && r.torque == Vec::sZero()) continue;
    auto& p = pieces[r.piece];
    p.impact += r.force;
    p.torque += r.torque;
    p.loaded = true;
  }
  reactions.clear();
  if (hits.empty()) return;
  hits.erase(std::remove_if(hits.begin(), hits.end(), [&](const Hit& h) {
    return h.cast && !resolved[h.cast->GetUserData()];
  }), hits.end());
  auto key = [](const Hit& h) {
    return std::make_tuple(h.driver, h.piece, h.demand, h.normal.GetX(), h.normal.GetY(),
                           h.normal.GetZ(), h.release, h.point.GetX(), h.point.GetY(), h.point.GetZ());
  };
  std::sort(hits.begin(), hits.end(), [&](const Hit& a, const Hit& b) { return key(a) < key(b); });
  for (auto& h : hits) {
    auto& p = pieces[h.piece];
    if (!h.demand) continue;
    auto& body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[h.piece]);
    Vec f = h.demand * h.normal;
    p.loaded = true;
    p.impact += f;
    p.torque += (h.point - body.GetCenterOfMassPosition() - p.arm).Cross(f);
  }
}

// Only detached leaves participate. Opposite requests can cancel in the
// momentum sum while both still cost energy. Apportion a leaf's mass among
// its drivers so their combined impulse stays within their energy budgets.
void Glue::release() {
  hits.erase(std::remove_if(hits.begin(), hits.end(), [&](const Hit& h) {
    return h.release == 0 || pieces[h.piece].pinned;
  }), hits.end());
  if (hits.empty()) return;
  for (auto& h : hits) pieces[h.piece].share += h.release;
  // Sum changes over each connected set of dynamic contacts. Internal
  // transfers cancel, leaving only what the set actually surrendered.
  auto root = [&](Index i) {
    while (incoming.at(i).parent != i) {
      auto& parent = incoming.at(i).parent;
      parent = incoming.at(parent).parent;
      i = parent;
    }
    return i;
  };
  for (auto& e : exchanges) {
    if (e.cast && !resolved[e.cast->GetUserData()]) continue;
    Index a = root(e.a), b = root(e.b);
    incoming.at(std::max(a, b)).parent = std::min(a, b);
  }
  for (auto& h : hits) {
    if (!incoming.count(h.driver)) continue;
    auto& budget = incoming.at(root(h.driver));
    budget.requested += h.release * h.normal;
    budget.cost += .5 * h.release * pieces[h.piece].share / records[h.piece].mass;
  }
  // RigidSetup order fixes the floating-point reduction across worker counts.
  for (auto& [i, before] : incoming) {
    auto& budget = incoming.at(root(i));
    if (budget.cost == 0) continue;
    auto& body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
    budget.delta += before.momentum - body.GetLinearVelocity() / body.GetMotionProperties()->GetInverseMass();
    budget.lost += before.energy - kinetic(body);
  }
  for (auto& h : hits) {
    double scale = 1;
    if (incoming.count(h.driver)) {
      auto& budget = incoming.at(root(h.driver));
      scale = std::min(scale, std::sqrt(std::max(0., budget.lost) / budget.cost));
      double requested = budget.requested.Length();
      if (requested > 0) scale = std::min(scale, budget.delta.Length() / requested);
    }
    pieces[h.piece].release += float(scale * h.release) * h.normal;
  }
}

static dust::XYZ xyz(Vec3 v) { return {v.GetX(), v.GetY(), v.GetZ()}; }

void Glue::enable_dust(const std::vector<LinkSetup>& joints) {
  resolved.resize(records.size());
  cast_shapes.resize(records.size());
  fragments.resize(records.size());
  for (const auto& j : joints)
    if (j.type == "FIXED" && j.enabled && j.breaking)
      for (auto i : {j.a, j.b})
        mark_fragment(i);
  sys.SetContactListener(this);
}

void Glue::fail(Index edge) {
  bonds[edge].live = false;
  {
    if (ruptures.size() >= event_limit) throw BudgetError("bake.events", 0, "dust exceeds 262144 ruptures, reduce the number of breakable bonds");
    ruptures.push_back(edge);
  }
}

void Glue::rupture(Vec point, Index i, Index j, size_t link, bool emit, float impulse) {
  auto& locks = sys.GetBodyLockInterfaceNoLock();
  auto& a = *locks.TryGetBody(ids[i]);
  auto& b = *locks.TryGetBody(ids[j]);
  // Material belongs to the bonded leaf, even after rebuilding compounds.
  if (!records[i].recorded() || (records[j].recorded() && !records[i].chip_material))
    std::swap(i, j);
  Vec va = a.GetPointVelocity(point), vb = b.GetPointVelocity(point);
  dust::Event event{xyz(point), xyz((va + vb) * .5f), (va - vb).Length(), 1.f, -1, records[i].chip_material};
  event.a = i;
  event.b = j;
  event.link = link;
  event.impulse = impulse;
  event.relative = xyz(ids[i] == a.GetID() ? va-vb : vb-va);
  emit_break(std::move(event), emit);
}

void Glue::emit_break(dust::Event event, bool emit) {
  auto &out = emit ? events : reports;
  if (out.size() >= event_limit) throw BudgetError("bake.events", 0, "dust exceeds 262144 events per frame, reduce fragment count or stagger impacts across frames");
  event.birth = step_end;
  out.push_back(std::move(event));
}

// Jolt calls these methods on pool threads. Report allocation failures
// on the solver thread once the update has joined all contact jobs.
void Glue::capture_error() {
  std::lock_guard<std::mutex> lock(guard);
  if (!callback_error) callback_error = std::current_exception();
}

void Glue::OnContactAdded(const Body& a, const Body& b, const ContactManifold& m, ContactSettings& s) try {
  Index i = leaf(a, m.mSubShapeID1), j = leaf(b, m.mSubShapeID2);
  s.mCombinedFriction = combined_friction(records[i].friction, records[j].friction);
  s.mCombinedRestitution = records[i].restitution * records[j].restitution;
  // Dynamic contacts can pass the same striker's energy on to other
  // bodies. Track those exchanges even if neither endpoint is glued.
  if (pinned_groups && a.IsDynamic() && b.IsDynamic()) {
    std::lock_guard<std::mutex> lock(guard);
    remember(a);
    remember(b);
    exchanges.push_back({Index(a.GetUserData()), Index(b.GetUserData()), physika_cast});
  }
  bool glued = groups.count(a.GetUserData()) || groups.count(b.GetUserData());
  bool dusting = !fragments.empty() && (fragments[i] || fragments[j]);
  if (!glued && !dusting) return;
  // Evaluate effective mass and rebound at the patch centroid. Average
  // compressive speeds over the whole manifold so that a rotating edge
  // carries load without a jump when another edge starts closing.
  Vec offset = Vec::sZero();
  float sum = 0, bias = std::min(m.mPenetrationDepth, 0.f) / dt;
  for (Vec v : m.mRelativeContactPointsOn2) {
    Vec point = m.mBaseOffset + v;
    float closing = (a.GetPointVelocity(point) - b.GetPointVelocity(point)).Dot(m.mWorldSpaceNormal);
    sum += std::max(0.f, closing + bias);
    offset += v;
  }
  float count = float(m.mRelativeContactPointsOn2.size());
  Vec p = m.mBaseOffset + offset / count;
  if (dusting && (sum > 0 || m.mPenetrationDepth >= 0)) {
    Vec va = a.GetPointVelocity(p), vb = b.GetPointVelocity(p);
    Vec slip = va - vb;
    slip -= slip.Dot(m.mWorldSpaceNormal) * m.mWorldSpaceNormal;
    float impact = sum / count;
    float scrape = std::max(0.f, slip.Length() - .8f);
    float amount = std::min(2.f, .18f * std::max(0.f, impact - 1.4f) + scrape * dt * .45f);
    if (amount > 0) {
      std::lock_guard<std::mutex> lock(guard);
      // Never throw through a Jolt worker callback.
      if (events.size() + cast_dust.size() >= event_limit) {
        overflow = true;
        return;
      }
      dust::Event event{xyz(p), xyz((va + vb) * .5f), std::max(impact, scrape), amount,
                        impact, records[fragments[i] ? i : j].chip_material, step_start, i, j};
      event.relative = xyz(va-vb);
      event.normal = xyz(m.mWorldSpaceNormal);
      // A flush patch can seal its centroid. Distribute dust around
      // the rim without multiplying impact events or chip counts.
      // A two-sided sheet has no intrinsic outward direction. Take
      // samples on the sheet itself and step toward the incident body,
      // independent of manifold order and the triangle winding.
      SubShapeID remainder;
      auto sheet = [&](const Body& body, SubShapeID sub) {
        return body.GetShape()->GetLeafShape(sub, remainder)->GetSubType() == EShapeSubType::Mesh;
      };
      bool first = sheet(a, m.mSubShapeID1);
      bool second = sheet(b, m.mSubShapeID2);
      if (count > 1 || first || second) {
        auto &points = first ? m.mRelativeContactPointsOn1 : m.mRelativeContactPointsOn2;
        Vec incident = first ? m.mWorldSpaceNormal : -m.mWorldSpaceNormal;
        event.rim.reserve(points.size());
        for (Vec v : points) {
          Vec source = m.mBaseOffset + v;
          if (first || second) source = dust::separated(source, incident, dust::skin);
          event.rim.push_back(xyz(source));
        }
      }
      if (physika_cast)
        cast_dust.emplace_back(physika_cast->GetUserData(), std::move(event));
      else
        events.push_back(std::move(event));
    }
  }
  if (!glued || sum <= 0) return;
  hit(i, a, b, p, -m.mWorldSpaceNormal, sum / count, s.mCombinedRestitution);
  hit(j, b, a, p, m.mWorldSpaceNormal, sum / count, s.mCombinedRestitution);
} catch (...) {
  capture_error();
}

void Glue::reaction(const Body& body, SubShapeID sub, Vec r, Vec f, Vec spin,
                    const Body* other, Vec point, Vec normal, float friction, Vec share, std::optional<float> cast_speed) try {
  Index index = body.GetUserData();
  if (records[index].impact && other && f.LengthSq() > 0) {
    Index j = other->GetUserData();
    // Discrete contacts use the incoming motion before gravity and support
    // impulses. The cast solver supplies its own velocity immediately before
    // resolution, after any earlier collisions in this step.
    float approach = cast_speed ? *cast_speed :
        (before[j].at(other->GetRotation() * point) - before[index].at(body.GetRotation() * r)).Dot(normal);
    float pressure = f.Dot(normal);
    if (approach > 0 && pressure > 0) {
      float bounce = approach > sys.GetPhysicsSettings().mMinVelocityForRestitution ?
          body.GetRestitution() * other->GetRestitution() : 0;
      float work = .5f * pressure * approach / (1 + bounce);
      std::lock_guard<std::mutex> lock(guard);
      strikes.push_back({index, j, r + body.GetShape()->GetCenterOfMass(), normal, pressure,
                         work * std::max(0.f, 1 - bounce*bounce),
                         2 * other->GetShape()->GetLocalBounds().GetExtent().ReduceMax()});
    }
  }
  auto it = groups.find(body.GetUserData());
  if (it == groups.end()) return;
  // Use the same coplanarity tolerance as manifold generation. An
  // unloaded point further away is speculative. Velocity solves for
  // other contacts can still be in flight, so only read geometry here.
  bool support = !cast_speed && other && other->IsStatic() && body.IsDynamic() && it->second.size() > 1;
  if (support && share == Vec::sZero()) {
    Vec gap = Vec(body.GetCenterOfMassPosition() - other->GetCenterOfMassPosition()) +
              (body.GetRotation() * r - other->GetRotation() * point);
    support = normal.Dot(gap) <= sys.GetPhysicsSettings().mManifoldTolerance;
  }
  if (!support && f.LengthSq() == 0 && spin.LengthSq() == 0) return;
  Index i = leaf(body, sub);
  if (it->second.size() == 1) r = body.GetRotation() * r;
  else {
    Quat q = body.GetRotation().Conjugated();
    f = q * f;
    spin = q * spin;
    if (support) {
      normal = q * normal;
      share = q * share;
    }
  }
  Vec m = (r - pieces[i].arm).Cross(f) + spin;
  std::lock_guard<std::mutex> lock(guard);
  reactions.push_back({i, f, m, r, support ? normal : Vec::sZero(), friction, share});
} catch (...) {
  capture_error();
}

// A rigid compound has only six equations of motion. Parallel bearings can
// exchange load without changing any of them. A sequential impulse solver
// may put the entire reaction on one bearing, creating fictitious bending
// in the connecting material. Choose the distribution that minimizes the
// squared residual moments at the members' joint centroids. Keep the exact
// resultant on the rigid body and constrain each reaction to its friction cone.
void Glue::balance_supports(const std::vector<Reaction>& contacts,
                            std::vector<Equilibrium::Vector>& loads) {
  struct Bearing {
    Index row;
    DVec3 center = DVec3::sZero(), moment = DVec3::sZero();
    double scale = 0;
  };
  struct Point {
    size_t bearing;
    DVec3 arm, normal, force, dual = DVec3::sZero();
  };
  std::vector<Bearing> bearings;
  std::vector<Point> points;
  points.reserve(contacts.size());
  double magnitude = 0;
  for (const auto& c : contacts) {
    auto& p = pieces[c.piece];
    Index row = Index(p.depth);
    if (bearings.empty() || bearings.back().row != row) {
      Bearing b{row};
      double weight = 0;
      for (Index e : p.edges) if (bonds[e].live) {
        b.center += DVec3(bonds[e].anchor - p.center) * double(bonds[e].limit);
        weight += bonds[e].limit;
      }
      b.center /= weight;
      bearings.push_back(b);
    }
    auto& b = bearings.back();
    DVec3 arm = DVec3(c.point) - DVec3(p.arm) - b.center;
    b.scale += arm.LengthSq();
    points.push_back({bearings.size()-1, arm, DVec3(c.normal).Normalized(), DVec3(c.support)});
    magnitude += points.back().force.LengthSq();
  }
  if (magnitude == 0) return;

  // Decide determinacy at bearing scale, not by counting the corners
  // Jolt happened to put in each manifold. A normal resultant through
  // each member's contact centroid gives one column of the wrench map.
  // Three non-collinear bearings under a slab have unique reactions.
  if (bearings.size() <= 6) {
    struct Wrench { DVec3 force, torque; };
    std::vector<Wrench> independent;
    size_t j = 0;
    for (size_t i = 0; i < bearings.size(); ++i) {
      DVec3 f = DVec3::sZero(), m = DVec3::sZero();
      while (j < points.size() && points[j].bearing == i) {
        f += points[j].normal;
        m += (DVec3(contacts[j].point) - DVec3(contacts.front().point)).Cross(points[j].normal);
        ++j;
      }
      double size = f.LengthSq() + m.LengthSq();
      for (auto& w : independent) {
        double dot = f.Dot(w.force) + m.Dot(w.torque);
        f -= dot * w.force;
        m -= dot * w.torque;
      }
      double norm = f.LengthSq() + m.LengthSq();
      if (norm <= DBL_EPSILON * size) break;
      independent.push_back({f / std::sqrt(norm), m / std::sqrt(norm)});
    }
    if (independent.size() == bearings.size()) return;
  }

  // Orthonormalize the three force and three moment rows. Removing these
  // components from any increment preserves the body's impulse and torque,
  // including when collinear points make the rows dependent.
  size_t n = contacts.size();
  std::vector<std::vector<DVec3>> basis;
  for (int d = 0; d < 6; ++d) {
    DVec3 axis = DVec3::sZero();
    axis.SetComponent(d % 3, 1);
    std::vector<DVec3> v;
    v.reserve(n);
    for (auto& c : contacts)
      v.push_back(d < 3 ? axis : axis.Cross(DVec3(c.point) - DVec3(contacts.front().point)));
    double length = 0;
    for (auto& value : v) length += value.LengthSq();
    for (auto& row : basis) {
      double dot = 0;
      for (size_t j = 0; j < n; ++j) dot += row[j].Dot(v[j]);
      for (size_t j = 0; j < n; ++j) v[j] -= dot * row[j];
    }
    double norm = 0;
    for (auto& value : v) norm += value.LengthSq();
    if (norm <= DBL_EPSILON * length) continue;
    for (auto& value : v) value /= std::sqrt(norm);
    basis.push_back(std::move(v));
  }

  // Davis-Yin splitting: gradient step on bending, projection onto Coulomb
  // cones, then projection onto force and moment balance. Sum of squared
  // arms bounds the moment gradient's Lipschitz constant on each member.
  double scale = 0;
  for (auto& b : bearings) scale = std::max(scale, b.scale);
  if (scale == 0) return;
  std::vector<DVec3> delta(n);
  for (int iteration = 0; iteration < 128; ++iteration) {
    for (auto& b : bearings) {
      auto& v = loads[b.row];
      b.moment = DVec3(v[3], v[4], v[5]) - b.center.Cross(DVec3(v[0], v[1], v[2]));
    }
    double change = 0;
    for (size_t j = 0; j < n; ++j) {
      auto& p = points[j];
      auto& b = bearings[p.bearing];
      DVec3 trial = p.force - p.dual;
      trial -= b.moment.Cross(p.arm) / scale;
      double normal = trial.Dot(p.normal), mu = contacts[j].friction;
      DVec3 tangent = trial - normal * p.normal;
      double shear = tangent.Length();
      if (shear > mu * normal || normal < 0) {
        double pressure = (normal + mu * shear) / (1 + mu * mu);
        trial = pressure > 0 ? pressure * (p.normal + (mu / shear) * tangent) : DVec3::sZero();
      }
      change += (trial - p.force).LengthSq();
      p.dual += trial - p.force;
      delta[j] = p.dual;
    }
    for (auto& row : basis) {
      double dot = 0;
      for (size_t j = 0; j < n; ++j) dot += row[j].Dot(delta[j]);
      for (size_t j = 0; j < n; ++j) delta[j] -= dot * row[j];
    }
    for (size_t j = 0; j < n; ++j) {
      auto& p = points[j];
      auto& b = bearings[p.bearing];
      p.dual -= delta[j];
      p.force += delta[j];
      DVec3 torque = (p.arm + b.center).Cross(delta[j]);
      for (int d = 0; d < 3; ++d) {
        loads[b.row][d] += delta[j][d];
        loads[b.row][d+3] += torque[d];
      }
    }
    if (change <= DBL_EPSILON * magnitude) break;
  }
}

int Glue::load(const Set& part) {
  Index root = part.front(), n = Index(part.size());
  bool pinned = pieces[root].pinned;
  auto& structure = structures[root];
  // A free cluster has a null translation. Fix one multiplier to zero.
  Index ground = pinned ? n : n - 1;
  auto index = [&](Index i) { return records[i].recorded() ? Index(pieces[i].depth) : ground; };
  if (structure.edges.empty() && structure.tips.empty()) {
    for (Index k = 0; k < n; ++k) pieces[part[k]].depth = k;
    // Static condensation of a leaf needs no matrix arithmetic: the
    // entire wrench passes through its only remaining connection. This
    // avoids subtracting huge, almost equal displacements on long beams.
    Set degree(ground + 1), last(ground + 1), queue;
    int zero = 0;
    for (Index i : part)
      for (Index e : pieces[i].edges) {
        auto& b = bonds[e];
        if (!b.live || b.a != i) continue;
        if (!b.limit) {
          fail(e);
          ++zero;
          continue;
        }
        for (Index k : {index(i), index(b.b)}) {
          ++degree[k];
          last[k] ^= e;
        }
      }
    if (zero) return zero;
    for (Index k = 0; k < ground; ++k)
      if (degree[k] == 1) queue.push_back(k);
    for (size_t q = 0; q < queue.size(); ++q) {
      Index k = queue[q], e = last[k], i = part[k];
      structure.tips.emplace_back(i, e);
      degree[k] = 0;
      Index j = index(bonds[e].other(i));
      last[j] ^= e;
      if (--degree[j] == 1 && j != ground) queue.push_back(j);
    }
    // Take moments about the stiffness centroid of the remaining
    // anchors. At a remote common pin this removes the entire lever
    // before forming B^T K B, preserving small rotational stiffness.
    for (Index i : part) {
      auto& p = pieces[i];
      p.reference = p.center;
      if (!degree[index(i)]) continue;
      DVec3 sum = DVec3::sZero();
      double weight = 0;
      for (Index e : p.edges) {
        const auto& b = bonds[e];
        if (!b.live || !degree[index(b.other(i))]) continue;
        sum += DVec3(b.anchor) * double(b.limit);
        weight += b.limit;
      }
      if (weight > 0) p.reference = Vec(sum / weight);
    }
    Equilibrium::Graph graph(ground);
    for (Index i : part)
      for (Index e : pieces[i].edges) {
        auto& b = bonds[e];
        if (!b.live || b.a != i) continue;
        Index a = index(i), c = index(b.b);
        if (!degree[a] || !degree[c]) continue;
        structure.edges.push_back(e);
        auto radius = [&](Index j) {
          auto& I = pieces[j].inertia;
          return (I(0,0) + I(1,1) + I(2,2)) / (6 * records[j].mass);
        };
        b.radius2 = radius(i);
        Vec rb = Vec::sZero();
        if (records[b.b].recorded()) {
          b.radius2 = std::min(b.radius2, radius(b.b));
          rb = b.anchor - pieces[b.b].reference;
        }
        Equilibrium::connect(graph, a, c, b.anchor - pieces[i].reference, rb, b.limit, b.radius2);
      }
    structure.balance.factor(graph);
  }

  // D'Alembert balance in the undeformed frame. Uniform gravity cancels
  // exactly for a free group. Subtract rigid translation and rotation,
  // including each piece's own rotational inertia, from contact impulses.
  Vec uniform = dt * sys.GetGravity(), alpha = Vec::sZero(), omega = Vec::sZero();
  if (!pinned) {
    auto& body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[root]);
    auto& mp = *body.GetMotionProperties();
    Vec total = Vec::sZero(), moment = Vec::sZero();
    for (Index i : part) {
      auto& p = pieces[i];
      total += p.impact;
      moment += p.torque + p.arm.Cross(p.impact);
    }
    uniform = -mp.GetInverseMass() * total;
    Quat axes = mp.GetInertiaRotation();
    omega = body.GetRotation().Conjugated() * body.GetAngularVelocity();
    // Euler's equation for the whole group must include the same
    // gyroscopic term as the member balances. Otherwise the arbitrary
    // reference node carries a spurious couple during off-axis spin.
    Vec inverse = mp.GetInverseInertiaDiagonal();
    Vec angularMomentum = axes * principal_momentum(axes.Conjugated() * omega, inverse);
    moment -= dt * omega.Cross(angularMomentum);
    alpha = axes * (inverse * (axes.Conjugated() * moment));
  }
  std::vector<Equilibrium::Vector> x(ground + 1);
  for (Index i : part) {
    auto& p = pieces[i];
    Vec radial = dt * omega.Cross(omega.Cross(p.arm));
    Vec f = p.impact + records[i].mass * (uniform - alpha.Cross(p.arm) - radial);
    Vec m = p.torque - p.inertia.Multiply3x3(alpha) - dt * omega.Cross(p.inertia.Multiply3x3(omega));
    x[index(i)] = {f[0], f[1], f[2], m[0], m[1], m[2]};
  }
  auto& supports = structure.supports;
  if (!supports.empty() && supports.front().piece != supports.back().piece)
    balance_supports(supports, x);
  int count = 0;
  auto check = [&](Index e, Vec f, Vec m) {
    auto& b = bonds[e];
    auto& p = pieces[b.a];
    Vec axis = (records[b.b].recorded() ? pieces[b.b].center : b.anchor) - p.center;
    Vec normal = axis.NormalizedOr(Vec::sZero());
    float compression = f.Dot(normal);
    Vec gradient = m.Cross(normal);
    // Z/A = h/6 for a rectangular section. Infer h from the second
    // moment of the thinner adjoining piece along the stress gradient.
    auto depth = [&](Index i, Vec u) {
      auto& I = pieces[i].inertia;
      float trace = I(0,0) + I(1,1) + I(2,2);
      return std::sqrt(std::max(0.f, 12 * (.5f * trace - u.Dot(I.Multiply3x3(u))) / records[i].mass));
    };
    Vec u = gradient.NormalizedOr(Vec::sAxisZ());
    float h = depth(b.a, u);
    if (records[b.b].recorded()) h = std::min(h, depth(b.b, u));
    float bend = 6 * (axis.LengthSq() == 0 ? m.Length() : gradient.Length()) / std::max(h, 1.e-6f);
    float tension = std::max(0.f, bend - compression);
    float shear2 = (f - normal * compression).LengthSq();
    // Equivalent circular section, J/A = r²/2. Match the transverse
    // polar second moment, taking the smaller section at the joint.
    float twist = m.Dot(normal);
    if (twist != 0) {
      auto polar = [&](Index i) {
        return normal.Dot(pieces[i].inertia.Multiply3x3(normal)) / records[i].mass;
      };
      float gyration2 = polar(b.a);
      if (records[b.b].recorded()) gyration2 = std::min(gyration2, polar(b.b));
      shear2 += 2 * twist * twist / std::max(gyration2, 1.e-12f);
    }
    if (tension * tension + shear2 >= 1) {
      fail(e);
      ++count;
    }
  };
  for (auto [i, e] : structure.tips) {
    auto& b = bonds[e];
    Index j = b.other(i);
    auto& v = x[index(i)];
    DVec3 f(v[0], v[1], v[2]), m(v[3], v[4], v[5]);
    double scale = (i == b.a ? 1. : -1.) / b.limit;
    check(e, Vec(f * scale), Vec((m + DVec3(pieces[i].center - b.anchor).Cross(f)) * scale));
    if (index(j) == ground) continue;
    m += DVec3(pieces[i].center - pieces[j].center).Cross(f);
    auto& y = x[index(j)];
    for (int k = 0; k < 3; ++k) {
      y[k] += f[k];
      y[3+k] += m[k];
    }
  }
  for (Index k = 0; k < ground; ++k) {
    auto& p = pieces[part[k]];
    auto& v = x[k];
    DVec3 shift = DVec3(p.center - p.reference).Cross(DVec3(v[0], v[1], v[2]));
    for (int j = 0; j < 3; ++j) v[3+j] += shift[j];
  }
  structure.balance.solve(x);
  for (Index e : structure.edges) {
    auto& b = bonds[e];
    // Stiffness scales with bonded area, as does the force limit. Their
    // ratio cancels, so the displacement jump is already normalized.
    auto at = [&](Index j) {
      return Equilibrium::arm(b.anchor - pieces[j].reference).apply(x[index(j)]);
    };
    auto a = at(b.a), c = records[b.b].recorded() ? at(b.b) : Equilibrium::Vector{};
    check(e, Vec(a[0]-c[0], a[1]-c[1], a[2]-c[2]),
          b.radius2 * Vec(a[3]-c[3], a[4]-c[4], a[5]-c[5]));
  }
  return count;
}

void Glue::rebuild(const Set& dirty, bool restoring) {
  auto& bi = sys.GetBodyInterfaceNoLock();
  std::vector<std::vector<Set>> children;
  for (Index root : dirty) {
    if (pieces[root].pinned) --pinned_groups;
    children.push_back(partition(groups.at(root)));
    structures.erase(root);
    groups.erase(root);
  }
  if (!restoring) release();
  for (size_t k = 0; k < dirty.size(); ++k) {
    Index root = dirty[k];
    // Removing an active body deactivates it and clears both velocities.
    Vec linear, angular;
    bi.GetLinearAndAngularVelocity(ids[root], linear, angular);
    bi.RemoveBody(ids[root]);
    Body* parent = bi.UnassignBodyID(ids[root]);
    parent->SetLinearVelocity(linear);
    parent->SetAngularVelocity(angular);
    for (auto& child : children[k]) build(child, parent);
    bi.DestroyBodyWithoutID(parent);
  }
}

void Glue::topology(core::Checkpoint& io) {
  // Later authored edits can change eligibility for clustering at admission.
  // Check the original bonds before interpreting any saved edge indices.
  io.match(bonds.size());
  for (auto& bond : bonds) io.match(bond.link);
  io(split_log);
}

// Glue rebuilds and impact cuts share Jolt's body ID allocator. Each cut
// appends records, so the record count orders both kinds of splits.
void Glue::restore_splits(size_t& i) {
  while (i < split_log.size() && split_log[i] == records.size()) {
    ++i;
    auto edges = split_log.at(i++);
    while (edges--) {
      auto& bond = bonds.at(split_log.at(i++));
      core::Checkpoint::require(bond.live);
      bond.live = false;
    }
    auto count = split_log.at(i++);
    core::Checkpoint::require(count <= split_log.size() - i);
    Set dirty(split_log.begin() + i, split_log.begin() + i + count);
    for (auto root : dirty) core::Checkpoint::require(groups.count(root));
    rebuild(dirty, true);
    i += count;
  }
}

void Glue::checkpoint(core::Checkpoint& io) {
  for (auto& piece : pieces) {
    io(piece.check_weight);
    io(piece.zero);
    io(piece.release);
    io(piece.share);
  }
  io.array(fragments.data(), fragments.size());
}

int Glue::advance() {
  if (callback_error) std::rethrow_exception(callback_error);
  if (overflow) throw BudgetError("bake.events", 0, "dust exceeds 262144 events per frame, reduce fragment count or stagger impacts across frames");
  for (auto& [root, structure] : structures) structure.supports.clear();
  collect();
  for (auto& [i, event] : cast_dust)
    if (resolved[i]) events.push_back(std::move(event));
  cast_dust.clear();
  Set dirty;
  int broken = 0;
  for (auto& [root, part] : groups) {
    bool impact =
        std::any_of(part.begin(), part.end(), [&](Index i) { return pieces[i].loaded; });
    if (!impact && !pieces[root].check_weight && !pieces[root].zero) {
      // A detached rotating group can still be in centrifugal tension.
      auto* body = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[root]);
      if (pieces[root].pinned || body->GetAngularVelocity().LengthSq() == 0) continue;
    }
    int before = broken;
    broken += load(part);
    pieces[root].check_weight = pieces[root].pinned && impact && sys.GetGravity().LengthSq() > 0;
    for (Index i : part) {
      pieces[i].impact = Vec::sZero();
      pieces[i].torque = Vec::sZero();
      pieces[i].loaded = false;
    }
    if (before != broken) dirty.push_back(root);
  }
  if (broken) {
    std::sort(dirty.begin(), dirty.end());
    split_log.push_back(Index(records.size()));
    split_log.push_back(Index(ruptures.size()));
    split_log.insert(split_log.end(), ruptures.begin(), ruptures.end());
    split_log.push_back(Index(dirty.size()));
    split_log.insert(split_log.end(), dirty.begin(), dirty.end());
    rebuild(dirty, false);
  }
  hits.clear();
  exchanges.clear();
  incoming.clear();
  std::fill(resolved.begin(), resolved.end(), false);
  for (Index e : ruptures) {
    auto& bond = bonds[e];
    auto& locks = sys.GetBodyLockInterfaceNoLock();
    auto& a = *locks.TryGetBody(ids[bond.a]);
    Vec p = a.GetPosition();
    Quat q = a.GetRotation();
    pose(bond.a, a, p, q);
    const auto& rest = pieces[bond.a].rest;
    Vec local = rest.mRotation.Conjugated() * (bond.anchor - rest.mPosition);
    rupture(p + q * local, bond.a, bond.b, bond.link, !fragments.empty());
  }
  ruptures.clear();
  return broken;
}
}  // namespace physika::fracture
