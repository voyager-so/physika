// SPDX-License-Identifier: MIT OR Apache-2.0
#include "glue.h"
#include "pressure.h"
#include <Jolt/Geometry/OrientedBox.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/CollideShape.h>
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
                      Vec3 ra, Vec3 rb, Vec3 impulse, Vec3 normal, float approach, Vec3 point, Vec3 relative, float fraction) {
  auto& glue = *static_cast<physika::fracture::Glue*>(listener);
  auto first = glue.confirm(a.GetUserData());
  if (!glue.patch(a, first, b, sub, point, relative, normal, -impulse, fraction)) return;
  glue.reaction(a, first, sub, a.GetRotation().Conjugated() * ra, impulse, Vec3::sZero(), &b, Vec3::sZero(), -normal, 0, Vec3::sZero(), approach);
  glue.reaction(b, sub, first, b.GetRotation().Conjugated() * rb, -impulse, Vec3::sZero(), &a, Vec3::sZero(), normal, 0, Vec3::sZero(), approach);
}
bool physika_needs_manifold(ContactListener* listener) {
  return static_cast<physika::fracture::Glue*>(listener)->needs_manifold();
}
bool physika_touch(ContactListener* listener, const Body& a, SubShapeID sa, const Body& b, SubShapeID sb,
                   float gap, uint32& i, uint32& j, bool& reactions) {
  return static_cast<physika::fracture::Glue*>(listener)->touch(a, sa, b, sb, gap, i, j, reactions);
}
bool physika_initial(ContactListener* listener, const Body& a, const Body& b) {
  auto& glue = *static_cast<physika::fracture::Glue*>(listener);
  return glue.initial(a.GetUserData()) && glue.initial(b.GetUserData());
}
void physika_onset(ContactListener* listener, const Body& a, uint32 i, const Body& b, uint32 j,
                   Vec3 ra, Vec3 rb, Vec3 normal, Vec3 impulse, bool initial,
                   SubShapeID sa, SubShapeID sb, const Vec3* corners, uint32 count) {
  static_cast<physika::fracture::Glue*>(listener)->onset(a, i, b, j, ra, rb, normal, impulse, -1, initial, sa, sb, corners, count);
}
void physika_reaction(ContactListener* listener, const Body& body, SubShapeID sub, SubShapeID other_sub, Vec3 r, Vec3 f, Vec3 m,
                      const Body& other, Vec3 point, Vec3 normal, float friction, Vec3 share, float area, Vec3 centroid) {
  static_cast<physika::fracture::Glue*>(listener)->reaction(body, sub, other_sub, r, f, m, &other, point, normal, friction, share, {}, area, centroid);
}
JPH_NAMESPACE_END

namespace physika::fracture {
using namespace JPH;
Glue::Glue(PhysicsSystem& s, std::vector<BodyID>& i, const std::vector<PieceSetup>& r, const Settings& settings, bool impact)
    : sys(s), ids(i), records(r), contact(settings.contact), has_impact(impact), dt(settings.step_seconds()) {
  track_impacts();
}

size_t Glue::assemble(std::vector<LinkSetup>& joints, const MassFor& mass_for) {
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
  auto frame = [&](Index i, const Xform& xf, Vec origin) {
    const auto& body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
    return Mat44::sRotationTranslation(body.GetRotation(), body.GetPosition() - origin) *
           Mat44::sRotationTranslation(Quat(xf.q[0], xf.q[1], xf.q[2], xf.q[3]).Normalized(),
                                       Vec(xf.p[0], xf.p[1], xf.p[2]));
  };
  std::vector<Vec> anchors(joints.size());
  std::vector<const LinkSetup*> incident(n);
  for (auto& j : joints)
    if (j.enabled) {
      Index a = j.a, b = j.b;
      auto& anchor = anchors[&j - joints.data()];
      anchor = Vec(j.xf.p[0], j.xf.p[1], j.xf.p[2]);
      bool aligned = !j.local_frames;
      if (j.independent_limits) {
        // Compare in the dynamic endpoint's frame of translation. Adding
        // a small local offset to a remote world origin loses the lever.
        Vec origin = sys.GetBodyInterfaceNoLock().GetPosition(ids[records[a].recorded() ? a : b]);
        if (j.local_frames) {
          auto left = frame(a, j.xf, origin), right = frame(b, j.frame_b, origin);
          anchor = left.GetTranslation();
          aligned = left.IsClose(right, 1.e-12f);
        } else {
          anchor -= origin;
        }
      }
      // A material bond and a structural weld use different cast clocks.
      // Treat mixed mechanisms as separate bodies regardless of link order.
      for (Index i : {a, b}) {
        if (incident[i] && incident[i]->independent_limits != j.independent_limits) exclude(i);
        incident[i] = &j;
      }
      auto &x = records[a], &y = records[b];
      bool material = j.breaking && !std::isfinite(j.torque);
      if (j.type != "FIXED" || !aligned || (!j.independent_limits && !material) ||
          !j.nocoll || x.kinematic || y.kinematic ||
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
            p.structural = j.independent_limits;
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
      size_t link = &j - joints.data();
      // Structural limits are failure thresholds, not stiffnesses.
      bonds.push_back({a, b, j.independent_limits ? 1.f : j.break_force(), anchors[link], link,
                       j.force, j.torque, j.independent_limits});
      if (j.force == 0 || j.torque == 0) pieces[a].zero = true;
      j.enabled = 0;
    }
  if (!members.empty()) {
    for (auto& part : partition(members)) build(part, nullptr);
    reactions.resize(n);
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
  // All balance coordinates share one origin, retained across splits.
  // At admission each structural anchor is relative to its dynamic A.
  if (!parent && pieces[root].structural)
    for (Index i : part) {
      pieces[i].center = local(i);
      for (Index e : pieces[i].edges)
        if (bonds[e].a == i) bonds[e].anchor += pieces[i].rest.mPosition - origin;
    }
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
  // Project the incident momenta onto one rigid velocity field. The
  // first balance also sees these impulses, including at fixed supports.
  if (!parent) {
    Vec linear = Vec::sZero(), angular = Vec::sZero();
    for (Index i : part) {
      auto& p = pieces[i];
      p.impact = records[i].mass * p.rest.mLinearVelocity;
      p.torque = p.inertia.Multiply3x3(p.rest.mAngularVelocity);
      p.loaded = p.impact != Vec::sZero() || p.torque != Vec::sZero();
      linear += p.impact;
      angular += p.torque + p.arm.Cross(p.impact);
    }
    if (pinned) {
      s.mLinearVelocity = s.mAngularVelocity = Vec::sZero();
    } else {
      s.mLinearVelocity = linear / s.mMassPropertiesOverride.mMass;
      Mat44 inverse;
      s.mAngularVelocity = inverse.SetInversed3x3(s.mMassPropertiesOverride.mInertia)
          ? inverse.Multiply3x3(angular) : Vec::sZero();
    }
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
  Vec spin = Vec::sZero();
  if (parent && parent->IsKinematic() && !pinned) {
    // Prescribed motion cannot transfer momentum through Jolt's solver.
    Vec impulse = Vec::sZero();
    for (Index i : part) {
      impulse += pieces[i].release;
      spin += pieces[i].spin;
      if (part.size()>1) spin += (s.mRotation * pieces[i].arm).Cross(pieces[i].release);
    }
    s.mLinearVelocity += impulse / s.mMassPropertiesOverride.mMass;
  }
  for (Index i : part) {
    pieces[i].release = pieces[i].spin = Vec::sZero();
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
  if (spin != Vec::sZero()) bi.AddAngularImpulse(id,spin);
  for (Index i : part) ids[i] = id;
  pieces[root].merged = part.size() > 1;
  if (grouped(root)) {
    groups[root] = part;
    auto& order = structures[root].order;
    order = part;
    std::sort(order.begin(), order.end());
  }
}

Vec3 Glue::pose(Index i, const Body& body, RVec3& p, Quat& q) const {
  if (i >= pieces.size() || pieces[i].edges.empty() ||
      body.GetShape() == pieces[i].rest.GetShape())
    return body.GetLinearVelocity();
  Vec offset = (pieces[i].rest.mPosition - pieces[body.GetUserData()].rest.mPosition) -
               body.GetShape()->GetCenterOfMass();
  p = body.GetCenterOfMassPosition() + q * offset;
  q = (q * pieces[i].rest.mRotation).Normalized();
  return body.GetPointVelocity(p + q * pieces[i].rest.GetShape()->GetCenterOfMass());
}

bool Glue::receiver(Index i) const {
  auto& bi = sys.GetBodyInterfaceNoLock();
  return bi.IsAdded(ids[i]) && (bi.GetMotionType(ids[i]) == EMotionType::Dynamic ||
                                (i < pieces.size() && pieces[i].pinned));
}

Vec3 Glue::sample(Index i, Vec& center) const {
  auto& body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
  Vec arm = i < pieces.size() && !pieces[i].edges.empty() ? body.GetRotation() * pieces[i].arm : Vec::sZero();
  center = body.GetCenterOfMassPosition() + arm;
  return body.GetPointVelocityCOM(arm);
}

void Glue::apply(Index i, Vec force, Vec torque) {
  auto& body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
  if (groups.count(body.GetUserData())) {
    auto& p = pieces[i];
    auto inverse = p.pinned ? Quat::sIdentity() : body.GetRotation().Conjugated();
    p.impact += dt * (inverse * force);
    p.torque += dt * (inverse * torque);
    p.loaded = true;
    if (p.pinned) return;
    torque += (body.GetRotation() * p.arm).Cross(force);
  }
  sys.GetBodyInterfaceNoLock().AddForceAndTorque(ids[i], force, torque, EActivation::Activate);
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

// All discrete callbacks precede CCD, and all cast queries
// precede CCD resolution. Keep the earliest velocity sample for each body.
void Glue::remember(const Body& body) {
  Index i = body.GetUserData();
  std::lock_guard<std::mutex> lock(contacts[i % contacts.size()].lock);
  if (!incoming[i])
    incoming[i] = Motion{body.GetLinearVelocity() / body.GetMotionProperties()->GetInverseMass(), kinetic(body), i};
}

void Glue::hit(Index i, const Body& a, const Body& b, Vec point, Vec normal, float speed, float restitution) {
  if (a.IsDynamic() || !grouped(a.GetUserData())) return;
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
  if (release > 0 && b.IsDynamic()) remember(b);
  std::lock_guard<std::mutex> lock(guard);
  hits.push_back({Index(b.GetUserData()), i, physika_cast, normal, point, impulse, release});
}

Vec3 Glue::local_center(Index i) const {
  if (i < pieces.size() && !pieces[i].edges.empty())
    return pieces[i].rest.GetShape()->GetCenterOfMass();
  return sys.GetBodyLockInterfaceNoLock().TryGetBody(ids.at(i))->GetShape()->GetCenterOfMass();
}

void Glue::pressure(Index i, Vec load, Vec moment, double closing, double magnitude, Vec blast, Vec spin_load) {
  if (i >= ids.size() || (load == Vec::sZero() && moment == Vec::sZero() &&
                          blast == Vec::sZero() && spin_load == Vec::sZero())) return;
  auto &bi = sys.GetBodyInterfaceNoLock();
  auto id = ids[i];
  if (id.IsInvalid() || !bi.IsAdded(id)) return;
  auto body = sys.GetBodyLockInterfaceNoLock().TryGetBody(id);
  auto group = groups.find(body->GetUserData());
  bool pinned = group != groups.end() && pieces[i].pinned;
  if (!body->IsDynamic() && !pinned) return;
  bool merged = group != groups.end() && group->second.size() > 1;
  auto q = body->GetRotation();
  auto arm = merged ? q * pieces[i].arm : Vec::sZero();
  // Bound each member as if released. Constraining those increments
  // to a common rigid motion can only reduce their kinetic energy.
  Vec spin;
  if (group == groups.end()) {
    spin = body->GetInverseInertia().Multiply3x3(moment);
  } else {
    MotionProperties mp;
    rigid::set_mass(&mp, pieces[i].rest.mMassPropertiesOverride, EAllowedDOFs::All);
    auto orientation = merged ? q * pieces[i].rest.mRotation : q;
    spin = orientation * mp.GetLocalSpaceInverseInertiaUnchecked().Multiply3x3(orientation.Conjugated() * moment);
  }
  double mass = records[i].mass;
  double qform = double(load.LengthSq()) / mass + moment.Dot(spin);
  float fraction = float(pressure_fraction(mass, qform, closing, magnitude));
  // Only gas draws from the projected flow's closing-work budget.
  load = fraction * load + blast;
  moment = fraction * moment + spin_load;
  if (load == Vec::sZero() && moment == Vec::sZero()) return;
  if (group != groups.end()) {
    pieces[i].impact += merged ? q.Conjugated() * load : load;
    pieces[i].torque += merged ? q.Conjugated() * moment : moment;
    pieces[i].loaded = true;
  }
  if (pinned) {
    pieces[i].release += load;
    pieces[i].spin += moment;
  } else {
    bi.AddImpulse(id, load, body->GetCenterOfMassPosition()+arm);
    bi.AddAngularImpulse(id, moment);
  }
}

void Glue::collect(Structure& structure) {
  structure.supports.clear();
  auto key3 = [](Vec v) { return std::make_tuple(v.GetX(), v.GetY(), v.GetZ()); };
  // Per-piece queues preserve the global piece order without moving every
  // corner through one lock and one scene-wide sort.
  for (Index i : structure.order) {
    auto& rows = reactions[i];
    if (rows.empty()) continue;
    std::sort(rows.begin(), rows.end(), [&](const Reaction& a, const Reaction& b) {
      return std::make_tuple(key3(a.force), key3(a.torque), key3(a.point), key3(a.normal), a.friction, key3(a.support), a.support_body, a.area, a.height) <
             std::make_tuple(key3(b.force), key3(b.torque), key3(b.point), key3(b.normal), b.friction, key3(b.support), b.support_body, b.area, b.height);
    });
    for (auto& r : rows) {
      if (r.normal != Vec::sZero()) structure.supports[r.support_body].push_back(r);
      if (r.force == Vec::sZero() && r.torque == Vec::sZero()) continue;
      auto& p = pieces[r.piece];
      if (r.cast && p.structural) {
        p.pending += r.force;
        p.pending_torque += r.torque;
        continue;
      }
      p.impact += r.force;
      p.torque += r.torque;
      p.loaded = true;
    }
    rows.clear();
  }
}

void Glue::collect_hits() {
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
    while (incoming[i]->parent != i) {
      auto& parent = incoming[i]->parent;
      parent = incoming[parent]->parent;
      i = parent;
    }
    return i;
  };
  for (auto& bucket : contacts) for (auto& e : bucket.exchanges) {
    if (e.cast && !resolved[e.cast->GetUserData()]) continue;
    Index a = root(e.a), b = root(e.b);
    incoming[std::max(a, b)]->parent = std::min(a, b);
  }
  for (auto& h : hits) {
    if (!incoming[h.driver]) continue;
    auto& budget = *incoming[root(h.driver)];
    budget.requested += h.release * h.normal;
    budget.cost += .5 * h.release * pieces[h.piece].share / records[h.piece].mass;
  }
  // RigidSetup order fixes the floating-point reduction across worker counts.
  for (Index i = 0; i < incoming.size(); ++i) {
    if (!incoming[i]) continue;
    auto& before = *incoming[i];
    auto& budget = *incoming[root(i)];
    if (budget.cost == 0) continue;
    auto& body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
    budget.delta += before.momentum - body.GetLinearVelocity() / body.GetMotionProperties()->GetInverseMass();
    budget.lost += before.energy - kinetic(body);
  }
  for (auto& h : hits) {
    double scale = 1;
    if (incoming[h.driver]) {
      auto& budget = *incoming[root(h.driver)];
      scale = std::min(scale, std::sqrt(std::max(0., budget.lost) / budget.cost));
      double requested = budget.requested.Length();
      if (requested > 0) scale = std::min(scale, budget.delta.Length() / requested);
    }
    pieces[h.piece].release += float(scale * h.release) * h.normal;
  }
}

static uint64_t contact_pair(uint64_t a, uint64_t b) {
  return (std::min(a,b) << 32) | std::max(a,b);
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

void Glue::rupture(Vec point, Index i, Index j, size_t link, bool emit, Vec linear, Vec angular, bool opening) {
  auto& locks = sys.GetBodyLockInterfaceNoLock();
  auto& a = *locks.TryGetBody(ids[i]);
  auto& b = *locks.TryGetBody(ids[j]);
  // Material belongs to the bonded leaf, even after rebuilding compounds.
  // A redundant weld can fail while both pieces still share a body.
  bool swapped = !records[i].recorded() || (records[j].recorded() && !records[i].chip_material);
  if (swapped) std::swap(i, j);
  Vec va = a.GetPointVelocity(point), vb = b.GetPointVelocity(point);
  dust::Event event{xyz(point), xyz((va + vb) * .5f), (va - vb).Length(), 1.f, -1, records[i].chip_material};
  event.a = i;
  event.b = j;
  event.link = link;
  event.opening = opening;
  event.impulse = linear.Length();
  // Report the impulse on event.b, including when material selection swapped endpoints.
  if (swapped) {
    linear = -linear;
    angular = -angular;
  }
  event.linear = xyz(linear);
  event.angular = xyz(angular);
  event.normal = xyz(linear.NormalizedOr(angular.NormalizedOr(Vec::sZero())));
  event.relative = xyz(swapped ? vb-va : va-vb);
  emit_break(std::move(event), emit);
}

void Glue::emit_break(dust::Event event, bool emit) {
  auto &out = emit ? events : reports;
  if (emit && out.size() >= event_limit) throw BudgetError("bake.events", 0, "dust exceeds 262144 events per frame, reduce fragment count or stagger impacts across frames");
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
  if (!needs_manifold()) return;
  Index i = leaf(a, m.mSubShapeID1), j = leaf(b, m.mSubShapeID2);
  s.mCombinedFriction = core::combine(contact.friction, records[i].friction, records[j].friction);
  s.mCombinedRestitution = core::combine(contact.restitution, records[i].restitution, records[j].restitution);
  // Dynamic contacts can pass the same striker's energy on to other
  // bodies. Track those exchanges even if neither endpoint is glued.
  if (pinned_groups && a.IsDynamic() && b.IsDynamic()) {
    remember(a);
    remember(b);
    auto& bucket = stripe(contact_pair(i, j));
    std::lock_guard<std::mutex> lock(bucket.lock);
    bucket.exchanges.push_back({Index(a.GetUserData()), Index(b.GetUserData()), physika_cast});
  }
  bool glued = grouped(a.GetUserData()) || grouped(b.GetUserData());
  if (!glued) return;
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
  if (sum<=0) return;
  hit(i, a, b, p, -m.mWorldSpaceNormal, sum / count, s.mCombinedRestitution);
  hit(j, b, a, p, m.mWorldSpaceNormal, sum / count, s.mCombinedRestitution);
} catch (...) {
  capture_error();
}

// All manifolds of a new pair contribute, so insertions wait until
// finish_contacts. A speculative patch can survive an entire short bounce.
// Dormant pairs have no manifold yet. Capture their old contacts before
// replacing the shape, while their starting geometry is still available.
void Glue::before_reshape(Index i) {
  if (first_active[i]) return;
  first_active[i] = UINT64_MAX;
  const auto& locks = sys.GetBodyLockInterfaceNoLock();
  const Body& a = *locks.TryGetBody(ids[i]);
  if (!a.IsInBroadPhase()) return;
  AllHitCollisionCollector<CollideShapeCollector> hits;
  sys.GetNarrowPhaseQueryNoLock().CollideShape(a.GetShape(), Vec3::sOne(), a.GetCenterOfMassTransform(),
      CollideShapeSettings{}, a.GetCenterOfMassPosition(), hits, {}, {}, IgnoreSingleBodyFilter(ids[i]));
  for (const auto& hit : hits.mHits) {
    const Body& b = *locks.TryGetBody(hit.mBodyID2);
    if (first_active[b.GetUserData()] || (!a.IsDynamic() && !b.IsDynamic()) ||
        !a.GetCollisionGroup().CanCollide(b.GetCollisionGroup())) continue;
    Index x = leaf(a, hit.mSubShapeID1), y = leaf(b, hit.mSubShapeID2);
    uint64_t key = (uint64_t(std::min(x, y)) << 32) | std::max(x, y);
    stripe(key).active.try_emplace(key);
  }
}

bool Glue::touch(const Body& a, SubShapeID sa, const Body& b, SubShapeID sb,
                 float gap, Index& i, Index& j, bool& reactions) {
  Index x = a.GetUserData(), y = b.GetUserData();
  reactions = grouped(x) || grouped(y) || (has_impact && (records[x].impact || records[y].impact));
  if (gap > sys.GetPhysicsSettings().mPenetrationSlop) return false;
  i = leaf(a, sa);
  j = leaf(b, sb);
  uint64_t key = (uint64_t(std::min(i, j)) << 32) | std::max(i, j);
  auto& active = stripe(key).active;
  auto old = active.find(key);
  if (old == active.end()) return gap <= 0;
  old->second.seen.store(true, std::memory_order_relaxed);
  return false;
}

bool Glue::patch(const Body& a, SubShapeID sa, const Body& b, SubShapeID sb,
                 Vec x, Vec y, Vec normal, Vec impulse, float fraction, std::optional<float> recovered) {
  Index i, j;
  bool reactions;
  if (touch(a, sa, b, sb, 0, i, j, reactions))
    onset(a, i, b, j, x, y, normal, impulse, fraction, false, sa, sb, nullptr, 0, recovered);
  return reactions;
}

// For solved normal impulse J = m_eff (1 + e) v, the lost energy is
// J v (1 - e) / 2. Coupled recovery can spend part on other rows.
float Glue::dissipated_share(Index i, Index j, float closing, std::optional<float> recovered) const {
  // The recovery projection already measured net loss across its rows.
  if (recovered) return *recovered;
  float bounce = closing > sys.GetPhysicsSettings().mMinVelocityForRestitution ?
      core::combine(contact.restitution, records[i].restitution, records[j].restitution) : 0;
  return std::max(0.f, 1 - bounce);
}

// Discrete inputs are local contact centroids. Casts supply the exact
// world point and incoming velocity at the accepted time of impact.
void Glue::onset(const Body& a, Index i, const Body& b, Index j,
                 Vec x, Vec y, Vec normal, Vec impulse, float fraction, bool seeded,
                 SubShapeID sa, SubShapeID sb, const Vec* corners, uint32_t count, std::optional<float> recovered) try {
  uint64_t key = (uint64_t(std::min(i, j)) << 32) | std::max(i, j);
  auto& bucket = stripe(key);
  if (fraction < 0) {
    Vec ra = a.GetRotation() * x, rb = b.GetRotation() * y;
    Vec pa = a.GetCenterOfMassPosition() + ra, pb = b.GetCenterOfMassPosition() + rb;
    // The manifold endpoints are paired along the contact normal.
    // Project the midpoint onto the static surface or event endpoint a.
    Vec plane = a.IsStatic() || (!b.IsStatic() && i < j) ? pa : pb;
    x = (pa + pb) * .5f;
    x += normal * (plane - x).Dot(normal);
    y = before[a.GetUserData()].at(ra) - before[b.GetUserData()].at(rb);
    // Rounded collision cores can leave a speculative gap at an
    // authored box edge. Seed the episode from the actual box extents.
    if (!seeded && initial(a.GetUserData()) && initial(b.GetUserData()) &&
        records[i].shape->kind == "BOX" && records[j].shape->kind == "BOX") {
      auto box = [&](Index index, const Body& body) {
        Vec p = body.GetPosition();
        Quat q = body.GetRotation();
        (void)pose(index, body, p, q);
        const auto& r = records[index];
        return OrientedBox(Mat44::sRotationTranslation(q, p),
                           Vec(r.shape->data[0]*r.xf.s[0], r.shape->data[1]*r.xf.s[1], r.shape->data[2]*r.xf.s[2]));
      };
      seeded = box(i, a).Overlaps(box(j, b));
    }
    fraction = 0;
  }
  // Evaluate each solved patch before summing nonparallel impulses.
  // Speculative neighbours and pure sliding carry no crushing work.
  std::unique_ptr<dust::Event> powder;
  float closing=normal.Dot(y), pressure=normal.Dot(impulse);
  if (!seeded && closing>1.4f && pressure>0 && !fragments.empty() && (fragments[i] || fragments[j])) {
    auto vb=before[b.GetUserData()].at(x-b.GetCenterOfMassPosition());
    powder=std::make_unique<dust::Event>();
    auto& e=*powder;
    e.position=xyz(x);
    e.velocity=xyz(vb+.5f*y);
    e.speed=e.closing=closing;
    e.impulse=pressure;
    e.yield=dissipated_share(i,j,closing,recovered);
    e.material=records[fragments[i] ? i : j].chip_material;
    e.birth=dust::impact_time(step_start,step_end,fraction);
    e.a=i;
    e.b=j;
    e.contact_pair=contact_pair(a.GetUserData(),b.GetUserData());
    e.normal=xyz(normal);
    e.relative=xyz(y);
    SubShapeID remainder;
    bool first=a.GetShape()->GetLeafShape(sa,remainder)->GetSubType()==EShapeSubType::Mesh;
    bool second=b.GetShape()->GetLeafShape(sb,remainder)->GetSubType()==EShapeSubType::Mesh;
    if (first) e.emit=dust::Emission::along_normal;
    else if (second) e.emit=dust::Emission::against_normal;
    e.emit=dust::direct(e.emit,fragments[i],fragments[j]);
    if (count>1 || first || second) {
      // The centroid may be sealed. Use the incident rim for a sheet,
      // regardless of winding, and the accepted point for a sweep.
      auto& side=first ? a : b;
      for (uint32_t k=0;k<std::max(1u,count);++k) {
        Vec source=corners ? side.GetCenterOfMassPosition()+side.GetRotation()*corners[2*k+!first] : x;
        if (first || second) source=dust::separated(source,first ? normal : -normal,dust::skin);
        e.rim.push_back(xyz(source));
      }
    }
  }
  if (i > j) {
    normal = -normal;
    impulse = -impulse;
    y = -y;
  }
  std::lock_guard<std::mutex> lock(bucket.lock);
  bucket.onset.push_back({key, fraction, xyz(x), xyz(normal), xyz(impulse), xyz(y), seeded, std::move(powder)});
} catch (...) {
  capture_error();
}

void Glue::finish_contacts() {
  auto sleeping = [&](Index i) {
    auto* body = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
    return body && body->IsInBroadPhase() && !body->IsActive();
  };
  for (auto& bucket : contacts) {
    for (auto it = bucket.active.begin(); it != bucket.active.end();) {
      auto current = it;
      ++it;
      if (current->second.seen.load(std::memory_order_relaxed))
        current->second.seen.store(false, std::memory_order_relaxed);
      else if (!(sleeping(Index(current->first >> 32)) && sleeping(Index(current->first))))
        bucket.active.erase(current);
    }
    auto& patches = bucket.onset;
    auto order = [](const Patch& p) {
      return std::tie(p.pair, p.fraction, p.point, p.normal, p.impulse, p.relative);
    };
    std::sort(patches.begin(), patches.end(), [&](auto& a, auto& b) { return order(a) < order(b); });
    for (size_t k = 0; k < patches.size();) {
      const auto& p = patches[k];
      bucket.active.try_emplace(p.pair);
      bool seeded = false;
      Vec sum = Vec::sZero();
      size_t begin=k;
      do {
        seeded |= patches[k].initial;
        auto& f = patches[k++].impulse;
        sum += Vec(f[0], f[1], f[2]);
      } while (k < patches.size() && patches[k].pair == p.pair);
      if (seeded) continue;
      for (size_t j=begin;j<k;++j) if (patches[j].powder) {
        if (events.size()>=event_limit)
          throw BudgetError("bake.events",0,"dust exceeds 262144 events per frame, reduce fragment count or stagger impacts across frames");
        events.push_back(std::move(*patches[j].powder));
      }
      dust::Event event{};
      event.a = Index(p.pair >> 32);
      event.b = Index(p.pair);
      event.birth = dust::impact_time(step_start,step_end,p.fraction);
      event.position = p.point;
      event.normal = p.normal;
      event.relative = p.relative;
      event.closing = std::max(0.f, Vec(p.relative[0], p.relative[1], p.relative[2]).Dot(
          Vec(p.normal[0], p.normal[1], p.normal[2])));
      event.linear = xyz(sum);
      event.impulse = sum.Length();
      reports.push_back(std::move(event));
    }
    patches.clear();
    // Jolt scans bucket capacity on iteration and never shrinks on erase.
    // After a burst, compact below quarter load so regrowth and compaction
    // cannot alternate on a single insertion. Jolt allocates at least 16.
    auto& active = bucket.active;
    if (active.empty()) {
      active.clear();
    } else if (active.bucket_count() > 16 && active.size() < active.bucket_count() / 4) {
      decltype(bucket.active) compact;
      compact.reserve(active.size());
      for (auto& entry : active) compact.try_emplace(entry.first);
      active.swap(compact);
    }
  }
}

void Glue::reaction(const Body& body, SubShapeID sub, SubShapeID other_sub, Vec r, Vec f, Vec spin,
                    const Body* other, Vec point, Vec normal, float friction, Vec share, std::optional<float> cast_speed, float area, Vec centroid, std::optional<float> recovered) try {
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
      float work = .5f * pressure * approach * dissipated_share(
          leaf(body, sub), leaf(*other, other_sub), approach, recovered);
      std::lock_guard<std::mutex> lock(guard);
      strikes.push_back({index, j, r + body.GetShape()->GetCenterOfMass(), normal, pressure,
                         work,
                         2 * other->GetShape()->GetLocalBounds().GetExtent().ReduceMax()});
    }
  }
  if (!grouped(index)) return;
  // Use the same coplanarity tolerance as manifold generation. An
  // unloaded point further away is speculative. Velocity solves for
  // other contacts can still be in flight, so only read geometry here.
  bool structural = pieces[index].structural;
  bool support = !cast_speed && other && body.IsDynamic() && pieces[index].merged &&
                 (!other->IsKinematic() || structural);
  if (support && share == Vec::sZero()) {
    Vec delta = Vec(body.GetCenterOfMassPosition() - other->GetCenterOfMassPosition());
    Vec a = body.GetRotation() * r, b = other->GetRotation() * point;
    // Match the contact onset error bound. Roundoff at the manifold
    // tolerance must not remove corners from a coplanar bearing patch.
    float error = 4 * FLT_EPSILON * normal.Abs().Dot(delta.Abs() + a.Abs() + b.Abs());
    support = normal.Dot(delta + (a - b)) <= sys.GetPhysicsSettings().mManifoldTolerance + error;
  }
  if (!support && f.LengthSq() == 0 && spin.LengthSq() == 0) return;
  Index i = leaf(body, sub);
  if (!pieces[index].merged) r = body.GetRotation() * r;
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
  std::lock_guard<std::mutex> lock(contacts[i % contacts.size()].lock);
  // Separate moving bearings must each retain their own resultant.
  // Static bearings all share the ground frame.
  Index bearing = support && !other->IsStatic() ? Index(other->GetUserData()) + 1 : 0;
  reactions[i].push_back({i, f, m, r, support ? normal : Vec::sZero(), friction, share, cast_speed.has_value(), bearing, area,
                       support ? normal.Dot(centroid - r) : 0.f});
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
    Equilibrium::Vector trial;
    DVec3 center = DVec3::sZero(), moment = DVec3::sZero();
    double scale = 0;
  };
  struct Point {
    size_t bearing;
    DVec3 arm, normal, force, dual = DVec3::sZero();
    double weight = 1;
  };
  std::vector<Bearing> bearings;
  std::vector<Point> points;
  points.reserve(contacts.size());
  double magnitude = 0;
  for (const auto& c : contacts) {
    auto& p = pieces[c.piece];
    Index row = Index(p.depth);
    if (bearings.empty() || bearings.back().row != row) {
      Bearing b{row, loads[row]};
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
  bool structural = pieces[contacts.front().piece].structural;
  if (!structural && bearings.size() <= 6) {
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
  // A planar bearing or a shared moving interface supports a
  // distributed traction. Separate static supports at different
  // levels exchange load through the bending solve below.
  // Minimize integrated squared pressure: a point carrying area A
  // contributes |impulse|²/A. Work in impulse/sqrt(A) coordinates.
  const auto& first = contacts.front();
  bool pressure_field = !structural && (first.support_body ||
      std::all_of(contacts.begin(), contacts.end(), [&](const Reaction& c) {
        return std::abs((c.point - first.point).Dot(first.normal)) <= sys.GetPhysicsSettings().mManifoldTolerance;
      }));
  DVec3 force = DVec3::sZero(), torque = DVec3::sZero();
  DVec3 origin(contacts.front().point);
  // Retain the height lever from each pressure-loaded corner to its own
  // friction centroid. Reproducing that couple with normal tractions can
  // require tension at a lifted edge. Spin and in-plane levers stay in
  // the constrained solve.
  auto height_couple = [&](size_t j) {
    return double(contacts[j].height) * points[j].normal.Cross(DVec3(contacts[j].support));
  };
  if (pressure_field) {
    double area = 0;
    for (size_t j = 0; j < n; ++j) {
      const auto& c = contacts[j];
      area += c.area;
      force += DVec3(c.force);
      torque += DVec3(c.torque) + (DVec3(pieces[c.piece].arm) - origin).Cross(DVec3(c.force)) -
                height_couple(j);
    }
    if (!area) {
      if (first.support_body) return;
      // The bending projection constrains increments, not absolute loads.
      force = torque = DVec3::sZero();
      pressure_field = false;
    }
    if (area)
      for (size_t j = 0; j < n; ++j)
        points[j].weight = std::sqrt(contacts[j].area / area);
  }
  std::array<double, 6> target{};
  std::vector<std::vector<DVec3>> basis;
  for (int d = 0; d < 6; ++d) {
    DVec3 axis = DVec3::sZero();
    axis.SetComponent(d % 3, 1);
    std::vector<DVec3> v;
    v.reserve(n);
    double rhs = d < 3 ? force[d] : torque[d-3];
    for (size_t j = 0; j < n; ++j)
      v.push_back(points[j].weight * (d < 3 ? axis : axis.Cross(DVec3(contacts[j].point) - origin)));
    double length = 0;
    for (auto& value : v) length += value.LengthSq();
    for (size_t k = 0; k < basis.size(); ++k) {
      auto& row = basis[k];
      double dot = 0;
      for (size_t j = 0; j < n; ++j) dot += row[j].Dot(v[j]);
      rhs -= dot * target[k];
      for (size_t j = 0; j < n; ++j) v[j] -= dot * row[j];
    }
    double norm = 0;
    for (auto& value : v) norm += value.LengthSq();
    if (norm <= DBL_EPSILON * length) continue;
    for (auto& value : v) value /= std::sqrt(norm);
    target[basis.size()] = rhs / std::sqrt(norm);
    basis.push_back(std::move(v));
  }

  if (pressure_field) {
    // A finite patch spans all six rows. For line or point contacts
    // retain the solved reactions, including any pure couple.
    if (basis.size() < 6) return;
    magnitude = 0;
    for (size_t j = 0; j < n; ++j) {
      auto& p = points[j];
      p.force = DVec3::sZero();
      for (size_t k = 0; k < basis.size(); ++k) p.force += target[k] * basis[k][j];
      magnitude += p.force.LengthSq();
    }
  }

  // Davis-Yin splitting: gradient step on bending, projection onto Coulomb
  // cones, then projection onto force and moment balance. Sum of squared
  // arms bounds the moment gradient's Lipschitz constant on each member.
  double scale = 0;
  for (auto& b : bearings) scale = std::max(scale, b.scale);
  if (scale == 0) return;
  // Penalize the entire residual wrench for independent limits. Use
  // mean squared contact radius to put force and moment on one scale.
  double length2 = structural ? scale / n : 0;
  scale += n * length2;
  std::vector<DVec3> delta(n);
  double tolerance = FLT_EPSILON * std::sqrt(magnitude);
  auto project = [&](size_t j, DVec3 trial) {
    auto& p = points[j];
    double normal = trial.Dot(p.normal), mu = contacts[j].friction;
    DVec3 tangent = trial - normal * p.normal;
    double shear = tangent.Length();
    if (shear > mu * normal || normal < 0) {
      double pressure = (normal + mu * shear) / (1 + mu * mu);
      trial = pressure > 0 ? pressure * (p.normal + (mu / shear) * tangent) : DVec3::sZero();
    }
    return trial;
  };
  auto admissible = [&](size_t j) {
    const auto& p = points[j];
    double normal = p.force.Dot(p.normal);
    return normal >= -tolerance &&
        (p.force - normal * p.normal).Length() <= contacts[j].friction * normal + tolerance;
  };
  // A dual vector does the same work on every distribution with
  // this wrench. If it is nonnegative on every friction cone but
  // does negative work on the target, no redistribution exists.
  // Shift the multiplier by a uniform translation to put it inside
  // the cones even when the limiting separator lies on an edge.
  auto separated = [&] {
    DVec3 axis = points.front().normal;
    double shift = 0;
    for (size_t j = 0; j < n; ++j) {
      const auto& p = points[j];
      if (!p.weight) continue;
      double mu = contacts[j].friction;
      double axial = axis.Dot(p.normal);
      double gain = p.weight * (axial - mu * (axis - axial * p.normal).Length());
      double normal = p.dual.Dot(p.normal);
      double need = mu * (p.dual - normal * p.normal).Length() - normal;
      if (gain <= 0) return false;
      shift = std::max(shift, need / gain);
    }
    double work = 0, allowance = 0;
    for (auto& p : points) {
      DVec3 direction = p.dual + (shift * p.weight) * axis;
      work += direction.Dot(p.force);
      // Each cone independently allows one tolerance of negative
      // pressure and excess shear. Bound the work of both errors.
      double normal = direction.Dot(p.normal);
      allowance += normal + (direction - normal * p.normal).Length();
    }
    return work < -FLT_EPSILON * std::sqrt(magnitude) * allowance;
  };
  constexpr int limit = 4096;
  if (pressure_field) {
    // Minimize the six-dimensional wrench dual
    //   1/2 |project(B^T y)|^2 - target . y
    // Its gradient is precisely the imbalance of the projected tractions.
    // B has orthonormal rows, so identity is the inverse Hessian before
    // any cone binds. BFGS learns the compliance of the remaining patches.
    using Six = std::array<double, 6>;
    auto dot = [](const Six& x, const Six& y) {
      double sum = 0;
      for (int k = 0; k < 6; ++k) sum += x[k] * y[k];
      return sum;
    };
    std::array<Six, 6> inverse{};
    for (int k = 0; k < 6; ++k) inverse[k][k] = 1;
    auto evaluate = [&](const Six& y, Six& gradient) {
      double value = -dot(target, y);
      for (int k = 0; k < 6; ++k) gradient[k] = -target[k];
      for (size_t j = 0; j < n; ++j) {
        DVec3 v = DVec3::sZero();
        for (int k = 0; k < 6; ++k) v += y[k] * basis[k][j];
        points[j].dual = -v;
        delta[j] = project(j, v);
        value += .5 * delta[j].LengthSq();
        for (int k = 0; k < 6; ++k) gradient[k] += basis[k][j].Dot(delta[j]);
      }
      return value;
    };
    Six y = target, gradient;
    double value = evaluate(y, gradient), best = DBL_MAX;
    std::vector<DVec3> solution;
    // Bound projection work including backtracking, as in the original
    // 128-projection pressure solve. A failed line search must not
    // multiply the work budget of every contact on the support.
    int remaining = 127;
    for (;;) {
      // Restore exact balance and retain the least squared pressure
      // among feasible iterates, even if a later step crosses a cone.
      double norm = 0;
      bool feasible = true;
      for (size_t j = 0; j < n; ++j) {
        auto& f = points[j].force;
        f = delta[j];
        for (int k = 0; k < 6; ++k) f -= gradient[k] * basis[k][j];
        norm += f.LengthSq();
        feasible = feasible && admissible(j);
      }
      if (feasible && norm < best) {
        best = norm;
        solution.resize(n);
        for (size_t j = 0; j < n; ++j) solution[j] = points[j].force;
      }
      if (!remaining || (!solution.empty() &&
          dot(gradient, gradient) <= DBL_EPSILON * magnitude) || separated()) break;
      Six step, next, g;
      for (int k = 0; k < 6; ++k) step[k] = -dot(inverse[k], gradient);
      double slope = dot(step, gradient);
      if (!(slope < 0)) break;
      double alpha = 1, trial;
      for (;;) {
        for (int k = 0; k < 6; ++k) next[k] = y[k] + alpha * step[k];
        --remaining;
        trial = evaluate(next, g);
        if (trial <= value + .0001 * alpha * slope || !remaining || alpha <= DBL_EPSILON) break;
        alpha *= .5;
      }
      // At machine precision the Armijo test can round to equality.
      // A repeated state cannot yield a new curvature estimate.
      if (trial > value + .0001 * alpha * slope || alpha <= DBL_EPSILON || next == y ||
          (trial == value && dot(g, g) >= dot(gradient, gradient))) break;
      Six diff, image;
      for (int k = 0; k < 6; ++k) {
        step[k] = next[k] - y[k];
        diff[k] = g[k] - gradient[k];
      }
      for (int k = 0; k < 6; ++k) image[k] = dot(inverse[k], diff);
      double curvature = dot(step, diff);
      if (curvature > DBL_EPSILON * dot(step, step)) {
        double factor = 1 + dot(diff, image) / curvature;
        for (int k = 0; k < 6; ++k)
          for (int r = 0; r < 6; ++r)
            inverse[k][r] += (factor * step[k] * step[r] - image[k] * step[r] -
                              step[k] * image[r]) / curvature;
      }
      y = next;
      gradient = g;
      value = trial;
    }
    if (solution.empty()) return;
    for (size_t j = 0; j < n; ++j) points[j].force = solution[j];
  }
  // Finish on the intersection of the two constraint sets. Bending
  // descent may be very slow along a cone face even when removing the
  // remaining normal error at fixed resultant takes only a few steps.
  bool balancing = false;
  for (int iteration = 1; !pressure_field && iteration <= limit; ++iteration) {
    for (auto& b : bearings) {
      auto& v = b.trial;
      b.moment = DVec3(v[3], v[4], v[5]) - b.center.Cross(DVec3(v[0], v[1], v[2]));
    }
    double change = 0;
    for (size_t j = 0; j < n; ++j) {
      auto& p = points[j];
      auto& b = bearings[p.bearing];
      DVec3 trial = -p.dual;
      if (!balancing) {
        auto& v = b.trial;
        trial += p.force - (b.moment.Cross(p.arm) + length2 * DVec3(v[0], v[1], v[2])) / scale;
      } else trial += p.force;
      trial = project(j, trial);
      change += (trial - p.force).LengthSq();
      p.dual += trial - p.force;
      // Dykstra's correction for the cone stays with the cone. The
      // affine correction lies entirely in the six eliminated rows.
      delta[j] = balancing ? trial - p.force : p.dual;
    }
    for (auto& row : basis) {
      double dot = 0;
      for (size_t j = 0; j < n; ++j) dot += row[j].Dot(delta[j]);
      for (size_t j = 0; j < n; ++j) delta[j] -= dot * row[j];
    }
    for (size_t j = 0; j < n; ++j) {
      auto& p = points[j];
      auto& b = bearings[p.bearing];
      if (!balancing) p.dual -= delta[j];
      p.force += delta[j];
      DVec3 torque = (p.arm + b.center).Cross(delta[j]);
      for (int d = 0; d < 3; ++d) {
        b.trial[d] += delta[j][d];
        b.trial[d+3] += torque[d];
      }
    }
    if (balancing || change <= DBL_EPSILON * magnitude || iteration == 128) {
      bool valid = true;
      for (size_t j = 0; j < n; ++j) if (!admissible(j)) { valid = false; break; }
      if (valid) break;
      if (balancing) continue;
      // From the balanced candidate, project onto the feasible set
      // with no further bending gradient. Reset the cone multipliers
      // so this projection minimizes the change to those reactions.
      for (auto& p : points) p.dual = DVec3::sZero();
      balancing = true;
    }
  }

  // A loaded edge outside the area-bearing patches can make the wrench
  // infeasible. Check the cones at the precision of the input reactions.
  DVec3 net = DVec3::sZero(), couple = DVec3::sZero();
  double radius = 0;
  for (size_t j = 0; j < n; ++j) {
    auto& p = points[j];
    if (!admissible(j)) return;
    DVec3 r = DVec3(contacts[j].point) - origin;
    DVec3 change = p.weight * p.force;
    if (!pressure_field) change -= DVec3(contacts[j].support);
    net += change;
    couple += r.Cross(change);
    radius = std::max(radius, r.Length());
  }
  if ((net - force).Length() > tolerance || (couple - torque).Length() > tolerance * radius) return;
  if (pressure_field) for (size_t j = 0; j < n; ++j) {
    auto& p = points[j];
    auto& b = bearings[p.bearing];
    const auto& c = contacts[j];
    DVec3 impulse = p.weight * p.force;
    DVec3 moment = (p.arm + b.center).Cross(impulse) + height_couple(j);
    auto& v = b.trial;
    for (int d = 0; d < 3; ++d) {
      v[d] += impulse[d] - c.force[d];
      v[d+3] += moment[d] - c.torque[d];
    }
  }
  // Commit only after both projections agree on a feasible wrench.
  for (const auto& b : bearings) loads[b.row] = b.trial;
}

void Glue::load(const Set& part, Structure& structure, std::vector<Rupture>& failures) {
  Index root = part.front(), n = Index(part.size());
  bool pinned = pieces[root].pinned;
  // A free cluster has a null translation. Fix one multiplier to zero.
  Index ground = pinned ? n : n - 1;
  auto index = [&](Index i) { return records[i].recorded() ? Index(pieces[i].depth) : ground; };
  if (structure.edges.empty() && structure.tips.empty()) {
    for (Index k = 0; k < n; ++k) pieces[part[k]].depth = k;
    // Static condensation of a leaf needs no matrix arithmetic: the
    // entire wrench passes through its only remaining connection. This
    // avoids subtracting huge, almost equal displacements on long beams.
    Set degree(ground + 1), last(ground + 1), queue;
    for (Index i : part)
      for (Index e : pieces[i].edges) {
        auto& b = bonds[e];
        if (!b.live || b.a != i) continue;
        if (!b.limit) {
          failures.push_back({e, Vec::sZero(), Vec::sZero()});
          continue;
        }
        for (Index k : {index(i), index(b.b)}) {
          ++degree[k];
          last[k] ^= e;
        }
      }
    if (!failures.empty()) return;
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
    omega = pieces[root].structural
        ? pieces[root].rotation.Conjugated() * before[root].w
        : body.GetRotation().Conjugated() * body.GetAngularVelocity();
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
  for (auto& [body, supports] : structure.supports)
    if (supports.front().piece != supports.back().piece)
      balance_supports(supports, x);
  auto check = [&](Index e, Vec f, Vec m) {
    auto& b = bonds[e];
    if (b.independent) {
      if (f.Length() / dt >= b.force || m.Length() / dt >= b.torque) {
        auto q = pieces[root].rotation;
        failures.push_back({e, q * f, q * m});
      }
      return;
    }
    // Keep normalized impulses in double through the stress calculation.
    Vec linear = f * b.limit, angular = m * b.limit;
    DVec3 force = DVec3(f) / double(dt), moment = DVec3(m) / double(dt);
    auto& p = pieces[b.a];
    Vec axis = (records[b.b].recorded() ? pieces[b.b].center : b.anchor) - p.center;
    Vec normal = axis.NormalizedOr(Vec::sZero());
    double compression = force.Dot(DVec3(normal));
    DVec3 gradient = moment.Cross(DVec3(normal));
    // Z/A = h/6 for a rectangular section. Infer h from the second
    // moment of the thinner adjoining piece along the stress gradient.
    auto depth = [&](Index i, Vec u) {
      auto& I = pieces[i].inertia;
      float trace = I(0,0) + I(1,1) + I(2,2);
      return std::sqrt(std::max(0.f, 12 * (.5f * trace - u.Dot(I.Multiply3x3(u))) / records[i].mass));
    };
    Vec u = gradient.LengthSq() > 0 ? Vec(gradient.Normalized()) : Vec::sAxisZ();
    float h = depth(b.a, u);
    if (records[b.b].recorded()) h = std::min(h, depth(b.b, u));
    double bend = 6 * (axis.LengthSq() == 0 ? moment.Length() : gradient.Length()) / std::max(h, 1.e-6f);
    double tension = std::max(0., bend - compression);
    double shear2 = (force - DVec3(normal) * compression).LengthSq();
    // Equivalent circular section, J/A = r²/2. Match the transverse
    // polar second moment, taking the smaller section at the joint.
    double twist = moment.Dot(DVec3(normal));
    if (twist != 0) {
      auto polar = [&](Index i) {
        return normal.Dot(pieces[i].inertia.Multiply3x3(normal)) / records[i].mass;
      };
      float gyration2 = polar(b.a);
      if (records[b.b].recorded()) gyration2 = std::min(gyration2, polar(b.b));
      shear2 += 2 * twist * twist / std::max(gyration2, 1.e-12f);
    }
    if (tension * tension + shear2 >= 1) {
      failures.push_back({e, linear, angular});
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
  io(substep);
  io(closed_bonds);
  io.array(first_active.data(), first_active.size());
  for (auto& piece : pieces) {
    io(piece.pending);
    io(piece.pending_torque);
    io(piece.impact);
    io(piece.torque);
    io(piece.loaded);
    io(piece.check_weight);
    io(piece.zero);
    io(piece.release);
    io(piece.spin);
    io(piece.share);
  }
  io.array(fragments.data(), fragments.size());
  std::vector<uint64_t> pairs;
  if (!io.reading()) {
    for (auto& bucket : contacts)
      for (auto& entry : bucket.active) pairs.push_back(entry.first);
    std::sort(pairs.begin(), pairs.end());
  }
  io(pairs);
  if (io.reading()) {
    for (auto& bucket : contacts) bucket.active.clear();
    for (auto key : pairs) {
      io.require((key >> 32) < Index(key) && Index(key) < records.size());
      stripe(key).active.try_emplace(key);
    }
  }
}

void Glue::assign_cut_work() {
  // A cut and the incident contact describe the same dissipated work.
  // Both cuts keep their full surface, sharing only the crushing budget.
  struct Budget { unsigned count = 0; bool solved = false; double twice_work = 0; };
  std::map<uint64_t, Budget> cuts;
  for (size_t k=first_event; k<events.size(); ++k) {
    const auto &e = events[k];
    if (e.link != size_t(-1)) continue;
    if (e.closing < 0) ++cuts[contact_pair(e.a,e.b)].count;
    else {
      auto &budget = cuts[e.contact_pair];
      budget.solved |= e.impulse > 0;
      budget.twice_work += double(e.impulse)*e.closing*e.yield;
    }
  }
  if (cuts.empty()) return;
  for (size_t k=first_event; k<events.size(); ++k) {
    auto &e = events[k];
    // Each cut contributes its own material. All manifolds together
    // get one share for the existing fragments at the point of contact.
    if (e.link != size_t(-1)) continue;
    const auto &budget = cuts.at(e.closing < 0 ? contact_pair(e.a,e.b) : e.contact_pair);
    if (!budget.count) continue;
    // Match the solved work even when the cut saw only part of the patch.
    if (e.closing < 0) {
      // Keep the cut's launch speed independent of powder accounting.
      // Negative closing marks a cut, its magnitude is 2 W / impulse.
      float rate = budget.solved ? float(budget.twice_work / e.impulse) : e.speed;
      if (rate > 0) e.closing = -rate;
      else e.yield = 0;
    }
    e.yield /= float(budget.count + budget.solved);
  }
}

int Glue::advance(const ForEach& for_each) {
  if (callback_error) std::rethrow_exception(callback_error);

  // Only live bonds enter a solve, so each group owns its members,
  // matrix and edges. Freeze map membership before dispatch and publish
  // failures in traversal order after joining all workers.
  struct Work {
    const Set& part;
    Structure& structure;
    std::vector<Rupture> failures;
  };
  std::vector<Work> work;
  work.reserve(groups.size());
  for (auto& [root, part] : groups) work.push_back({part, structures.at(root), {}});
  if (!work.empty()) for_each(work.size(), [&](size_t j) {
    auto& w = work[j];
    // Cast impulses arrive after the velocity solve. Carry them across
    // precisely one boundary, including when resuming a checkpoint.
    for (Index i : w.part) {
      auto& p = pieces[i];
      p.impact += p.pending;
      p.torque += p.pending_torque;
      p.loaded |= p.pending != Vec::sZero() || p.pending_torque != Vec::sZero();
      p.pending = p.pending_torque = Vec::sZero();
    }
    collect(w.structure);
  });
  collect_hits();
  finish_contacts();
  Set dirty;
  if (!work.empty()) for_each(work.size(), [&](size_t j) {
    auto& w = work[j];
    const auto& part = w.part;
    Index root = part.front();
    bool impact =
        std::any_of(part.begin(), part.end(), [&](Index i) { return pieces[i].loaded; });
    if (!impact && !pieces[root].check_weight && !pieces[root].zero) {
      // A detached rotating group can still be in centrifugal tension.
      auto* body = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[root]);
      if (pieces[root].pinned || (body->GetAngularVelocity().LengthSq() == 0 &&
          before[root].w.LengthSq() == 0)) return;
    }
    pieces[root].check_weight = pieces[root].pinned && impact && sys.GetGravity().LengthSq() > 0;
    load(part, w.structure, w.failures);
    for (Index i : w.part) {
      pieces[i].impact = Vec::sZero();
      pieces[i].torque = Vec::sZero();
      pieces[i].loaded = false;
      if (w.failures.empty() && pieces[root].pinned) pieces[i].release = pieces[i].spin = Vec::sZero();
    }
  });
  for (auto& w : work) {
    Index root = w.part.front();
    if (!w.failures.empty()) {
      dirty.push_back(root);
      if (w.failures.size() > event_limit - ruptures.size())
        throw BudgetError("bake.events", 0, "dust exceeds 262144 ruptures, reduce the number of breakable bonds");
      for (auto& r : w.failures) {
        bonds[r.edge].live = false;
        ruptures.push_back(r);
      }
    }
  }
  int broken = int(ruptures.size());
  if (broken) {
    std::sort(dirty.begin(), dirty.end());
    split_log.push_back(Index(records.size()));
    split_log.push_back(Index(ruptures.size()));
    for (auto &r : ruptures) split_log.push_back(r.edge);
    split_log.push_back(Index(dirty.size()));
    split_log.insert(split_log.end(), dirty.begin(), dirty.end());
    rebuild(dirty, false);
  }
  hits.clear();
  for (auto& bucket : contacts) bucket.exchanges.clear();
  incoming.clear();
  std::fill(resolved.begin(), resolved.end(), false);
  auto expose = [&](Index e, Vec linear, Vec angular, bool opening) {
    auto& bond = bonds.at(e);
    auto& locks = sys.GetBodyLockInterfaceNoLock();
    auto& a = *locks.TryGetBody(ids[bond.a]);
    Vec p = a.GetPosition();
    Quat q = a.GetRotation();
    (void)pose(bond.a, a, p, q);
    const auto& rest = pieces[bond.a].rest;
    Vec local = bond.independent
        ? rest.mRotation.Conjugated() * (bond.anchor - pieces[bond.a].center) + rest.GetShape()->GetCenterOfMass()
        : rest.mRotation.Conjugated() * (bond.anchor - rest.mPosition);
    auto rotation = bond.independent ? Quat::sIdentity() : q * rest.mRotation.Conjugated();
    // Rebuild has already partitioned the surviving bonds. Static anchors
    // and every component still pinned to them share the ground frame.
    auto grounded = [&](Index i) { return !records[i].recorded() || pieces[i].pinned; };
    bool open = ids[bond.a] != ids[bond.b] && !(grounded(bond.a) && grounded(bond.b));
    if (open || !opening)
      rupture(p + q * local, bond.a, bond.b, bond.link, open && !fragments.empty(),
              rotation*linear, rotation*angular, opening);
    return open;
  };
  if (!ruptures.empty()) {
    size_t keep = 0;
    for (auto e : closed_bonds)
      if (!expose(e, Vec::sZero(), Vec::sZero(), true)) closed_bonds[keep++] = e;
    closed_bonds.resize(keep);
    for (auto &[e, linear, angular] : ruptures)
      if (!expose(e, linear, angular, false) && !fragments.empty()) closed_bonds.push_back(e);
  }
  ruptures.clear();
  return broken;
}
}  // namespace physika::fracture
