// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include "margin_shape.h"
#include "solvers/dust/sweep.h"
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <system_error>
#include <Jolt/Geometry/RayAABox.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/Shape/CompoundShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Constraints/FixedConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>

#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>

namespace physika::rigid {
// Measure support relative to the actual COM, including offset children.
static float support_distance(const Shape *moving, Vec3 local) {
  if (moving->GetSubType() == EShapeSubType::Scaled) {
    auto *scaled = static_cast<const ScaledShape *>(moving);
    return support_distance(scaled->GetInnerShape(), local * scaled->GetScale());
  }
  ConvexShape::SupportBuffer buffer;
  auto *support = static_cast<const ConvexShape *>(moving)->GetSupportFunction(
      ConvexShape::ESupportMode::IncludeConvexRadius, buffer, Vec3::sOne());
  return local.Dot(support->GetSupport(local));
}

// Jolt's type registry is shared across all solver instances.
struct Runtime {
  Runtime() {
    if (!Allocate) RegisterDefaultAllocator();
    Factory::sInstance = new Factory();
    RegisterTypes();
    // Jolt walks the target tree for a cast. Casting a large compound
    // against each convex target leaf otherwise scans every moving child.
    // Reverse relative translation so both trees prune distant pairs.
    for (auto type : sConvexSubShapeTypes)
      CollisionDispatch::sRegisterCastShape(EShapeSubType::StaticCompound, type,
                                            CollisionDispatch::sReversedCastShape);
  }
  ~Runtime() {
    UnregisterTypes();
    delete Factory::sInstance;
    Factory::sInstance = nullptr;
  }
};

Solver::Solver(RigidSetup scene, int threads) {
  static Runtime runtime;
  state = std::make_unique<State>(std::move(scene), threads);
}
Solver::~Solver() = default;
const Settings &Solver::settings() const { return state->settings; }
std::vector<dust::Event> Solver::take_dust() { return std::move(state->glue->events); }
dust::Solids &Solver::solids() { return state->solids; }

static Pose pose(size_t i, Vec3 p, Quat q) {
  return {i, {p.GetX(), p.GetY(), p.GetZ(), q.GetX(), q.GetY(), q.GetZ(), q.GetW()}};
}

Frame Solver::State::panel_frame() const {
  Frame poses;
  for (size_t i : panel_ids) {
    auto &body = *sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
    poses.push_back(pose(poses.size(), body.GetPosition(), body.GetRotation()));
  }
  return poses;
}

std::vector<dust::Event> Solver::reports() { return std::move(state->glue->reports); }
void Solver::sample_pose(size_t i, Xform xf, Xform offset, int mode) {
  auto &b = state->bodies.at(i);
  if (!b.accepts_mode(mode))
    throw std::runtime_error("invalid Animated flag");
  b.samples->track = {b.samples->track[1],xf};
  b.samples->relative = {b.samples->relative[1],offset};
  b.samples->animated = {b.samples->animated[1],mode};
}
void Solver::sample_inputs(int tick, Changes change) {
  state->changes.erase(tick-1);
  if (!tick) {
    for (auto &[index,f]:change.fields)
      state->fields.emplace(index,ActiveField(std::move(f)));
    return;
  }
  if (change.meshes.empty() && change.fields.empty()) return;
  auto &next = state->changes[tick];
  next.meshes = std::move(change.meshes);
  next.fields = std::move(change.fields);
}
Solver::Motion Solver::motion(size_t i, int tick) {
  auto &b = state->bodies[i];
  auto &body = *state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[i]);
  auto p = body.GetPosition();
  auto q = body.GetRotation();
  state->glue->pose(i, body, p, q);
  auto v = body.GetPointVelocity(p);
  auto w = body.GetAngularVelocity();
  auto transform = pose(i,p,q).transform;
  if (tick >= 0 && b.recorded()) {
    if (!q.IsNormalized(1e-4f) || !std::all_of(transform.begin(),transform.end(),[](float x){return std::isfinite(x);}))
      throw std::runtime_error(std::to_string(b.id) + ": invalid motion at tick " + std::to_string(tick));
    if (body.IsDynamic()) {
      if (!state->bounds.Contains(Vec3(p))) state->stats.outside.add(i);
      if (tick == state->settings.f1 && (v.LengthSq() > Square(double(b.linear_sleep)) ||
                                         w.LengthSq() > Square(double(b.angular_sleep))))
        state->stats.moving.add(i);
      auto *motion = body.GetMotionProperties();
      if (motion->GetLinearVelocity().LengthSq() >= Square(0.999f * motion->GetMaxLinearVelocity()) ||
          w.LengthSq() >= Square(0.999f * motion->GetMaxAngularVelocity()))
        state->stats.capped_velocity.add(i);
    }
  }
  return {transform, {v.GetX(),v.GetY(),v.GetZ()}, {w.GetX(),w.GetY(),w.GetZ()},
          {b.xf.s[0],b.xf.s[1],b.xf.s[2]}, b.mass, body.IsDynamic() && !body.IsActive(), body.IsKinematic(), state->roots.empty() || body.IsInBroadPhase()};
}

const Stats &Solver::stats() const { return state->stats; }

Solver::State::State(RigidSetup scene, int threads)
    : settings(scene.settings), bodies(std::move(scene.bodies)), ids(bodies.size()) {
  // Finish constructing the pool before starting workers so a failed thread
  // allocation can unwind and join workers already started.
  try {
    jobs.Init(cMaxPhysicsJobs, cMaxPhysicsBarriers, std::max(0, threads - 1));
  } catch (const std::system_error &e) {
    if (e.code() != std::errc::resource_unavailable_try_again && e.code() != std::errc::not_enough_memory)
      throw;
    throw std::runtime_error("Insufficient resources to start " + std::to_string(threads - 1) +
                             " solver workers. Use fewer engine threads or raise memory and process limits.");
  }

  changes = std::move(scene.changes);
  for (auto &[frame, change] : changes)
    for (auto &[i, scale] : change.sizes) bodies[i].sampled = true;
  const auto &gravity = settings.gravity;
  const uint n = (uint)bodies.size();
  // 32 pairs/contacts per body, within Jolt's hard limits (100k bodies would overflow them)
  const uint pairs = std::min<uint>(std::max<uint>(65536, n * 32), PhysicsSystem::cMaxBodyPairsLimit);
  const uint contacts = std::min<uint>(std::max<uint>(65536, n * 32), PhysicsSystem::cMaxContactConstraintsLimit);
  bool impact = std::any_of(bodies.begin(), bodies.end(), [](const auto &b){ return bool(b.impact); });
  sys.Init(impact ? std::min(n + 65536, PhysicsSystem::cMaxBodiesLimit) : n, 0, pairs, contacts, bpl, ovb, olp);
  sys.SetGravity(Vec3(gravity[0], gravity[1], gravity[2]));
  float thinnest = minimum_half_extent(bodies);
  const float slop = std::min(0.0001f, 0.02f * thinnest);
  PhysicsSettings ps = sys.GetPhysicsSettings();
  ps.mNumVelocitySteps = (uint)settings.iterations;  // Blender's solver iterations; Jolt's default is also 10
  ps.mPenetrationSlop = slop;  // Jolt's default (2 cm) is game scale
  // Avoid speculative contacts across an entire intervening sheet.
  ps.mSpeculativeContactDistance = std::min(thinnest, 0.005f);
  // Blender uses separate linear and angular cutoffs and a two second
  // dwell. Gate Jolt's island sleep timer below instead of testing displacement.
  ps.mTimeBeforeSleep = 2.f;
  ps.mPointVelocitySleepThreshold = coordinate_limit;
  sys.SetPhysicsSettings(ps);
  // Bullet multiplies both friction and restitution
  sys.SetCombineFriction([](const Body &a, const SubShapeID &, const Body &b, const SubShapeID &) {
    return combined_friction(a.GetFriction(), b.GetFriction());
  });
  sys.SetCombineRestitution([](const Body &a, const SubShapeID &, const Body &b, const SubShapeID &) {
    return a.GetRestitution() * b.GetRestitution();
  });

  stats.slop = slop;
  stats.emitted_chips.resize(settings.chips.size());
  for (uint i = 0; i < n; ++i) {
    if (bodies[i].recorded()) recorded.push_back(i);
  }
  // Update switching ancestors before their descendants, regardless of names.
  std::vector<unsigned char> visited(n);
  std::vector<size_t> chain;
  for (uint i = 0; i < n; ++i) {
    for (int j = int(i); j >= 0 && bodies[j].kinematic && visited[j] != 2; j = bodies[j].parent) {
      if (visited[j]) throw std::runtime_error("cyclic follow relationship");
      visited[j] = 1;
      chain.push_back(j);
    }
    while (!chain.empty()) {
      visited[chain.back()] = 2;
      kin.push_back(chain.back());
      chain.pop_back();
    }
  }
  for (uint i = 0; i < n; ++i) {
    auto offset = 3 * scene.rows[i];
    add_body(i, scene.v + offset, scene.w + offset);
    update_locks(i);
    const auto *body = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
    if (!settings.dust.empty()) solids.add(*body, bodies[i]);
    if (settings.debris > 0) chip_solids.add(*body, bodies[i]);
    bounds.Encapsulate(body->GetWorldSpaceBounds());
    // Blender origins can start outside their collision geometry.
    bounds.Encapsulate(Vec3(body->GetPosition()));
  }
  index_statics();
  glue = std::make_unique<fracture::Glue>(sys, ids, bodies, settings.step_seconds());
  // A glue cluster has a fixed step and owns its members' motion.
  // Keep endpoints with sampled properties independently addressable.
  bool variable_step = false;
  Settings current = settings;
  for (auto &[frame, change] : changes) {
    change.apply_world(current);
    if (current.step_seconds() != settings.step_seconds()) variable_step = true;
    for (auto &[i, material] : change.materials) bodies[i].sampled = true;
    for (auto &[i, joint] : change.joints) {
      bodies[joint.a].sampled = true;
      bodies[joint.b].sampled = true;
    }
  }
  if (impact) {
    for (size_t i = 0; i < n; ++i) roots.push_back(i);
    glue->track_impacts();
    for (auto &b : bodies) {
      if (b.impact && (!b.recorded() || b.kinematic || b.locks || b.sampled || b.children))
        throw std::runtime_error("impact requires an unconstrained dynamic solid");
      if (b.parent >= 0 && bodies[b.parent].impact) throw std::runtime_error("impact body cannot drive a follower");
    }
    for (auto &c : scene.joints)
      if (bodies[c.a].impact || bodies[c.b].impact)
        throw std::runtime_error("remove joints from impact bodies");
  }
  if (settings.needs_events()) glue->enable_dust(scene.joints);
  size_t bonds = variable_step || scene.has_fields ? 0 : glue->assemble(
      scene.joints, [this](const Shape *shape, float mass) { return dynamic_mass(shape, mass, 0); });
  for (auto &c : scene.joints)
    if (c.enabled && c.nocoll)
      filter->acquire(PairFilter::key(c.a, c.b));
  add_constraints(scene.joints);
  stats.constraints += bonds;
  sys.OptimizeBroadPhase();
}

static void check_interval(const Settings &settings, int sample) {
  if (sample < 0 || sample >= settings.f1 - settings.f0)
    throw std::out_of_range("frame interval outside simulation range");
}

// Compose the authored offset with the live (possibly glued) parent.
// Predict one substep from its rigid motion, then resample after contacts.
static void follow(const Body &parent, fracture::Glue &glue, int index, float dt, RVec3 &p, Quat &q) {
  RVec3 origin = parent.GetPosition();
  Quat rotation = parent.GetRotation();
  glue.pose(index, parent, origin, rotation);
  p = origin + rotation * Vec3(p);
  q = rotation * q;
  if (dt > 0 && !parent.IsStatic()) {
    Vec3 angular_step = parent.GetAngularVelocity() * dt;
    float angle = angular_step.Length();
    if (angle > 1e-6f) {  // Match Jolt's Body::AddRotationStep.
      Quat turn = Quat::sRotation(angular_step / angle, angle);
      RVec3 center = parent.GetCenterOfMassPosition();
      p = center + turn * Vec3(p - center);
      q = turn * q;
    }
    p += dt * parent.GetLinearVelocity();
  }
}

void Solver::begin_frame(int sample) {
  check_interval(settings(), sample);
  state->collider_shapes.clear();
  state->solids.begin_frame();
  state->chip_solids.begin_frame();
  state->apply_changes(sample + 1);
  constexpr int a = 0, b2 = 1;
  auto &bi = state->sys.GetBodyInterfaceNoLock();
  for (size_t i : state->kin) {
    auto &b = state->bodies[i];
    if (settings().time_scale == 0 && b.samples->animated[b2] == 1) {
      // Animation still advances during a physics pause. Synchronize without
      // turning the entire paused displacement into a release velocity.
      auto &pose = b.parent < 0 ? b.samples->track[b2] : b.samples->relative[b2];
      RVec3 p(pose.p[0], pose.p[1], pose.p[2]);
      Quat q = to_quat(pose);
      if (b.parent >= 0)
        follow(*state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[b.parent]), *state->glue, b.parent, 0, p, q);
      bi.SetMotionType(state->ids[i], EMotionType::Kinematic, EActivation::Activate);
      state->update_locks(i);
      bi.SetPositionRotationAndVelocity(state->ids[i], p, q, Vec3::sZero(), Vec3::sZero());
      bi.InvalidateContactCache(state->ids[i]);
      continue;
    }
    if (b.samples->animated[a] == b.samples->animated[b2]) continue;
    // MoveKinematic left the last substep's COM and angular velocities in
    // the body. SetMotionType preserves both on release. Recapture starts
    // at the simulated pose, not the unused animation on the preceding frame.
    if (b.samples->animated[b2] == 2) {
      bi.SetLinearAndAngularVelocity(state->ids[i], Vec3::sZero(), Vec3::sZero());
    } else if (b.samples->animated[b2]) {
      auto &start = b.samples->track[a];
      RVec3 pos = bi.GetPosition(state->ids[i]);
      Quat rot = bi.GetRotation(state->ids[i]);
      for (int d = 0; d < 3; ++d) start.p[d] = float(pos[d]);
      for (int d = 0; d < 4; ++d) start.q[d] = rot.GetXYZW()[d];
    }
    bi.SetMotionType(state->ids[i], b.samples->animated[b2] ? EMotionType::Kinematic : EMotionType::Dynamic, EActivation::Activate);
    // The world-space lock frame depends on the simulated release pose.
    if (!b.samples->animated[b2] && (b.locks & 7)) {
      auto &body = *state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[i]);
      if (state->next_release == state->releases.size())
        state->releases.push_back({body.GetCenterOfMassPosition(), body.GetRotation()});
      else {
        auto &a = state->releases[state->next_release];
        // Avoid rounding the centre through an origin/offset round trip.
        body.SetPositionAndRotationInternal(-(a.rotation * body.GetShape()->GetCenterOfMass()), a.rotation);
        body.AddPositionStep(a.center);
      }
      ++state->next_release;
    }
    state->update_locks(i);
    bi.InvalidateContactCache(state->ids[i]);
  }
}

void Solver::State::index_statics() {
  statics.clear();
  // The thin-surface envelope can include large empty spaces. Index all
  // static bounds in preorder: a ray inside the envelope can also hit a
  // thick collider. A miss skips the entire subtree without a Jolt query.
  if (surfaces.IsValid()) {
    std::vector<AABox> boxes;
    for (auto id : ids) {
      auto *body = sys.GetBodyLockInterfaceNoLock().TryGetBody(id);
      if (body && body->IsStatic()) boxes.push_back(body->GetWorldSpaceBounds());
    }
    auto build = [&](auto &self, auto begin, auto end) -> void {
      size_t node = statics.size();
      auto &box = statics.emplace_back().bounds;
      for (auto it = begin; it != end; ++it) box.Encapsulate(*it);
      if (end - begin == 1) {
        statics[node].skip = node + 1;
        return;
      }
      int axis = box.GetExtent().GetHighestComponentIndex();
      auto mid = begin + (end - begin) / 2;
      std::nth_element(begin, mid, end, [axis](const AABox &a, const AABox &b) {
        return a.GetCenter()[axis] < b.GetCenter()[axis];
      });
      self(self, begin, mid);
      self(self, mid, end);
      statics[node].skip = statics.size();
    };
    if (!boxes.empty()) build(build, boxes.begin(), boxes.end());
  }
}

// Mirror Jolt's broadphase slab test. The rounded ray direction can
// reach a face just outside the box of the two simulated endpoints.
bool Solver::State::near_static(Vec3 origin, Vec3 delta, float fraction) const {
  RayInvDirection inverse(delta);
  for (size_t i = 0; i < statics.size();) {
    const auto &node = statics[i];
    // Reject only when an entire slab lies outside the ray interval.
    // Jolt substitutes 1 for parallel components, where an actual hit
    // must straddle the origin. Leave cross-axis overlap to the cast.
    Vec3 a = (node.bounds.mMin - origin) * inverse.mInvDirection;
    Vec3 b = (node.bounds.mMax - origin) * inverse.mInvDirection;
    auto after = Vec3::sGreaterOrEqual(Vec3::sMin(a, b), Vec3::sReplicate(fraction));
    auto before = Vec3::sLess(Vec3::sMax(a, b), Vec3::sZero());
    if (UVec4::sOr(after, before).TestAnyXYZTrue()) i = node.skip;
    else if (node.skip == i + 1) return true;
    else ++i;
  }
  return false;
}

void Solver::State::resize_step(float u) {
  for (auto &resize : resizing) {
    Vec3 scale = (1 - u) * resize.start + u * resize.end;
    for (int d = 0; d < 3; ++d) bodies[resize.index].xf.s[d] = scale[d];
    reshape(resize.index);
  }
}

void Solver::step(int sample, int k, const HostSampler &host) {
  check_interval(settings(), sample);
  if (k < 0 || k >= settings().substeps) throw std::out_of_range("invalid substep");
  auto &sys = state->sys;
  auto &bi = sys.GetBodyInterfaceNoLock();
  auto &locks = sys.GetBodyLockInterfaceNoLock();
  auto &bodies = state->bodies;
  auto &surfaces = state->surfaces;
  auto &sweeps = state->sweeps;
  auto &filter = state->filter;
  const int tick = sample + 1, steps = state->settings.substeps;
  constexpr int a = 0, b2 = 1;
  const float dt = state->settings.step_seconds();
  if (dt == 0) return;
  state->glue->set_step(dt, k, steps);
  struct StaticFilter final : BodyFilter {
    const CollisionGroup *group;
    bool ShouldCollideLocked(const Body &other) const override {
      return group->CanCollide(other.GetCollisionGroup());
    }
  } allowed;
  float u = float(k + 1) / steps;
  state->resize_step(u);
  if (settings().debris > 0)
    for (auto &resize : state->resizing)
      state->collider_shapes.push_back(bi.GetShape(state->ids[resize.index]));
  for (size_t i : state->kin) {
    auto &b = bodies[i];
    auto &tr = b.parent < 0 ? b.samples->track : b.samples->relative;
    if (b.samples->animated[b2] != 1) continue;
    Vec3 pa(tr[a].p[0], tr[a].p[1], tr[a].p[2]), pb(tr[b2].p[0], tr[b2].p[1], tr[b2].p[2]);
    Quat q = to_quat(tr[a]).SLERP(to_quat(tr[b2]), u);
    RVec3 p(pa + (pb - pa) * u);
    if (b.parent >= 0) {
      // On recapture only the destination offset is meaningful.
      if (b.samples->animated[a] != 1) {
        p = RVec3(pb);
        q = to_quat(tr[b2]);
      }
      follow(*locks.TryGetBody(state->ids[b.parent]), *state->glue, b.parent, dt, p, q);
      if (b.samples->animated[a] != 1) {
        auto &start = b.samples->track[a];
        RVec3 from(start.p[0], start.p[1], start.p[2]);
        p = from + (p - from) * u;
        q = to_quat(start).SLERP(q, u);
      }
    }
    // Validate the same centre-of-mass displacement and rotation Jolt
    // will use, including recapture and parent motion.
    auto &body = *locks.TryGetBody(state->ids[i]);
    Vec3 delta(p + q * body.GetShape()->GetCenterOfMass() - body.GetCenterOfMassPosition());
    Vec3 omega = (q * body.GetRotation().Conjugated()).GetAngularVelocity(dt);
    if (!((delta / dt).Abs().ReduceMax() <= coordinate_limit && omega.Length() <= coordinate_limit))
      throw std::runtime_error(std::to_string(b.id) + ": track velocity out of range");
    if (delta.Length() > 2 * body.GetShape()->GetInnerRadius()) state->stats.fast_kinematic.add(i);
    bi.MoveKinematic(state->ids[i], p, q, dt);
  }
  if (!state->fields.empty()) state->apply_fields(tick, host);
  state->motions.clear();
  const BodyID *active = sys.GetActiveBodiesUnsafe(EBodyType::RigidBody);
  uint count = sys.GetNumActiveBodies(EBodyType::RigidBody);
  // Kinematic sheets can cross sleeping bodies without waking them.
  bool moving_panels = false;
  for (size_t i : state->panel_ids)
    if (bodies[i].samples->animated[b2] == 1) {
      auto &panel = *locks.TryGetBody(state->ids[i]);
      if (!state->thin(i, panel.GetShape())) continue;
      if (panel.GetLinearVelocity() != Vec3::sZero() || panel.GetAngularVelocity() != Vec3::sZero()) {
        moving_panels = true;
        break;
      }
    }
  if (moving_panels) {
    state->panels.update(state->panel_frame(), {}, true);
    sys.GetBodies(state->all_bodies);
    active = state->all_bodies.data();
    count = uint(state->all_bodies.size());
  }
  auto &before = state->glue->before;
  std::fill(before.begin(), before.end(), fracture::Glue::Before{});
  for (uint j = 0; j < count; ++j) {
    Body *body = locks.TryGetBody(active[j]);
    if (moving_panels && !body->IsInBroadPhase()) continue;
    if (!before.empty())
      before[body->GetUserData()] = {body->GetLinearVelocity(), body->GetAngularVelocity()};
    auto &b = bodies[body->GetUserData()];
    if ((moving_panels || surfaces.IsValid()) && body->IsDynamic()) {
      state->motions.push_back({body, body->GetCenterOfMassPosition(), body->GetRotation()});
    }
    if (body->IsActive() && b.deact && (body->GetLinearVelocity().LengthSq() >= Square(double(b.linear_sleep)) ||
                    body->GetAngularVelocity().LengthSq() >= Square(double(b.angular_sleep))))
      body->ResetSleepTimer();
  }
  if (sys.Update(dt, 1, &state->temp, &state->jobs) != EPhysicsUpdateError::None) {
    throw std::runtime_error("Jolt ran out of collision capacity at frame " +
                             std::to_string(tick));
  }
  if (moving_panels) state->panels.update(state->panel_frame(), {}, false);
  sweeps.clear();
  for (auto &motion : state->motions) {
    Body *body = motion.body;
    // A compound's COM can be in a gap. Follow each convex leaf, even
    // when glue has regrouped compounds under a new center of mass.
    auto sweep = [&](auto &self, const Shape *shape, Vec3 offset, Quat rotation) -> void {
      if (shape->GetSubType() == EShapeSubType::OffsetCenterOfMass) {
        auto *shift = static_cast<const OffsetCenterOfMassShape *>(shape);
        self(self, shift->GetInnerShape(), offset - rotation * shift->GetOffset(), rotation);
      } else if (shape->GetSubType() == EShapeSubType::RotatedTranslated) {
        auto *rotated = static_cast<const RotatedTranslatedShape *>(shape);
        self(self, rotated->GetInnerShape(), offset, rotation * rotated->GetRotation());
      } else if (shape->GetType() == EShapeType::Compound) {
        auto *compound = static_cast<const CompoundShape *>(shape);
        auto visit = [&](const CompoundShape::SubShape &child) {
          self(self, child.mShape, offset + rotation * child.GetPositionCOM(), rotation * child.GetRotation());
        };
        const Shape *first = compound->GetSubShape(0).mShape;
        if (first->GetSubType() != EShapeSubType::UserConvex1 ||
            !static_cast<const MarginShape *>(first)->triangle()) {
          for (auto &child : compound->GetSubShapes()) visit(child);
          return;
        }
        // Bound the completed step, including solver corrections. Each
        // point travels at most the translation plus its rotation chord.
        auto bounds = shape->GetLocalBounds();
        float radius = offset.Length() + Vec3::sMax(bounds.mMin.Abs(), bounds.mMax.Abs()).Length();
        Quat turn = body->GetRotation() * motion.rotation.Conjugated();
        Vec3 travel = body->GetCenterOfMassPosition() - motion.from;
        Vec3 pad = Vec3::sReplicate(2 * radius * turn.GetXYZ().Length());
        auto start = Mat44::sRotationTranslation(motion.rotation * rotation, motion.from + motion.rotation * offset);
        AABox path = bounds.Transformed(start);
        path.Encapsulate(AABox(path.mMin + travel, path.mMax + travel));
        path.ExpandBy(pad);
        auto &indices = state->candidates;
        indices.clear();
        auto query = [&](AABox box) {
          // Pull the swept target into the initial compound frame.
          box.Encapsulate(AABox(box.mMin - travel, box.mMax - travel));
          box.ExpandBy(pad);
          auto &hits = state->query_hits;
          if (hits.size() < compound->GetNumSubShapes()) hits.resize(compound->GetNumSubShapes());
          int n = compound->GetIntersectingSubShapes(box.Transformed(start.InversedRotationTranslation()),
                                                     hits.data(), int(hits.size()));
          indices.insert(indices.end(), hits.begin(), hits.begin() + n);
        };
        if (path.Overlaps(surfaces)) {
          for (size_t i = 0; i < state->statics.size();) {
            auto &node = state->statics[i];
            if (!path.Overlaps(node.bounds)) i = node.skip;
            else if (++i == node.skip) query(node.bounds);
          }
        }
        if (moving_panels) state->panels.visit_bounds(path, query);
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
        for (uint i : indices) visit(compound->GetSubShape(i));
      } else {
        RVec3 start = motion.from + motion.rotation * offset;
        sweeps.push_back({body, start, shape, offset, rotation});
      }
    };
    sweep(sweep, body->GetShape(), Vec3::sZero(), Quat::sIdentity());
  }
  // LinearCast rotates first and only sweeps translation. The position
  // solver can subsequently move the COM again without any cast. A convex
  // body's inscribed ball survives every rotation. Keep its centre on the
  // incident side if the completed step crossed a finite face.
  for (auto &sweep : sweeps) {
    Body &body = *sweep.body;
    RVec3 end = body.GetCenterOfMassPosition() + body.GetRotation() * sweep.offset;
    Vec3 delta(end - sweep.from);
    AABox path(sweep.from, sweep.from);
    path.Encapsulate(end);
    allowed.group = &body.GetCollisionGroup();
    auto static_crossing = [&](const RRayCast &ray, dust::Crossing &hit, Vec3 &point, Vec3 &normal) {
      RayCastSettings cast;
      cast.mTreatConvexAsSolid = false;
      sys.GetNarrowPhaseQueryNoLock().CastRay(ray, cast, hit,
          SpecifiedBroadPhaseLayerFilter(BPLayers::NON_MOVING), {}, allowed);
      if (!hit.HadHit()) return false;
      point = ray.GetPointOnRay(hit.mHit.mFraction);
      normal = locks.TryGetBody(hit.mHit.mBodyID)->GetWorldSpaceSurfaceNormal(hit.mHit.mSubShapeID2, point);
      if (normal.Dot(ray.mDirection) > 0) normal = -normal;
      return true;
    };
    dust::Crossing hit;
    Vec3 contact, normal, surface_velocity = Vec3::sZero();
    if (path.Overlaps(surfaces) && !delta.IsNearZero(1.e-14f) &&
        state->near_static(sweep.from, delta, hit.GetEarlyOutFraction()))
      static_crossing(RRayCast(sweep.from, delta), hit, contact, normal);
    dust::Hit panel;
    auto panel_body = [&](size_t index) { return locks.TryGetBody(state->ids[state->panel_ids[index]]); };
    bool pushed = moving_panels && state->panels.crossing(sweep.from, end, panel, [&](size_t index) {
          auto *other = panel_body(index);
          return other->IsKinematic() && state->thin(state->panel_ids[index], other->GetShape()) &&
                 allowed.ShouldCollideLocked(*other);
        }) && panel.fraction < hit.GetEarlyOutFraction();
    if (pushed) {
      contact = panel.point;
      normal = panel.normal;
      surface_velocity = panel_body(panel.body)->GetPointVelocity(contact);
    } else if (!hit.HadHit()) continue;
    // Project the incident support point back to the face. Keep the
    // tangential motion and spin, remove only closing normal velocity.
    Quat rotation = body.GetRotation() * sweep.rotation;
    auto support = [&](Vec3 n) { return support_distance(sweep.shape, rotation.Conjugated() * -n); };
    Vec3 velocity = body.GetLinearVelocity();
    auto remove_closing_speed = [&] {
      float vn = (velocity - surface_velocity).Dot(normal);
      if (vn < 0) velocity -= vn * normal;
    };
    Vec3 correction = (support(normal) - normal.Dot(Vec3(end - contact))) * normal;
    if (!pushed) {
      // Sliding along the first face can put the centre through a second
      // one at a concave edge. Sweep each projected destination from the
      // original side, including any displacement due to support.
      for (uint i = 0; ; ++i) {
        remove_closing_speed();
        Vec3 travel = (end + correction) - sweep.from;
        dust::Crossing next;
        if (travel.IsNearZero(1.e-14f) ||
            !static_crossing(RRayCast(sweep.from, travel), next, contact, normal))
          break;
        float depth = support(normal) - normal.Dot(Vec3(end + correction - contact));
        if (depth <= 0) break;
        // Bound repeated projections in a tight or infeasible corner.
        // On the last pass stop along the swept path before contact.
        if (i + 1 >= sys.GetPhysicsSettings().mNumPositionSteps) {
          float approach = -normal.Dot(travel);
          float fraction = approach > 0 ? std::max(0.f, 1 - depth / approach) : 0;
          correction = fraction * travel - delta;
          remove_closing_speed();
          break;
        }
        correction += depth * normal;
      }
    }
    // The panel can move a sleeping body farther than its original path.
    // Stop the push where its support first reaches a fixed obstruction.
    if (pushed && !correction.IsNearZero(1.e-14f)) {
      // Cast the leaf itself. A centre ray misses walls within the
      // support radius and cannot determine clearance at finite edges.
      RShapeCast cast(sweep.shape, Vec3::sOne(), RMat44::sRotationTranslation(rotation, end), correction);
      ShapeCastSettings settings;
      settings.mBackFaceModeTriangles = EBackFaceMode::CollideWithBackFaces;
      settings.mUseShrunkenShapeAndConvexRadius = true;
      struct Obstruction final : ClosestHitCollisionCollector<CastShapeCollector> {
        Vec3 direction;
        void AddHit(const ShapeCastResult &hit) override {
          // Resting on a floor must not mask a later wall during a slide.
          if (hit.mFraction > 0 || hit.mPenetrationAxis.Dot(direction) > 0)
            ClosestHitCollisionCollector::AddHit(hit);
        }
      } block;
      block.direction = correction;
      sys.GetNarrowPhaseQueryNoLock().CastShape(cast, settings, end, block,
          SpecifiedBroadPhaseLayerFilter(BPLayers::NON_MOVING), {}, allowed);
      if (block.HadHit()) {
        correction *= block.mHit.mFraction;
        normal = (-block.mHit.mPenetrationAxis).NormalizedOr(normal);
        surface_velocity = Vec3::sZero();
      }
    }
    bi.SetPosition(body.GetID(), body.GetPosition() + correction, EActivation::Activate);
    if (pushed) remove_closing_speed();
    if (velocity != body.GetLinearVelocity()) bi.SetLinearVelocity(body.GetID(), velocity);
    ++state->stats.recoveries;
  }
  // A contact can change the predicted parent pose. Align the final
  // collision pose with playback before capture or release.
  if (k + 1 == steps) {
    for (size_t i : state->kin) {
      auto &b = bodies[i];
      if (b.parent < 0 || b.samples->animated[b2] != 1) continue;
      auto &offset = b.samples->relative[b2];
      RVec3 p(offset.p[0], offset.p[1], offset.p[2]);
      Quat q = to_quat(offset);
      follow(*locks.TryGetBody(state->ids[b.parent]), *state->glue, b.parent, 0, p, q);
      bi.SetPositionAndRotation(state->ids[i], p, q, EActivation::DontActivate);
    }
  }
  state->stats.broken += state->glue->advance();
  for (auto &c : state->cons) {
    if (!c.breakable || !c.live || !c.c->GetEnabled()) continue;
    float m = 0;
    if (c.type == "FIXED") {
      auto *fc = static_cast<FixedConstraint *>(c.c.GetPtr());
      m = std::max(fc->GetTotalLambdaPosition().Abs().ReduceMax(), fc->GetTotalLambdaRotation().Abs().ReduceMax());
    } else if (c.type == "POINT") {
      m = static_cast<PointConstraint *>(c.c.GetPtr())->GetTotalLambdaPosition().Abs().ReduceMax();
    } else if (c.type == "HINGE") {
      auto *hc = static_cast<HingeConstraint *>(c.c.GetPtr());
      auto r = hc->GetTotalLambdaRotation();
      m = std::max({hc->GetTotalLambdaPosition().Abs().ReduceMax(), std::abs(r[0]), std::abs(r[1]),
                    std::abs(hc->GetTotalLambdaRotationLimits())});
    } else if (c.type == "SLIDER") {
      auto *sc = static_cast<SliderConstraint *>(c.c.GetPtr());
      auto t = sc->GetTotalLambdaPosition();
      m = std::max({std::abs(t[0]), std::abs(t[1]), std::abs(sc->GetTotalLambdaPositionLimits()),
                    sc->GetTotalLambdaRotation().Abs().ReduceMax()});
    } else {
      auto *six = static_cast<SixDOFConstraint *>(c.c.GetPtr());
      m = std::max({six->GetTotalLambdaPosition().Abs().ReduceMax(),
                    six->GetTotalLambdaRotation().Abs().ReduceMax(),
                    six->GetTotalLambdaMotorTranslation().Abs().ReduceMax(),
                    six->GetTotalLambdaMotorRotation().Abs().ReduceMax()});
    }
    if (m / dt >= c.break_force) {
      size_t index = size_t(&c - state->cons.data());
      auto *joint = static_cast<TwoBodyConstraint *>(c.c.GetPtr());
      auto &a = *locks.TryGetBody(c.a);
      state->glue->rupture(a.GetCenterOfMassTransform() * joint->GetConstraintToBody1Matrix().GetTranslation(),
                           unsigned(a.GetUserData()), unsigned(locks.TryGetBody(c.b)->GetUserData()),
                           index, c.authored_fixed && settings().needs_events(), m);
      c.c->SetEnabled(false);
      c.live = false;
      state->breaks.push_back({index, tick});
      // Bullet only skips collisions between a constrained pair while the constraint is enabled
      // (btRigidBody::checkCollideWithOverride), so broken pieces collide again.
      if (filter->release(c.pair)) {
        state->refresh(c.a);
        state->refresh(c.b);
      }
      ++state->stats.broken;
    }
  }
  if (!state->glue->strikes.empty()) state->split(tick, k+1);
}

}  // namespace physika::rigid
