// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include "margin_shape.h"
#include "solvers/dust/sweep.h"
#include <Jolt/Physics/Collision/CollisionDispatch.h>
#include <limits>
#include <system_error>
#include <numeric>
#ifdef __linux__
#include <fstream>
#include <sched.h>
#endif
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
#include <Jolt/Physics/Constraints/DistanceConstraint.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/Constraints/PointConstraint.h>

#include <Jolt/Physics/Constraints/SliderConstraint.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>

JPH_NAMESPACE_BEGIN
// Called after constraint impulses, before Jolt clears the applied loads.
// The velocity change measures the residual impulse per unit mass, including
// every contact and joint. A row that carried no load cannot support a body.
bool physika_balanced(ContactListener *listener, const Body &body, Vec3 gravity, float dt, const PhysicsSettings &ps) {
  const auto &before = static_cast<physika::fracture::Glue *>(listener)->before[body.GetUserData()];
  auto *motion = body.GetMotionProperties();
  Vec3 load = gravity * motion->GetGravityFactor() + body.GetAccumulatedForce() * motion->GetInverseMass();
  // Cancellation of the support impulse leaves float roundoff, including
  // spin from the contact lever. Compare in point-velocity units.
  float noise_sq = load.LengthSq() * Square(std::numeric_limits<float>::epsilon() * ps.mTimeBeforeSleep);
  auto balanced = [&](Vec3 speed, Vec3 incoming, Vec3 acceleration, float radius) {
    Vec3 residual = speed - incoming;
    Vec3 carried = acceleration * dt - residual;
    // Require the solver to have cancelled at least as much of the load
    // as remains. This scales down with the load even in weak gravity.
    if (residual.LengthSq() > carried.LengthSq()) return false;

    // A steady glide or spin has zero acceleration too. Only allow motion
    // small enough to reverse within the dwell at the observed acceleration.
    return speed.LengthSq() * Square(radius) <= noise_sq ||
           speed.LengthSq() * Square(dt) <= residual.LengthSq() * Square(ps.mTimeBeforeSleep);
  };
  return balanced(body.GetLinearVelocity(), before.v, load, 1.f)
      && balanced(body.GetAngularVelocity(), before.w,
                  motion->MultiplyWorldSpaceInverseInertiaByVector(body.GetRotation(), body.GetAccumulatedTorque()),
                  body.GetShape()->GetLocalBounds().GetExtent().ReduceMax());
}
JPH_NAMESPACE_END

namespace physika::rigid {
// Jolt accepts plain function pointers. Select once per system so concurrent
// worlds never need shared mutable state.
template <auto getter, core::Mix rule>
static float mix_bodies(const Body &a, const SubShapeID &, const Body &b, const SubShapeID &) {
  return core::combine(rule, (a.*getter)(), (b.*getter)());
}
template <auto getter> static auto contact_function(core::Mix rule) {
  using M = core::Mix;
  switch (rule) {
    case M::product: return &mix_bodies<getter, M::product>;
    case M::minimum: return &mix_bodies<getter, M::minimum>;
    case M::maximum: return &mix_bodies<getter, M::maximum>;
    case M::geometric_mean: return &mix_bodies<getter, M::geometric_mean>;
    case M::average: return &mix_bodies<getter, M::average>;
  }
  std::abort();
}

// Measure support relative to the actual COM, including offset children.
static Vec3 support_point(const Shape *moving, Vec3 local) {
  if (moving->GetSubType() == EShapeSubType::Scaled) {
    auto *scaled = static_cast<const ScaledShape *>(moving);
    return scaled->GetScale() * support_point(scaled->GetInnerShape(), local * scaled->GetScale());
  }
  ConvexShape::SupportBuffer buffer;
  auto *support = static_cast<const ConvexShape *>(moving)->GetSupportFunction(
      ConvexShape::ESupportMode::IncludeConvexRadius, buffer, Vec3::sOne());
  Vec3 point = support->GetSupport(local);
  // Choose the centre of tied support vertices. A box support map
  // otherwise picks an arbitrary corner for an axis-aligned impact.
  Shape::SupportingFace face;
  moving->GetSupportingFace(SubShapeID(), -local, Vec3::sOne(), Mat44::sIdentity(), face);
  Vec3 sum = Vec3::sZero();
  uint count = 0;
  for (Vec3 v : face) if (std::abs(local.Dot(v - point)) <= 4 * FLT_EPSILON * point.Length()) {
    sum += v;
    ++count;
  }
  return count ? sum / float(count) : point;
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

uint64_t Solver::contact_bytes() const { return state->glue->contact_bytes(); }
std::vector<dust::Event> &Solver::reports() { return state->glue->reports; }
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
      state->fields.emplace(index,std::move(f));
    return;
  }
  if (change.meshes.empty() && change.fields.empty() && change.loads.empty()) return;
  auto &next = state->changes[tick];
  next.loads = std::move(change.loads);
  next.meshes = std::move(change.meshes);
  next.fields = std::move(change.fields);
}
Solver::Motion Solver::motion(size_t i, int tick) {
  auto &b = state->bodies[i];
  auto &body = *state->sys.GetBodyLockInterfaceNoLock().TryGetBody(state->ids[i]);
  auto p = body.GetPosition();
  auto q = body.GetRotation();
  auto v = state->glue->pose(i, body, p, q);
  auto w = body.GetAngularVelocity();
  // Tick zero precedes the projection onto rigid motion. A private
  // kinematic support does not change the authored piece type.
  if (!state->glue->substep) state->glue->initial_motion(i, v, w);
  bool pinned = body.IsKinematic() && state->glue->structural_pin(i);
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
          {b.xf.s[0],b.xf.s[1],b.xf.s[2]}, b.mass,
          (body.IsDynamic() || (pinned && b.deact)) && !body.IsActive(),
          body.IsKinematic() && !pinned, state->roots.empty() || body.IsInBroadPhase()};
}

const Stats &Solver::stats() const { return state->stats; }

// Motion capture and sweep preparation are cheap. Amortize their
// dispatch over six integration batches of bodies still moving.
static constexpr size_t integration_batch = 64;
static size_t motion_workers(size_t count) {
  constexpr size_t grain = 6 * integration_batch;
  return (count + grain - 1) / grain;
}

#ifdef __linux__
// Small pools exchange short jobs and barriers with the calling thread on
// every substep. Keep workers in its shared cache when the whole pool fits.
// Never change the host thread or expand its inherited CPU allowance.
static void place_workers(JobSystemThreadPool &jobs, int threads) {
  cpu_set_t allowed;
  if (threads < 2 || sched_getaffinity(0, sizeof(allowed), &allowed) || CPU_COUNT(&allowed) <= threads) return;
  int cpu = sched_getcpu();
  if (cpu < 0 || cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &allowed)) return;
  auto base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index";
  for (int index = 0; ; ++index) {
    auto cache = base + std::to_string(index);
    int level;
    if (!(std::ifstream(cache + "/level") >> level)) return;
    if (level < 3) continue;  // Private caches can include both SMT siblings.
    std::ifstream list(cache + "/shared_cpu_list");
    if (!list) return;
    cpu_set_t local;
    CPU_ZERO(&local);
    for (;;) {
      int first, last;
      if (!(list >> first) || first < 0) return;
      last = first;
      if (list.peek() == '-') {
        list.get();
        if (!(list >> last) || last < first) return;
      }
      for (int i = first; i <= last && i < CPU_SETSIZE; ++i)
        if (CPU_ISSET(i, &allowed)) CPU_SET(i, &local);
      if (list.get() != ',') break;
    }
    if (CPU_COUNT(&local) < threads || !CPU_ISSET(cpu, &local)) continue;
    jobs.SetThreadInitFunction([local](int) { sched_setaffinity(0, sizeof(local), &local); });
    return;
  }
}
#endif

static bool has_enabled_joints(const RigidSetup &scene) {
  if (scene.joints.empty()) return false;
  for (const auto &joint : scene.joints)
    if (joint.enabled) return true;
  for (const auto &[frame, change] : scene.changes)
    for (const auto &[i, joint] : change.joints)
      if (joint.enabled) return true;
  return false;
}

Solver::State::State(RigidSetup scene, int threads)
    : settings(scene.settings), bodies(std::move(scene.bodies)), ids(bodies.size()) {
  // Fracture can grow the body set. Debris and field jobs share this
  // pool and their parallel work is independent of motion batches.
  bool impact = false;
  size_t movable = 0;
  for (const auto &b : bodies) {
    if (b.impact) {
      impact = true;
      break;
    }
    if (b.active || b.kinematic) ++movable;
  }
  if (!impact && settings.debris <= 0 && !scene.has_fields) {
    // Joints tie bodies into shared solver islands. Budget those worlds
    // by the coarser motion work. Without joints, allow one full integration
    // batch (four narrow-phase batches) per thread, including the caller.
    int useful = int(has_enabled_joints(scene) ? motion_workers(movable) : movable / integration_batch);
    threads = std::min(threads, std::max(1, useful));
  }
  // Finish constructing the pool before starting workers so a failed thread
  // allocation can unwind and join workers already started.
  try {
#ifdef __linux__
    place_workers(jobs, threads);
#endif
    jobs.Init(cMaxPhysicsJobs, cMaxPhysicsBarriers, std::max(0, threads - 1));
  } catch (const std::system_error &e) {
    if (e.code() != std::errc::resource_unavailable_try_again && e.code() != std::errc::not_enough_memory)
      throw;
    throw std::runtime_error("Insufficient resources to start " + std::to_string(threads - 1) +
                             " solver workers. Use fewer engine threads or raise memory and process limits.");
  }

  programs = std::move(scene.programs);
  changes = std::move(scene.changes);
  for (auto &[frame, change] : changes)
    for (auto &[i, scale] : change.sizes) bodies[i].sampled = true;
  const auto &gravity = settings.gravity;
  const uint n = (uint)bodies.size();
  // 32 pairs/contacts per body, within Jolt's hard limits (100k bodies would overflow them)
  // Compound, mesh and newly fractured bodies can contribute many
  // subshape pairs even in worlds with very few initial bodies.
  const bool complex = impact || std::any_of(bodies.begin(), bodies.end(), [](const auto& b) {
    return b.children || b.shape->kind == "MESH";
  });
  const uint minimum = complex ? 65536 : uint(std::clamp<uint64_t>(uint64_t(n) * (n - 1) / 2, 1024, 65536));
  const uint pairs = std::min<uint>(std::max(minimum, n * 32), PhysicsSystem::cMaxBodyPairsLimit);
  const uint contacts = std::min<uint>(std::max(minimum, n * 32), PhysicsSystem::cMaxContactConstraintsLimit);
  const uint capacity = impact ? std::min(n + 65536, PhysicsSystem::cMaxBodiesLimit) : n;
  // Reserve before Update takes Jolt locks or dispatches jobs. In addition
  // to the maximum constraint buffer, allow eight index arrays per contact,
  // CCD and island work per body, joint indices and the in-flight pair queue.
  const uint64_t bytes = uint64_t(contacts) * (ContactConstraintManager::cMaxConstraintSize + 32)
                       + uint64_t(capacity) * 1024 + scene.joints.size() * 128ull + (1u << 20);
  if (bytes > SIZE_MAX) throw std::bad_alloc();
  temp = std::make_unique<TempAllocatorImpl>(size_t(bytes));
  sys.Init(capacity, 0, pairs, contacts, bpl, ovb, olp);
  sys.SetGravity(Vec3(gravity[0], gravity[1], gravity[2]));
  float thinnest = minimum_half_extent(bodies);
  const float slop = std::min(0.0001f, 0.02f * thinnest);
  PhysicsSettings ps = sys.GetPhysicsSettings();
  ps.mNumVelocitySteps = (uint)settings.iterations;  // Blender's solver iterations; Jolt's default is also 10
  ps.mPenetrationSlop = slop;  // Jolt's default (2 cm) is game scale
  // Avoid speculative contacts across an entire intervening sheet.
  ps.mSpeculativeContactDistance = std::min(thinnest, 0.005f);
  // The authored velocity limits gate the full dwell. Jolt's three
  // displacement probes qualify quiet bodies for the shorter dwell.
  ps.mTimeBeforeSleep = 0.5f;
  ps.mPointVelocitySleepThreshold = coordinate_limit;
  sys.SetPhysicsSettings(ps);
  sys.SetCombineFriction(contact_function<&Body::GetFriction>(settings.contact.friction));
  sys.SetCombineRestitution(contact_function<&Body::GetRestitution>(settings.contact.restitution));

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
    if (settings.debris > 0) chip_solids.add(*body, bodies[i]);
    bounds.Encapsulate(body->GetWorldSpaceBounds());
    // Blender origins can start outside their collision geometry.
    bounds.Encapsulate(Vec3(body->GetPosition()));
  }
  index_statics();
  glue = std::make_unique<fracture::Glue>(sys, ids, bodies, settings, impact);
  // Keep endpoints with sampled properties independently addressable.
  for (auto &[frame, change] : changes) {
    for (auto &[i, material] : change.materials) bodies[i].sampled = true;
    for (auto &[i, joint] : change.joints) {
      bodies[joint.a].sampled = true;
      bodies[joint.b].sampled = true;
    }
  }
  if (impact) {
    for (size_t i = 0; i < n; ++i) roots.push_back(i);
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
  size_t bonds = glue->assemble(
      scene.joints,
      [this](const Shape *shape, float mass) { return dynamic_mass(shape, mass, 0); });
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
  (void)glue.pose(index, parent, origin, rotation);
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
  // A sheet can cross even a thick obstacle before discrete contact.
  // Below the narrow phase tolerance a cast has no reliable inner core.
  bool sheets = false;
  for (auto id : ids) {
    auto *body = sys.GetBodyLockInterfaceNoLock().TryGetBody(id);
    if (body && !body->IsStatic() && State::sheet(body->GetShape())) {
      sheets = true;
      break;
    }
  }
  if (sheets || surfaces.IsValid()) {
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

void Solver::step(int sample, int k, const HostSampler &host, float start) {
  check_interval(settings(), sample);
  if (k < 0 || k >= settings().substeps) throw std::out_of_range("invalid substep");
  auto &sys = state->sys;
  auto &bi = sys.GetBodyInterfaceNoLock();
  auto &locks = sys.GetBodyLockInterfaceNoLock();
  auto &bodies = state->bodies;
  auto &surfaces = state->surfaces;
  auto &filter = state->filter;
  const int tick = sample + 1, steps = state->settings.substeps;
  constexpr int a = 0, b2 = 1;
  const float dt = state->settings.step_seconds();
  if (dt == 0) return;
  state->glue->set_step(dt, k, steps);
  struct Failure {
    size_t link;
    Vec3 linear, angular;
  };
  std::vector<Failure> welds;
  auto allow_contact = [&](const ConstraintRec &c) {
    if (filter->release(c.pair)) {
      state->refresh(c.a);
      state->refresh(c.b);
    }
  };
  auto rupture = [&](const Failure &failure, bool emit, bool opening = false) {
    auto &c = state->cons[failure.link];
    auto *joint = static_cast<TwoBodyConstraint *>(c.c.GetPtr());
    auto &a = *locks.TryGetBody(c.a);
    state->glue->rupture(a.GetCenterOfMassTransform() * joint->GetConstraintToBody1Matrix().GetTranslation(),
                         unsigned(a.GetUserData()), unsigned(locks.TryGetBody(c.b)->GetUserData()),
                         failure.link, emit, failure.linear, failure.angular, opening);
  };
  auto update_welds = [&](auto on_open) {
    const size_t ground = state->ids.size();
    std::vector<size_t> parent(ground + 1);
    std::iota(parent.begin(), parent.end(), size_t(0));
    auto root = [&](BodyID id) {
      const auto &body = *locks.TryGetBody(id);
      size_t i = body.IsStatic() ? ground : body.GetUserData();
      while (i != parent[i]) i = parent[i] = parent[parent[i]];
      return i;
    };
    for (const auto &c : state->cons) {
      if (!c.c || !c.live || !c.authored_fixed || !c.c->GetEnabled()) continue;
      auto a = root(c.a), b = root(c.b);
      parent[a] = b;
    }
    // A closed failure can open later when the last parallel path fails.
    // Publish that surface once without recording another joint failure.
    auto &closed = state->closed_welds;
    size_t keep = 0;
    for (auto link : closed) {
      const auto &c = state->cons.at(link);
      if (root(c.a) == root(c.b)) closed[keep++] = link;
      else {
        allow_contact(c);
        if (settings().needs_events()) on_open(link);
      }
    }
    closed.resize(keep);
    for (const auto &failure : welds) {
      const auto &c = state->cons[failure.link];
      bool open = root(c.a) != root(c.b);
      // A redundant weld can fail inside a rigid component. Restoring
      // contacts there makes penetration correction fight the intact path.
      if (open) allow_contact(c);
      rupture(failure, open && settings().needs_events());
      if (!open && (c.pair || settings().needs_events())) closed.push_back(failure.link);
    }
  };
  // Authored changes have already taken effect in begin_frame. The first
  // collision pass must see a seam opened by a disabled holding path.
  std::vector<size_t> opened;
  if (k == 0 && !state->closed_welds.empty())
    update_welds([&](size_t link) { opened.push_back(link); });

  struct StaticFilter final : BodyFilter {
    const CollisionGroup *group;
    bool ShouldCollideLocked(const Body &other) const override {
      return group->CanCollide(other.GetCollisionGroup());
    }
  };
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
  if (auto change = state->changes.find(tick); change != state->changes.end()) {
    const float mid = (k + 0.5f) / steps;
    auto interpolate = [mid](const auto &a, const auto &b) {
      return (1-mid)*Vec3(a[0],a[1],a[2]) + mid*Vec3(b[0],b[1],b[2]);
    };
    for (auto &[i, load] : change->second.loads) {
      if (!state->glue->receiver(i)) continue;
      auto force = interpolate(load.force, load.end_force);
      auto torque = interpolate(load.torque, load.end_torque);
      if (force != Vec3::sZero() || torque != Vec3::sZero())
        state->glue->apply(i, force, torque);
    }
  }
  if (!state->programs.empty()) state->apply_programs(start + k*dt, dt);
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
  // Capture incoming velocities alongside the sleep checks.
  auto &before = state->glue->before;
  std::fill(before.begin(), before.end(), fracture::Glue::Before{});
  size_t ranges = std::min<size_t>(state->jobs.GetMaxConcurrency(), motion_workers(count));
  const bool record_sweeps = moving_panels || !state->statics.empty();
  if (record_sweeps) state->motions.resize(count);
  state->parallel_ranges("Incoming motion", count, ranges, [&](size_t begin, size_t end) {
    for (size_t j = begin; j < end; ++j) {
      Body *body = locks.TryGetBody(active[j]);
      if (record_sweeps) state->motions[j].body = nullptr;
      if (moving_panels && !body->IsInBroadPhase()) continue;
      auto i = body->GetUserData();
      before[i] = {body->GetLinearVelocity(), body->GetAngularVelocity()};
      if (body->IsActive() && !state->glue->first_active[i])
        state->glue->first_active[i] = state->glue->substep;
      if (record_sweeps && body->IsDynamic() &&
          (moving_panels || surfaces.IsValid() || State::sheet(body->GetShape())))
        state->motions[j] = {body, body->GetCenterOfMassPosition(), body->GetRotation()};
      auto &b = bodies[i];
      if (body->IsActive() && b.deact && (before[i].v.LengthSq() >= Square(double(b.linear_sleep)) ||
                                          before[i].w.LengthSq() >= Square(double(b.angular_sleep))))
        body->ResetSleepTimer();
    }
  });
  // The velocity solve uses the frames before integration and position correction.
  for (auto &c : state->cons) {
    // Sleeping joints retain the previous solve's warm start, even across dt changes.
    c.solving = c.breakable && c.live && c.c->IsActive();
    if (!c.solving || (c.type != "HINGE" && c.type != "SLIDER")) continue;
    auto &joint = *static_cast<TwoBodyConstraint *>(c.c.GetPtr());
    auto frame = joint.GetConstraintToBody1Matrix();
    auto rotation = Mat44::sRotation(joint.GetBody1()->GetRotation());
    c.axis_a = rotation.Multiply3x3(frame.GetAxisX());
    c.axis_b = c.type == "HINGE"
        ? Mat44::sRotation(joint.GetBody2()->GetRotation()).Multiply3x3(joint.GetConstraintToBody2Matrix().GetAxisX())
        : rotation.Multiply3x3(frame.GetAxisY());
  }
  auto error = sys.Update(dt, 1, state->temp.get(), &state->jobs);
  if (error != EPhysicsUpdateError::None) {
    throw std::runtime_error("Jolt ran out of collision capacity at frame " +
                             std::to_string(tick));
  }
  if (moving_panels) state->panels.update(state->panel_frame(), {}, false);
  // LinearCast rotates first and only sweeps translation. The position
  // solver can subsequently move the COM again without any cast. A convex
  // body's inscribed ball survives every rotation. Keep its centre on the
  // incident side if the completed step crossed a finite face.
  auto endpoint = [](const State::Sweep &s) {
    return s.body->GetCenterOfMassPosition() + s.body->GetRotation() * s.offset;
  };
  auto cast_static = [&](const Body &body, const RRayCast &ray) {
    StaticFilter allowed;
    allowed.group = &body.GetCollisionGroup();
    RayCastSettings cast;
    cast.mTreatConvexAsSolid = false;
    dust::Crossing hit;
    sys.GetNarrowPhaseQueryNoLock().CastRay(ray, cast, hit,
        SpecifiedBroadPhaseLayerFilter(BPLayers::NON_MOVING), {}, allowed);
    return hit.mHit;
  };
  auto crossing = [&](const State::Sweep &s, RVec3 end) {
    AABox path(s.from, s.from);
    path.Encapsulate(end);
    Vec3 delta(end - s.from);
    RayCastResult miss;
    if ((State::sheet(s.shape) || path.Overlaps(surfaces)) && !delta.IsNearZero(1.e-14f) &&
        state->near_static(s.from, delta, miss.mFraction))
      return cast_static(*s.body, RRayCast(s.from, delta));
    return miss;
  };
  // Expand leaves and cast in the same worker, keeping complete bodies
  // together. Publish in the original body and leaf order below.
  size_t batches = record_sweeps ? ranges : 0;
  if (state->batches.size() < batches) state->batches.resize(batches);
  state->parallel_ranges("Static crossings", batches, batches, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      auto &batch = state->batches[i];
      batch.sweeps.clear();
      for (size_t j = i * count / batches; j < (i + 1) * count / batches; ++j) {
        auto &motion = state->motions[j];
        Body *body = motion.body;
        if (!body) continue;
        bool keep = moving_panels;
        // A compound's COM can be in a gap. Follow each convex leaf, even
        // when glue has regrouped compounds under a new center of mass.
        auto sweep = [&](auto &self, const Shape *shape, Vec3 offset, Quat rotation, SubShapeIDCreator sub) -> void {
          if (shape->GetSubType() == EShapeSubType::OffsetCenterOfMass) {
            auto *shift = static_cast<const OffsetCenterOfMassShape *>(shape);
            self(self, shift->GetInnerShape(), offset - rotation * shift->GetOffset(), rotation, sub);
          } else if (shape->GetSubType() == EShapeSubType::RotatedTranslated) {
            auto *rotated = static_cast<const RotatedTranslatedShape *>(shape);
            self(self, rotated->GetInnerShape(), offset, rotation * rotated->GetRotation(), sub);
          } else if (shape->GetType() == EShapeType::Compound) {
            auto *compound = static_cast<const CompoundShape *>(shape);
            auto visit = [&](uint index) {
              auto &child = compound->GetSubShape(index);
              self(self, child.mShape, offset + rotation * child.GetPositionCOM(), rotation * child.GetRotation(),
                   compound->GetSubShapeIDFromIndex(index, sub));
            };
            const Shape *first = compound->GetSubShape(0).mShape;
            if (first->GetSubType() != EShapeSubType::UserConvex1 ||
                !static_cast<const MarginShape *>(first)->triangle()) {
              for (uint i = 0; i < compound->GetNumSubShapes(); ++i) visit(i);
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
            auto &indices = batch.candidates;
            indices.clear();
            auto query = [&](AABox box) {
              // Pull the swept target into the initial compound frame.
              box.Encapsulate(AABox(box.mMin - travel, box.mMax - travel));
              box.ExpandBy(pad);
              auto &hits = batch.query_hits;
              if (hits.size() < compound->GetNumSubShapes()) hits.resize(compound->GetNumSubShapes());
              int n = compound->GetIntersectingSubShapes(box.Transformed(start.InversedRotationTranslation()),
                                                         hits.data(), int(hits.size()));
              indices.insert(indices.end(), hits.begin(), hits.begin() + n);
            };
            if (State::sheet(shape) || path.Overlaps(surfaces)) {
              for (size_t i = 0; i < state->statics.size();) {
                auto &node = state->statics[i];
                if (!path.Overlaps(node.bounds)) i = node.skip;
                else if (++i == node.skip) query(node.bounds);
              }
            }
            if (moving_panels) state->panels.visit_bounds(path, query);
            std::sort(indices.begin(), indices.end());
            indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
            for (uint i : indices) visit(i);
          } else {
            RVec3 start = motion.from + motion.rotation * offset;
            State::Sweep ray{body, start, shape, offset, rotation, sub.GetID(), {}};
            if (!state->statics.empty()) ray.hit = crossing(ray, endpoint(ray));
            // A correction can change all subsequent rays of this body.
            // Retain the suffix starting with its first potential hit.
            keep |= !ray.hit.mBodyID.IsInvalid();
            if (keep) batch.sweeps.push_back(ray);
          }
        };
        sweep(sweep, body->GetShape(), Vec3::sZero(), Quat::sIdentity(), {});
      }
    }
  });
  // A corner, or two leaves of one compound, can couple through
  // rotation. Keep the recovered unilateral rows together until all
  // projections of this body are known, then publish each impulse once.
  struct Recovery {
    const Body *other;
    SubShapeID leaf, sub;
    Vec3 normal, arm, axis, plane, hit;
    float fraction, effective, lambda = 0;
  };
  std::vector<Recovery> recovered;
  Body *corrected = nullptr;
  auto solve_recovered = [&]() {
    if (recovered.empty()) return;
    Body &body = *corrected;
    float inv_mass = body.GetMotionProperties()->GetInverseMass();
    Vec3 velocity = body.GetLinearVelocity(), spin = body.GetAngularVelocity();
    for (auto &r : recovered) {
      Vec3 p = body.GetCenterOfMassPosition() + r.arm;
      Vec3 projected = p - r.normal.Dot(p - r.plane) * r.normal;
      r.plane = projected;
    }
    for (uint i = 0; i < sys.GetPhysicsSettings().mNumVelocitySteps; ++i) {
      bool changed = false;
      for (auto &r : recovered) {
        Vec3 relative = velocity + spin.Cross(r.arm) - r.other->GetPointVelocity(r.plane);
        float next = std::max(0.f, r.lambda - r.effective * relative.Dot(r.normal));
        float delta = next - r.lambda;
        if (!delta) continue;
        r.lambda = next;
        velocity += (inv_mass * delta) * r.normal;
        spin += delta * r.axis;
        changed = true;
      }
      if (!changed) break;
    }
    // Coupling can load an initially separating row. Debit its work
    // before distributing the dissipated energy to incoming contacts.
    double incoming = 0, loss = 0;
    for (const auto &r : recovered) if (r.lambda > 0) {
      Vec3 target = r.other->GetPointVelocity(r.plane);
      float before_speed = (target - body.GetPointVelocityCOM(r.arm)).Dot(r.normal);
      float after_speed = (target - velocity - spin.Cross(r.arm)).Dot(r.normal);
      incoming += double(r.lambda) * std::max(0.f, before_speed);
      loss += double(r.lambda) * (before_speed + after_speed);
    }
    float share = incoming > 0 ? float(std::clamp(loss / incoming, 0., 1.)) : 0;
    for (const auto &r : recovered) if (r.lambda > 0) {
      Vec3 impulse = r.lambda * r.normal;
      Vec3 relative = body.GetPointVelocityCOM(r.arm) - r.other->GetPointVelocity(r.plane);
      if (state->glue->patch(body, r.leaf, *r.other, r.sub, r.hit, relative, -r.normal, -impulse, r.fraction, share))
        state->glue->reaction(body, r.leaf, r.sub, body.GetRotation().Conjugated() * r.arm, impulse,
                              Vec3::sZero(), r.other, Vec3::sZero(), r.normal, 0, Vec3::sZero(),
                              std::max(0.f, -relative.Dot(r.normal)), 0, Vec3::sZero(), share);
    }
    bi.SetLinearAndAngularVelocity(body.GetID(), velocity, spin);
    recovered.clear();
  };
  for (size_t i = 0; i < batches; ++i) for (auto &sweep : state->batches[i].sweeps) {
    Body &body = *sweep.body;
    if (corrected != &body) solve_recovered();
    if (!moving_panels && corrected != &body && sweep.hit.mBodyID.IsInvalid()) continue;
    RVec3 end = endpoint(sweep);
    Vec3 delta(end - sweep.from);
    auto hit = corrected == &body ? crossing(sweep, end) : sweep.hit;
    StaticFilter allowed;
    allowed.group = &body.GetCollisionGroup();
    Vec3 contact, normal;
    dust::Hit panel;
    auto panel_body = [&](size_t index) { return locks.TryGetBody(state->ids[state->panel_ids[index]]); };
    bool pushed = moving_panels && state->panels.crossing(sweep.from, end, panel, [&](size_t index) {
          auto *other = panel_body(index);
          return other->IsKinematic() && state->thin(state->panel_ids[index], other->GetShape()) &&
                 allowed.ShouldCollideLocked(*other);
        }) && panel.fraction < hit.mFraction;
    if (pushed) {
      contact = panel.point;
      normal = panel.normal;
    } else if (hit.mBodyID.IsInvalid()) continue;
    // Project the incident support point back to the face. The
    // normal impulse acts at the leaf support, including its angular lever.
    Quat rotation = body.GetRotation() * sweep.rotation;
    auto point = [&](Vec3 n) { return rotation * support_point(sweep.shape, rotation.Conjugated() * -n); };
    auto support = [&](Vec3 n) { return -n.Dot(point(n)); };
    auto add_row = [&](const Body &other, SubShapeID sub, float fraction) {
      Vec3 arm = body.GetRotation() * sweep.offset + point(normal);
      Vec3 axis = arm.Cross(normal);
      Vec3 inv_axis = body.GetInverseInertia().Multiply3x3(axis);
      float effective = 1 / (body.GetMotionProperties()->GetInverseMass() + axis.Dot(inv_axis));
      recovered.push_back({&other, sweep.sub, sub, normal, arm, inv_axis, contact, contact, fraction, effective});
    };
    auto locate = [&](const RayCastResult &r, Vec3 travel) {
      contact = RRayCast(sweep.from, travel).GetPointOnRay(r.mFraction);
      normal = locks.TryGetBody(r.mBodyID)->GetWorldSpaceSurfaceNormal(r.mSubShapeID2, contact);
      if (normal.Dot(travel) > 0) normal = -normal;
    };
    if (!pushed) locate(hit, delta);
    Vec3 correction = (support(normal) - normal.Dot(Vec3(end - contact))) * normal;
    if (!pushed) {
      // Sliding along the first face can put the centre through a second
      // one at a concave edge. Sweep each projected destination from the
      // original side, including any displacement due to support.
      add_row(*locks.TryGetBody(hit.mBodyID), hit.mSubShapeID2, hit.mFraction);
      for (uint i = 0; ; ++i) {
        Vec3 travel = (end + correction) - sweep.from;
        if (travel.IsNearZero(1.e-14f)) break;
        auto next = cast_static(body, RRayCast(sweep.from, travel));
        if (next.mBodyID.IsInvalid()) break;
        locate(next, travel);
        float depth = support(normal) - normal.Dot(Vec3(end + correction - contact));
        if (depth <= 0) break;
        add_row(*locks.TryGetBody(next.mBodyID), next.mSubShapeID2, next.mFraction);
        // Bound repeated projections in a tight or infeasible corner.
        // On the last pass stop along the swept path before contact.
        if (i + 1 >= sys.GetPhysicsSettings().mNumPositionSteps) {
          float approach = -normal.Dot(travel);
          float fraction = approach > 0 ? std::max(0.f, 1 - depth / approach) : 0;
          correction = fraction * travel - delta;
          break;
        }
        correction += depth * normal;
      }
    }
    // The panel can move a sleeping body farther than its original path.
    // Stop the push where its support first reaches a fixed obstruction.
    const Body *surface = pushed ? panel_body(panel.body) : nullptr;
    SubShapeID surface_sub;
    float fraction = pushed ? panel.fraction : 0;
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
        surface = locks.TryGetBody(block.mHit.mBodyID2);
        surface_sub = block.mHit.mSubShapeID2;
        contact = end + block.mHit.mContactPointOn2;
        fraction += (1 - fraction) * block.mHit.mFraction;
      }
    }
    bi.SetPosition(body.GetID(), body.GetPosition() + correction, EActivation::Activate);
    if (pushed) {
      add_row(*surface, surface_sub, fraction);
      // Project against the final face but report the crossing at impact.
      if (surface == panel_body(panel.body)) recovered.back().hit = sweep.from + fraction * delta;
    }
    corrected = &body;
    ++state->stats.recoveries;
  }
  solve_recovered();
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
  state->stats.broken += state->glue->advance([&](size_t n, const auto &solve) {
    // Component sizes can differ by orders of magnitude after a cut.
    size_t workers = std::min<size_t>(n, state->jobs.GetMaxConcurrency());
    std::atomic<size_t> next{0};
    state->parallel_ranges("Bond loads", workers, workers, [&](size_t, size_t) {
      for (;;) {
        size_t j = next.fetch_add(1, std::memory_order_relaxed);
        if (j >= n) break;
        solve(j);
      }
    });
  });
  for (auto &c : state->cons) {
    if (!c.solving) continue;
    Vec3 linear, angular = Vec3::sZero();
    if (c.type == "FIXED") {
      auto *fc = static_cast<FixedConstraint *>(c.c.GetPtr());
      linear = fc->GetTotalLambdaPosition();
      angular = fc->GetTotalLambdaRotation();
    } else if (c.type == "DISTANCE") {
      linear = static_cast<DistanceConstraint *>(c.c.GetPtr())->GetWorldLinearImpulse();
    } else if (c.type == "CONE_TWIST") {
      auto *cone = static_cast<SwingTwistConstraint *>(c.c.GetPtr());
      linear = cone->GetTotalLambdaPosition();
      angular = cone->GetWorldAngularImpulse();
    } else if (c.type == "POINT") {
      linear = static_cast<PointConstraint *>(c.c.GetPtr())->GetTotalLambdaPosition();
    } else if (c.type == "HINGE") {
      auto *hc = static_cast<HingeConstraint *>(c.c.GetPtr());
      linear = hc->GetTotalLambdaPosition();
      auto r = hc->GetTotalLambdaRotation();
      auto axis = c.axis_a, other = c.axis_b;
      float dot = axis.Dot(other);
      if (dot <= 1.e-3f) {
        auto perp = other - dot*axis;
        if (perp.LengthSq() < 1.e-6f) perp = axis.GetNormalizedPerpendicular();
        other = (0.99f*perp.Normalized() + 0.01f*axis).Normalized();
      }
      auto y = other.GetNormalizedPerpendicular();
      angular = (y*r[0] + other.Cross(y)*r[1]).Cross(axis)
              + axis*(hc->GetTotalLambdaRotationLimits() + hc->GetTotalLambdaMotor());
    } else if (c.type == "SLIDER") {
      auto *sc = static_cast<SliderConstraint *>(c.c.GetPtr());
      auto t = sc->GetTotalLambdaPosition();
      linear = c.axis_a*(sc->GetTotalLambdaPositionLimits() + sc->GetTotalLambdaMotor())
             + c.axis_b*t[0] + c.axis_a.Cross(c.axis_b)*t[1];
      angular = sc->GetTotalLambdaRotation();
    } else {
      auto *six = static_cast<SixDOFConstraint *>(c.c.GetPtr());
      linear = six->GetWorldLinearImpulse();
      angular = six->GetWorldAngularImpulse();
    }
    if (linear.Length() / dt >= c.break_force || angular.Length() / dt >= c.break_torque) {
      size_t index = size_t(&c - state->cons.data());
      if (c.authored_fixed)
        welds.push_back({index, linear, angular});
      else {
        rupture({index, linear, angular}, false);
        allow_contact(c);
      }
      c.c->SetEnabled(false);
      c.live = false;
      state->breaks.push_back({index, tick});
      ++state->stats.broken;
    }
  }
  // Sample surface motion at the end of the opening substep, like other
  // fracture events, even when the path was removed by a frame sample.
  auto emit_opening = [&](size_t link) {
    rupture({link, Vec3::sZero(), Vec3::sZero()}, true, true);
  };
  for (auto link : opened) emit_opening(link);
  // Reconcile simultaneous failures together, independent of joint order.
  if (!welds.empty()) update_welds(emit_opening);
  if (!state->glue->strikes.empty()) state->split(tick, k+1);
}

}  // namespace physika::rigid
