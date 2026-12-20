// SPDX-License-Identifier: MIT OR Apache-2.0
#include "state.h"
#include <Jolt/Geometry/Indexify.h>
#include <limits>
#include "iterations.h"
#include "inertia.h"
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>

#include <Jolt/Physics/Collision/Shape/EmptyShape.h>
#include "margin_shape.h"
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include "mesh.h"

namespace physika::rigid {
static float damping_for_step(float damping, float dt) {
  // Blender stores the fraction lost in one second. Give Jolt's linear
  // step the same velocity multiplier, even for high damping or large steps.
  if (dt == 0) return 0;
  return damping == 1 ? 1.f / dt : -std::expm1(dt * std::log1p(-damping)) / dt;
}

RefConst<Shape> Solver::State::make_shape(const PieceSetup &b, float margin, bool dynamic, bool cache) {
  if (b.shape->kind == "EMPTY") return new EmptyShape();
  if (b.shape->kind == "COMPOUND") {
    StaticCompoundShapeSettings compound;
    struct Leaf { Vec3 center; MassProperties mass; };
    std::vector<Leaf> leaves;
    Vec3 moment = Vec3::sZero();
    float total = 0;
    bool integrated = false, assembled = true;
    for (const auto &child : *b.children) {
      auto &p = child.xf.p;
      auto leaf = make_shape(child, child.margin, dynamic);
      Vec3 origin(p[0], p[1], p[2]);
      Quat rotation = to_quat(child.xf);
      compound.AddShape(origin, rotation, leaf);
      if (dynamic) {
        auto mass = properties(leaf);
        if (auto it = mesh_mass.find(leaf); it != mesh_mass.end()) {
          integrated = true;
          // A single unrotated surface keeps its diagonal vertex inertia.
          assembled = b.children->size() > 1 || it->second.integrated ||
                      rotation.GetXYZ() != Vec3::sZero();
          mass.ScaleToMass(it->second.material_mass);
          if (!std::isfinite(mass.mInertia.GetDiagonal3().ReduceMax()))
            throw CollisionError(b.id, "compound mesh inertia exceeds float range at material density");
        }
        mass.Rotate(Mat44::sRotation(rotation));
        Vec3 center = origin + rotation * leaf->GetCenterOfMass();
        leaves.push_back({center, mass});
        total += mass.mMass;
        moment += center * mass.mMass;
      }
    }
    auto result = compound.Create();
    if (!result.IsValid()) throw CollisionError(b.id, "invalid compound shape");
    // Jolt weights children by collision volume. Recompute in the material
    // frame when a child's collision pieces differ from its source solid.
    if (integrated && total > 0) {
      Vec3 center = moment / total;
      MassProperties mass;
      mass.mMass = total;
      mass.mInertia = Mat44::sZero();
      for (auto &leaf : leaves) {
        leaf.mass.Translate(leaf.center - center);
        mass.mInertia += leaf.mass.mInertia;
      }
      mass.mInertia(3, 3) = 1;
      RefConst<Shape> shape = new OffsetCenterOfMassShape(result.Get(), center - result.Get()->GetCenterOfMass());
      mesh_mass.emplace(shape.GetPtr(), MeshMass{mass, total, assembled});
      return shape;
    }
    return result.Get();
  }
  // Mesh records can contain millions of coordinates. Compare their
  // exact float bytes without formatting every instance as decimal text.
  const bool active_mesh_body = b.shape->kind == "MESH" && dynamic;
  std::string key = b.shape->kind;
  key.push_back(char(b.shape->axis));
  if (active_mesh_body)
    key.append(reinterpret_cast<const char *>(b.shape->mean_square.data()), sizeof(b.shape->mean_square));
  if (b.shape->kind == "MESH") key += dynamic ? "/solid/7/" : "/surface/";  // Decomposition cache version.
  key.append(reinterpret_cast<const char *>(b.xf.s), sizeof(b.xf.s));
  if (cache || active_mesh_body) key.append(reinterpret_cast<const char *>(b.shape->data.data()), b.shape->data.size() * sizeof(float));
  key.append(reinterpret_cast<const char *>(&margin), sizeof(margin));
  RefConst<Shape> shape;
  auto it = cache ? shape_cache.find(key) : shape_cache.end();
  if (it != shape_cache.end()) {
    shape = it->second;
  } else {
    ShapeSettings::ShapeResult r;
    float unit = 1;
    if (b.shape->kind == "BOX") {
      Vec3 h(b.shape->data[0] * b.xf.s[0], b.shape->data[1] * b.xf.s[1], b.shape->data[2] * b.xf.s[2]);
      // Triangle GJK rounds the inset core. A diagonal loses (sqrt(3)-1)
      // times the radius, so keep unpadded corner loss below contact slop.
      float radius = std::min(stats.slop, 0.5f * h.ReduceMin());
      r = BoxShapeSettings(h + Vec3::sReplicate(margin), margin > 0 ? margin : radius).Create();
    } else if (b.shape->kind == "SPHERE") {
      r = SphereShapeSettings(margin + b.radius()).Create();
    } else if (b.shape->kind == "CAPSULE" || b.shape->kind == "CYLINDER") {
      float radius = b.radius();
      float half = b.half_height();
      if (b.shape->kind == "CAPSULE")
        r = CapsuleShapeSettings(std::max(0.f, half - radius), radius + margin).Create();
      else
        r = CylinderShapeSettings(half + margin, radius + margin,
            margin > 0 ? margin : std::min(cDefaultConvexRadius, 0.5f * std::min(half, radius))).Create();
      if (r.IsValid() && b.shape->axis != 1) {
        auto rotation = b.shape->axis == 2 ? Quat::sRotation(Vec3::sAxisX(), 0.5f * JPH_PI)
                                          : Quat::sRotation(Vec3::sAxisZ(), -0.5f * JPH_PI);
        r = RotatedTranslatedShapeSettings(Vec3::sZero(), rotation, r.Get()).Create();
      }
    } else if (b.shape->kind == "MESH" && !dynamic) {
      // Jolt culls back faces in both the solver and LinearCast. Keep
      // opposite windings in separate BVHs so a shared edge still has
      // two neighbours (four would force every internal edge active).
      TriangleList triangles;
      StaticCompoundShapeSettings shells;
      auto vertex = [&](size_t j) {
        return Vec3(b.shape->data[j] * b.xf.s[0], b.shape->data[j+1] * b.xf.s[1], b.shape->data[j+2] * b.xf.s[2]);
      };
      for (size_t j = 0; j + 8 < b.shape->data.size(); j += 9) {
        Vec3 a = vertex(j), mid = vertex(j + 3), c = vertex(j + 6);
        if (margin > 0) {
          if (!(mid - a).Cross(c - a).IsNearZero(0))
            shells.AddShape(Vec3::sZero(), Quat::sIdentity(), new MarginShape(a, mid, c, margin));
        } else {
          triangles.emplace_back(a, mid, c);
        }
      }
      if (margin == 0) {
        // Share identical endpoints only. Jolt's default 0.1 mm weld
        // collapses short edges even on otherwise large triangles.
        VertexList vertices;
        IndexedTriangleList faces;
        Indexify(triangles, vertices, faces, 0);
        shells.AddShape(Vec3::sZero(), Quat::sIdentity(), new MeshShapeSettings(vertices, faces));
        for (auto &face : faces) std::swap(face.mIdx[1], face.mIdx[2]);
        shells.AddShape(Vec3::sZero(), Quat::sIdentity(), new MeshShapeSettings(std::move(vertices), std::move(faces)));
      }
      r = shells.Create();
    } else if (b.shape->kind == "MESH") {
      MassProperties mass;
      MeshMass info;
      shape = active_mesh(b, margin, mass, info.material_mass, info.integrated, std::string_view(key).substr(0, key.size() - sizeof(margin)));
      info.properties = mass;
      mesh_mass.emplace(shape.GetPtr(), info);
      if (cache) shape_cache.emplace(std::move(key), shape);
      return shape;
    } else if (b.shape->kind == "CONVEX_HULL") {
      int nv = (int)b.shape->data[0];
      Array<Vec3> pts;
      for (int k = 0; k < nv; ++k)
        pts.push_back(Vec3(b.shape->data[1 + 3 * k] * b.xf.s[0], b.shape->data[2 + 3 * k] * b.xf.s[1],
                           b.shape->data[3 + 3 * k] * b.xf.s[2]));
      // Use the same seed triangle as Jolt. Its absolute area test can
      // reject both a miniature solid and a long, narrow triangle.
      auto farthest = [&](Vec3 origin) {
        Vec3 best = pts.front();
        for (auto p : pts)
          if ((p - origin).LengthSq() > (best - origin).LengthSq()) best = p;
        return best;
      };
      Vec3 a = farthest(Vec3::sZero()), b = farthest(a);
      float area = 0;
      for (auto p : pts) area = std::max(area, (a - p).Cross(b - p).Length());
      if (area == 0) return new MarginShape(a, b, margin);
      // Express small triangles in units of their characteristic length.
      // ScaledShape restores metres, including mass properties and margin.
      if (area < 1.e-4f) {
        unit = std::sqrt(area);
        for (auto &p : pts) p /= unit;
      }
      ConvexHullShapeSettings hull(pts, cDefaultConvexRadius / unit);
      // Stock Jolt permits up to 5 cm of corner loss on the CCD core.
      hull.mMaxErrorConvexRadius = stats.slop / unit;
      r = hull.Create();
    } else {
      throw CollisionError(b.id, "unsupported collision shape " + b.shape->kind);
    }
    if (!r.IsValid()) {
      throw CollisionError(b.id, std::string("could not build its collision shape (") +
                               (r.HasError() ? r.GetError().c_str() : "no shape") + ")");
    }
    if (margin > 0 && b.shape->kind == "CONVEX_HULL")
      shape = new MarginShape(static_cast<const ConvexHullShape *>(r.Get().GetPtr()), margin / unit);
    else
      shape = r.Get();
    if (unit != 1) shape = new ScaledShape(shape, Vec3::sReplicate(unit));
    if (cache) shape_cache.emplace(std::move(key), shape);
  }
  return shape;
}

// Meshes and compounds can span disconnected solids. Reject a poorly
// conditioned tensor before float roundoff can swamp its axial moment.
// Analytic primitives have no such integration error.
MassProperties Solver::State::dynamic_mass(const Shape *shape, float value, uint64_t id) const {
  auto mass = properties(shape);
  const bool bounds_inertia = mass.mMass == 0;
  if (!bounds_inertia) {
    if (!(mass.mMass > 0 && std::isfinite(mass.mMass)))
      throw CollisionError(id, "invalid collision mass");
    mass.ScaleToMass(value);
  } else {
    // btPolyhedralConvexShape uses the local AABB even for planar hulls.
    Vec3 size = shape->GetLocalBounds().GetSize();
    mass.mInertia = Mat44::sIdentity();
    mass.mMass = value;
    for (int d = 0; d < 3; ++d)
      mass.mInertia(d, d) = value / 12 * (Square(size[(d+1)%3]) + Square(size[(d+2)%3]));
  }
  if (bounds_inertia && mass.mInertia.GetDiagonal3().ReduceMin() == 0 &&
      std::isfinite(mass.mInertia.GetDiagonal3().ReduceMax()))
    return mass;
  Mat44 axes;
  Vec3 moments;
  // Leave at least five bits above the rounding scale of the largest
  // moment for parallel-axis subtraction and diagonalization.
  constexpr float precision = 32 * std::numeric_limits<float>::epsilon();
  auto mesh = mesh_mass.find(shape);
  bool assembled = mesh != mesh_mass.end() ? mesh->second.integrated :
                   !bounds_inertia && shape->GetType() == EShapeType::Compound;
  if (!mass.DecomposePrincipalMomentsOfInertia(axes, moments) ||
      !(moments.GetZ() >= std::numeric_limits<float>::min() &&
        (!assembled || moments.GetZ() > moments.GetX() * precision) &&
        std::isfinite(moments.GetX())))
    throw CollisionError(id, "principal inertia outside solver precision; check thickness and separation of solids");
  return mass;
}

static bool contains_mesh(const PieceSetup &piece) {
  return piece.shape->kind == "MESH" ||
         (piece.children && std::any_of(piece.children->begin(), piece.children->end(), contains_mesh));
}

void Solver::State::add_body(uint i, const float *v, const float *w) {
  auto &b = bodies[i];
  float margin = b.use_margin ? b.margin : 0;
  const bool dynamic = b.becomes_dynamic();
  auto shape = make_shape(b, margin, dynamic);
  auto center = shape->GetCenterOfMass();
  if (center.IsNaN() || !std::isfinite(center.Abs().ReduceMax()))
    throw CollisionError(b.id, "non-finite collision centre");
  const auto &ps = sys.GetPhysicsSettings();
  auto &bi = sys.GetBodyInterfaceNoLock();
  const float dt = settings.step_seconds();
  EMotionType mt = b.kinematic && b.samples->animated.front() ? EMotionType::Kinematic : (b.active ? EMotionType::Dynamic : EMotionType::Static);

  BodyCreationSettings s(shape, RVec3(b.xf.p[0], b.xf.p[1], b.xf.p[2]), to_quat(b.xf), mt,
                         mt == EMotionType::Static ? Layers::NON_MOVING : Layers::MOVING);
  s.mEnhancedInternalEdgeRemoval = !dynamic && contains_mesh(b);
  if (mt == EMotionType::Dynamic) {
    s.mLinearVelocity = Vec3(v[0],v[1],v[2]);
    s.mAngularVelocity = Vec3(w[0],w[1],w[2]);
  }
  if (mt == EMotionType::Kinematic && !dynamic) {
    // Kinematics have infinite effective mass. Mesh BVHs have no volume
    // from which Jolt could derive the required motion properties.
    s.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;
    s.mMassPropertiesOverride.SetMassAndInertiaOfSolidBox(Vec3::sOne(), 1.f);
  }
  MassProperties mass;
  if (dynamic) {
    mass = dynamic_mass(shape, b.mass, b.id);
    bool mesh = mesh_mass.count(shape) != 0;
    s.mMotionQuality = quality(shape);
    // Slender hulls can roll deep into a face under load. Give the
    // position solver more passes to recover before the next rotation.
    if (b.shape->kind == "CONVEX_HULL" || mesh) s.mNumPositionStepsOverride = 6;
    s.mNumVelocityStepsOverride = velocity_override(shape, settings.iterations);
    // Preserve each child's support patch. A single four-point manifold
    // can discard load-bearing feet in favour of separated outer faces.
    if (mesh || b.shape->kind == "COMPOUND") s.mUseManifoldReduction = false;
    s.mOverrideMassProperties = EOverrideMassProperties::MassAndInertiaProvided;
    s.mMassPropertiesOverride = mass;
    if (mass.mInertia.GetDiagonal3().ReduceMin() == 0)
      s.mMassPropertiesOverride.mInertia = Mat44::sIdentity();
  }
  // Use the same numerical envelope as Animated track velocities. A 1 cm
  // piece rolling at 40 m/s already needs 4000 rad/s.
  s.mMaxLinearVelocity = coordinate_limit;
  s.mMaxAngularVelocity = coordinate_limit;
  s.mFriction = b.friction;
  s.mRestitution = b.restitution;
  s.mLinearDamping = damping_for_step(b.lin_damp, dt);
  s.mAngularDamping = damping_for_step(b.ang_damp, dt);
  s.mAllowSleeping = b.deact != 0;
  s.mCollisionGroup = CollisionGroup(filter, b.mask, i);
  s.mUserData = i;
  // Bullet's DISABLE_DEACTIVATION prevents entering ISLAND_SLEEPING.
  bool asleep = mt == EMotionType::Dynamic && b.deact && b.start_deact;
  ids[i] = bi.CreateAndAddBody(s, mt == EMotionType::Static || asleep ? EActivation::DontActivate : EActivation::Activate);
  if (ids[i].IsInvalid()) throw CollisionError(b.id, "Jolt could not create the body");
  if (dynamic && mass.mInertia.GetDiagonal3().ReduceMin() == 0)
    set_mass(sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i])->GetMotionProperties(), mass, EAllowedDOFs::All);
  // The position solver can displace a body by this much per contact
  // iteration without CCD. Include shells around thin cores too.
  if (mt == EMotionType::Static && thin(i, shape))
    surfaces.Encapsulate(bi.GetTransformedShape(ids[i]).GetWorldSpaceBounds());
  // A sampled scale can cross the recovery threshold in either direction.
  // Keep a stable index, and test the current geometry during the sweep.
  if (b.kinematic && (b.sampled || thin(i, shape))) {
    panels.add(*sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]), b);
    panel_ids.push_back(i);
  }
}

void Solver::State::reshape(size_t i) {
  auto &b = bodies[i];
  auto shape = make_shape(b, b.use_margin ? b.margin : 0, b.becomes_dynamic(), false);
  auto &bi = sys.GetBodyInterfaceNoLock();
  BodyID id = ids[i];
  AABox affected = bi.GetTransformedShape(id).GetWorldSpaceBounds();
  auto prior = bi.GetShape(id);
  Vec3 delta = shape->GetCenterOfMass() - prior->GetCenterOfMass();
  // The initial shape may be shared. Later active mesh samples belong
  // only to this body and must not leave dangling mass entries.
  if (b.shape->kind == "MESH" && b.becomes_dynamic() && transient_meshes.insert(i).second == false)
    mesh_mass.erase(prior.GetPtr());
  // A new shape can make first contact before this sleeper has ever moved.
  glue->before_reshape(i);
  bi.SetShape(id, shape, false, EActivation::Activate);
  if (settings.debris > 0) chip_solids.replace(i, *shape);
  if (b.kinematic) {
    auto panel = std::lower_bound(panel_ids.begin(), panel_ids.end(), i);
    if (panel != panel_ids.end() && *panel == i)
      panels.replace(panel - panel_ids.begin(), *shape);
  }
  if (delta != Vec3::sZero()) {
    // LinkSetup anchors are local to the center of mass, including the
    // replacements built in the rest pose for future sampled settings.
    auto notify = [&](ConstraintRec &joint) {
      if (joint.c && (joint.a == id || joint.b == id)) joint.c->NotifyShapeChanged(id, delta);
    };
    if (auto lock = axis_locks.find(i); lock != axis_locks.end())
      lock->second->NotifyShapeChanged(id, delta);
    for (auto &joint : cons) notify(joint);
    for (auto &[frame, batch] : replacements)
      for (auto &[index, joint] : batch) notify(joint);
  }
  if (b.becomes_dynamic()) {
    auto *motion = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i])->GetMotionProperties();
    bi.SetMotionQuality(ids[i], quality(shape));
    set_mass(motion, dynamic_mass(shape, b.mass, b.id), motion->GetAllowedDOFs());
  }
  // A shrinking support can leave sleeping bodies outside its new bounds.
  AABox updated = bi.GetTransformedShape(id).GetWorldSpaceBounds();
  if (bi.GetMotionType(id) == EMotionType::Static) surfaces.Encapsulate(updated);
  affected.Encapsulate(updated);
  affected.ExpandBy(Vec3::sReplicate(sys.GetPhysicsSettings().mSpeculativeContactDistance));
  AllHitCollisionCollector<CollideShapeBodyCollector> candidates;
  sys.GetBroadPhaseQuery().CollideAABox(affected, candidates, SpecifiedBroadPhaseLayerFilter(BPLayers::MOVING));
  auto &locks = sys.GetBodyLockInterfaceNoLock();
  const auto &group = locks.TryGetBody(id)->GetCollisionGroup();
  for (BodyID other : candidates.mHits) {
    auto *neighbor = locks.TryGetBody(other);
    if (other != id && neighbor->IsDynamic() && !neighbor->IsActive() &&
        group.CanCollide(neighbor->GetCollisionGroup()))
      bi.ActivateBody(other);
  }
  refresh(ids[i]);
}

void Solver::State::apply_changes(int frame) {
  resizing.clear();
  auto it = changes.find(frame);
  if (it == changes.end()) return;
  auto &change = it->second;
  for (auto &[index, field] : change.fields) fields.insert_or_assign(index, std::move(field));
  for (auto &[i, mesh] : change.meshes) {
    bodies[i].shape = std::make_shared<CollisionShape>(std::move(mesh));
    reshape(i);
  }
  for (auto &[i, scale] : change.sizes) {
    auto &b = bodies[i];
    auto &s = b.xf.s;
    if (b.kinematic && b.samples->animated[1] == 1 && (change.time_scale < 0 ? settings.time_scale : change.time_scale) > 0)
      resizing.push_back({i, Vec3(s[0], s[1], s[2]), Vec3(scale[0], scale[1], scale[2])});
    else {
      std::copy(scale.begin(), scale.end(), s);
      reshape(i);
    }
  }
  auto &bi = sys.GetBodyInterfaceNoLock();
  // The ray prefilter must see the new geometry even when a support
  // extends beyond its start-frame bounds. Animated bodies are kinematic.
  if (!change.meshes.empty() || !change.sizes.empty()) index_statics();
  bool gravity_changed = change.time_scale >= 0 && !std::equal(change.gravity, change.gravity + 3, settings.gravity);
  float previous_dt = settings.step_seconds();
  int previous_iterations = settings.iterations;
  change.apply_world(settings);
  if (previous_iterations != settings.iterations) {
    auto ps = sys.GetPhysicsSettings();
    ps.mNumVelocitySteps = settings.iterations;
    for (auto &joint : sys.GetConstraints())
      joint->SetNumVelocityStepsOverride(iteration_override(settings.iterations));
    sys.SetPhysicsSettings(ps);
  }
  if (gravity_changed) {
    sys.SetGravity(Vec3(settings.gravity[0], settings.gravity[1], settings.gravity[2]));
    glue->gravity_changed();
  }
  auto update = [&](size_t i) {
    if (!bi.IsAdded(ids[i])) return;
    auto &b = bodies[i];
    auto *body = sys.GetBodyLockInterfaceNoLock().TryGetBody(ids[i]);
    if (previous_iterations != settings.iterations && b.recorded())
      body->GetMotionProperties()->SetNumVelocityStepsOverride(velocity_override(body->GetShape(), settings.iterations));
    auto sample = change.materials.find(i);
    if (sample != change.materials.end()) {
      const auto &m = sample->second;
      if (b.mass != m.mass && b.becomes_dynamic()) {
        auto shape = body->GetShape();
        auto mass = dynamic_mass(shape, m.mass, b.id);
        auto *motion = body->GetMotionProperties();
        set_mass(motion, mass, motion->GetAllowedDOFs());
      }
      b.mass = m.mass;
      b.friction = m.friction;
      b.restitution = m.restitution;
      b.lin_damp = m.linear;
      b.ang_damp = m.angular;
      body->SetFriction(m.friction);
      body->SetRestitution(m.restitution);
    }
    float dt = settings.step_seconds();
    if (!body->IsStatic() && dt > 0 && (previous_dt != dt || sample != change.materials.end())) {
      float linear = damping_for_step(b.lin_damp, dt), angular = damping_for_step(b.ang_damp, dt);
      // Every member can become a representative after fracture. Only
      // the current representative controls the shared motion properties.
      glue->update_damping(i, linear, angular);
      if (body->GetUserData() == i) {
        auto *motion = body->GetMotionProperties();
        motion->SetLinearDamping(linear);
        motion->SetAngularDamping(angular);
      }
    }
    if (gravity_changed || sample != change.materials.end()) refresh(ids[i]);
  };
  if (gravity_changed || previous_dt != settings.step_seconds() || previous_iterations != settings.iterations) {
    for (size_t i = 0; i < bodies.size(); ++i) update(i);
  } else {
    for (auto &sample : change.materials) update(sample.first);
  }
  auto batch = replacements.find(frame);
  if (batch == replacements.end()) return;
  for (auto &[i, next] : batch->second) {
    auto &old = cons[i];
    if (old.c && !old.live) continue;  // broken joints stay broken
    filter->release(old.pair);
    filter->acquire(next.pair);
    // Broken bonds retain their contribution. Intact sampled bonds
    // contribute only while enabled and breakable.
    auto membership = [&](int delta) {
      if (old.c && old.authored_fixed && old.breakable && old.c->GetEnabled())
        for (auto id : {old.a, old.b})
          glue->mark_fragment(sys.GetBodyLockInterfaceNoLock().TryGetBody(id)->GetUserData(), delta);
    };
    membership(-1);
    if (old.c) sys.RemoveConstraint(old.c);
    old = std::move(next);
    old.c->SetNumVelocityStepsOverride(iteration_override(settings.iterations));
    sys.AddConstraint(old.c);
    membership(1);
    refresh(old.a);
    refresh(old.b);
  }
  replacements.erase(batch);
}

}  // namespace physika::rigid
