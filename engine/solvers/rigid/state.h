// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solver.h"
#include "solvers/fracture/glue.h"
#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/GroupFilter.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Core/FPException.h>
#include <exception>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace physika::rigid {
using namespace JPH;
namespace Layers {
static constexpr ObjectLayer NON_MOVING = 0;
static constexpr ObjectLayer MOVING = 1;
static constexpr ObjectLayer NUM_LAYERS = 2;
}  // namespace Layers
namespace BPLayers {
static constexpr BroadPhaseLayer NON_MOVING(0);
static constexpr BroadPhaseLayer MOVING(1);
static constexpr uint NUM_LAYERS(2);
}  // namespace BPLayers

class ObjectLayerPairFilterImpl : public ObjectLayerPairFilter {
 public:
  bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override {
    return a == Layers::NON_MOVING ? b == Layers::MOVING : true;
  }
};
class BPLayerInterfaceImpl final : public BroadPhaseLayerInterface {
 public:
  uint GetNumBroadPhaseLayers() const override { return BPLayers::NUM_LAYERS; }
  BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override {
    return l == Layers::NON_MOVING ? BPLayers::NON_MOVING : BPLayers::MOVING;
  }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
  const char *GetBroadPhaseLayerName(BroadPhaseLayer l) const override { return l == BPLayers::NON_MOVING ? "NM" : "M"; }
#endif
};
class ObjectVsBroadPhaseLayerFilterImpl : public ObjectVsBroadPhaseLayerFilter {
 public:
  bool ShouldCollide(ObjectLayer a, BroadPhaseLayer b) const override {
    return a == Layers::NON_MOVING ? b == BPLayers::MOVING : true;
  }
};

// Each live constraint requesting collision suppression holds one reference to the pair.
class PairFilter : public GroupFilter {
  std::unordered_map<uint64_t, unsigned> pairs;
 public:
  void acquire(uint64_t pair) { if (pair) ++pairs[pair]; }
  bool release(uint64_t pair) {
    if (!pair || --pairs.at(pair)) return false;
    pairs.erase(pair);
    return true;
  }
  static uint64_t key(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return (uint64_t(a) << 32) | b;
  }
  bool CanCollide(const CollisionGroup &g1, const CollisionGroup &g2) const override {
    return (g1.GetGroupID() & g2.GetGroupID()) != 0 &&
           pairs.find(key(g1.GetSubGroupID(), g2.GetSubGroupID())) == pairs.end();
  }
};
inline Quat to_quat(const Xform &x) { return Quat(x.q[0], x.q[1], x.q[2], x.q[3]).Normalized(); }
struct ConstraintRec {
  std::string type;
  Ref<Constraint> c;
  float break_force, break_torque;
  bool breakable, live, authored_fixed;
  uint64_t pair;  // key in the no-collision filter, or 0
  BodyID a, b;
  Vec3 axis_a = Vec3::sZero(), axis_b = Vec3::sZero();
  bool solving = false;
};

struct Solver::State {
  std::vector<Shard> births;
  std::vector<size_t> roots;
  std::set<size_t> live_shards;
  struct ImpactCut {
    int tick, end;
    size_t parent;
    std::array<double, 3> point;
    double energy;
    Vec3 origin;
    Quat rotation;
  };
  uint64_t shard_bytes = 0;
  std::vector<ImpactCut> impacts;
  void split(int tick, int end);
  void spawn(const ImpactCut &, const std::vector<fracture::Part> &);
  void retire(size_t i, int end);
  Settings settings;
  std::vector<PieceSetup> bodies;
  std::vector<BodyID> ids;
  Stats stats;
  AABox bounds;
  std::unique_ptr<TempAllocatorImpl> temp;
  JobSystemThreadPool jobs;
  template<class Evaluate>
  void parallel_ranges(const char *name, size_t size, size_t count, Evaluate evaluate) {
    if (count <= 1) {
      evaluate(0, size);
    } else {
      std::vector<std::exception_ptr> errors(count);
      auto run = [&](size_t i) {
        // Jolt enables hardware traps on some workers. Let the solver
        // report invalid arithmetic just as it does on the calling thread.
        [[maybe_unused]] FPExceptionDisableOverflow overflow;
        [[maybe_unused]] FPExceptionDisableInvalid invalid;
        [[maybe_unused]] FPExceptionDisableDivByZero divide;
        try {
          evaluate(i * size / count, (i + 1) * size / count);
        } catch (...) {
          errors[i] = std::current_exception();
        }
      };
      auto *barrier = jobs.CreateBarrier();
      for (size_t i = 0; i < count; ++i)
        barrier->AddJob(jobs.CreateJob(name, Color::sGreen, [&run, i] { run(i); }));
      jobs.WaitForJobs(barrier);
      jobs.DestroyBarrier(barrier);
      for (auto &error : errors) if (error) std::rethrow_exception(error);
    }
  }

  BPLayerInterfaceImpl bpl;
  ObjectVsBroadPhaseLayerFilterImpl ovb;
  ObjectLayerPairFilterImpl olp;
  std::unique_ptr<fracture::Glue> glue;
  PhysicsSystem sys;
  dust::Solids chip_solids, panels;
  std::vector<size_t> panel_ids;
  bool thin(size_t i, const Shape *shape) const {
    const auto &b = bodies[i];
    const auto &ps = sys.GetPhysicsSettings();
    return b.shape->kind == "MESH" || shape->GetInnerRadius() - (b.use_margin ? b.margin : 0)
        <= ps.mMaxPenetrationDistance * ps.mBaumgarte;
  }
  BodyIDVector all_bodies;
  Frame panel_frame() const;
  Ref<PairFilter> filter = new PairFilter();
  std::unordered_map<std::string, RefConst<Shape>> shape_cache;
  // Keep density weighting separate from the inertia used for simulation.
  // Large solids can overflow float at Jolt's default density.
  struct MeshMass {
    MassProperties properties;
    float material_mass;
    bool integrated = true;
  };
  std::unordered_map<const Shape *, MeshMass> mesh_mass;
  std::unordered_set<size_t> transient_meshes;
  MassProperties properties(const Shape *shape) const {
    auto it = mesh_mass.find(shape);
    return it == mesh_mass.end() ? shape->GetMassProperties() : it->second.properties;
  }
  static bool sheet(const Shape *shape) {
    return shape->GetInnerRadius() <= cDefaultCollisionTolerance;
  }
  EMotionQuality quality(const Shape *shape) const {
    // Sweep surfaces with no reliable interior even on active meshes.
    // A solid concavity can have independent impacts on different
    // leaves which must not arrest the entire body at the first hit.
    if (shape->GetSubType() == EShapeSubType::Empty) return EMotionQuality::Discrete;
    return !mesh_mass.count(shape) || sheet(shape)
        ? EMotionQuality::LinearCast : EMotionQuality::Discrete;
  }
  AABox surfaces;
  struct StaticNode {
    AABox bounds;
    size_t skip = 0;
  };
  std::vector<StaticNode> statics;
  void index_statics();
  bool near_static(Vec3 origin, Vec3 delta, float fraction) const;
  std::vector<ConstraintRec> cons;
  struct Break { size_t link; int64_t tick; };
  std::vector<Break> breaks;
  std::vector<size_t> closed_welds;
  struct Anchor { Vec3 center; Quat rotation; };
  std::vector<Anchor> releases;
  size_t next_release = 0;
  std::unordered_map<size_t, Ref<Constraint>> axis_locks;
  void update_locks(size_t i);
  std::map<int, Changes> changes;
  std::map<int, std::map<size_t, ConstraintRec>> replacements;
  std::map<size_t, Field> fields;
  void refresh(BodyID id) {
    auto &bi = sys.GetBodyInterfaceNoLock();
    bi.InvalidateContactCache(id);
    if (bi.GetMotionType(id) == EMotionType::Dynamic) bi.ActivateBody(id);
  }
  std::vector<world::Program> programs;
  void apply_programs(float time, float dt);
  void apply_fields(int frame, const HostSampler &sample_host);
  struct Resize { size_t index; Vec3 start, end; };
  std::vector<Resize> resizing;
  // Only animated resizing creates intermediate geometry within a tick.
  std::vector<RefConst<Shape>> collider_shapes;
  void reshape(size_t i);
  void resize_step(float fraction);
  void apply_changes(int frame);
  ConstraintRec make_constraint(LinkSetup c, size_t a, size_t b, float dt);
  struct Sweep {
    Body *body;
    RVec3 from;
    const Shape *shape;
    Vec3 offset;
    Quat rotation;
    SubShapeID sub;
    RayCastResult hit;
  };
  struct SweepBatch {
    std::vector<Sweep> sweeps;
    std::vector<uint> query_hits, candidates;
  };
  std::vector<SweepBatch> batches;
  struct Motion { Body *body; Vec3 from; Quat rotation; };
  std::vector<Motion> motions;
  std::vector<size_t> recorded, kin;

  State(RigidSetup scene, int threads);
  RefConst<Shape> make_shape(const PieceSetup &b, float margin, bool dynamic, bool cache = true);
  MassProperties dynamic_mass(const Shape *shape, float target, uint64_t id) const;
  void add_body(uint i, const float *v, const float *w);
  void add_constraints(std::vector<LinkSetup> &joints);
};

}  // namespace physika::rigid
