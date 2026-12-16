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
#include <random>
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
  float break_force;
  bool breakable, live, authored_fixed;
  uint64_t pair;  // key in the no-collision filter, or 0
  BodyID a, b;
};

struct ActiveField : Field {
  struct Node { AABox bounds; size_t right = 0; };
  std::vector<Node> tree;
  std::vector<size_t> order;
  explicit ActiveField(Field &&sample);
  void nearest(Vec3 p, Vec3 v, Vec3 &delta, Vec3 &normal) const;
};

struct Solver::State {
  Settings settings;
  std::vector<BodyRec> bodies;
  std::vector<BodyID> ids;
  Stats stats;
  AABox bounds;
  TempAllocatorImplWithMallocFallback temp{scratch_bytes};
  JobSystemThreadPool jobs;
  BPLayerInterfaceImpl bpl;
  ObjectVsBroadPhaseLayerFilterImpl ovb;
  ObjectLayerPairFilterImpl olp;
  std::unique_ptr<fracture::Glue> glue;
  PhysicsSystem sys;
  struct Chip {
    Vec3 p, v, angles, spin, scale;
    int material;
    bool asleep = false;
  };
  std::vector<Chip> chips;
  dust::Solids chip_solids, panels;
  std::vector<size_t> panel_ids;
  bool thin(size_t i, const Shape *shape) const {
    const auto &b = bodies[i];
    const auto &ps = sys.GetPhysicsSettings();
    return b.shape.kind == "MESH" || shape->GetInnerRadius() - (b.use_margin ? b.margin : 0)
        <= ps.mMaxPenetrationDistance * ps.mBaumgarte;
  }
  BodyIDVector all_bodies;
  void append_animated(Frame &) const;
  Frame particle_frame() const;
  Frame panel_frame() const;
  void advance_chips(float dt);
  void emit_chips(size_t first);
  std::mt19937 chip_rng{7163};
  Ref<PairFilter> filter = new PairFilter();
  std::unordered_map<std::string, RefConst<Shape>> shape_cache;
  dust::Solids solids;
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
  AABox surfaces;
  struct StaticNode {
    AABox bounds;
    size_t skip = 0;
  };
  std::vector<StaticNode> statics;
  void index_statics();
  bool near_static(Vec3 origin, Vec3 delta, float fraction) const;
  std::vector<ConstraintRec> cons;
  std::unordered_map<size_t, Ref<Constraint>> axis_locks;
  void update_locks(size_t i);
  std::map<int, Changes> changes;
  std::map<int, std::map<size_t, ConstraintRec>> replacements;
  std::map<size_t, ActiveField> fields;
  HostSampler sample_host;
  void refresh(BodyID id) {
    auto &bi = sys.GetBodyInterfaceNoLock();
    bi.InvalidateContactCache(id);
    if (bi.GetMotionType(id) == EMotionType::Dynamic) bi.ActivateBody(id);
  }
  void apply_fields(int frame);
  struct Resize { size_t index; Vec3 start, end; };
  std::vector<Resize> resizing;
  void reshape(size_t i);
  void apply_changes(int frame);
  ConstraintRec make_constraint(Joint c, size_t a, size_t b, float dt);
  struct Sweep { Body *body; RVec3 from; const Shape *shape; Vec3 offset; Quat rotation; };
  std::vector<Sweep> sweeps;
  struct Motion { Body *body; Vec3 from; Quat rotation; };
  std::vector<Motion> motions;
  std::vector<uint> query_hits, candidates;
  std::vector<size_t> recorded, kin;

  State(Scene scene, int threads);
  RefConst<Shape> make_shape(const BodyRec &b, float margin, bool dynamic, bool cache = true);
  MassProperties dynamic_mass(const Shape *shape, float target, const std::string &name) const;
  void add_body(uint i);
  void add_constraints(std::vector<Joint> &joints,
                       const std::unordered_map<std::string, size_t> &by_name);
};

}  // namespace physika::rigid
