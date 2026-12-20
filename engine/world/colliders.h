// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "poses.h"
#include <limits>
#include <cstddef>
#include "core/sparse.h"

namespace physika::world {
// Collider service reduction layout (24 words per receiver).
struct PressureLoad {
  int64_t linear[3], angular[3];
  float exposure;
  core::Vec3 center;
  uint64_t closing, magnitude;
  uint32_t closingFine, magnitudeFine;
  int64_t wallWork; // signed work on the fluid, 32 fractional bits
};
static_assert(sizeof(PressureLoad)==96 && offsetof(PressureLoad,closing)==64);

struct ColliderDemand {
  float h = 0;
  uint32_t local_tiles = 0, swept_tiles = 0, pairs = 0, points = 0;
  uint32_t deformation_vertices = 0, deformation_samples = 0;
  uint32_t thermal_surfaces = 0;
};
struct ColliderUploads { uint64_t bake, prepare, points, faces; };
struct Solid {
  core::Id id;
  core::Hash shape;
  core::Vec3 scale;
  float thickness; // full shell width, zero for closed shapes
  bool emitter = false;
};
struct Deformation {
  core::Id id;
  float frac;
  gpu::View vertices; // f32x3 in asset order
};
struct Motion {
  const Poses &start, &end;
  float seconds;
  const std::vector<Deformation> &samples;
};
struct Contacts {
  gpu::View distance, normal, velocity, id;
  core::Id emitter = 0;
  const gpu::View *weights = nullptr;
  uint32_t corners = 0;
  // A finite reach returns id zero beyond the requested signed distance.
  float reach = std::numeric_limits<float>::max();
};
struct Walls {
  // solid_vel holds normal speed, optionally followed on each page by
  // two cyclic tangent planes for covered faces (three times the stride).
  gpu::View solid_frac, solid_vel;
  // Zero initializes coverage. Later samples reuse these same columns and
  // directory within one prepare() interval, including across submissions.
  uint32_t substep = 0;
};
// Collider voxel coordinates, inclusive. Read after the sweep status fence.
struct SweptBounds {
  core::Key lo;
  uint32_t flags;
  core::Key hi;
  uint32_t pad;
  std::optional<std::array<core::Key,2>> tiles(float spacing, const core::GridDecl &grid,
                                              float thickness) const;
};
static_assert(sizeof(SweptBounds)==32 && offsetof(SweptBounds,hi)==16);
struct Sweep {
  core::Candidates tiles;
  gpu::Page subdivisions; // u32 minimum uniform steps for this tick
  gpu::Page required;     // uint3 local tiles, swept candidates, pairs
  std::vector<std::pair<core::Id, const SweptBounds*>> emitters;
  bool obstacles = false;
};
class Colliders {
 public:
  virtual ~Colliders() = default;
  virtual gpu::Plan plan() const = 0;
  virtual ColliderUploads uploads(uint32_t grid_tiles) const = 0;
  static gpu::Kernel kernel();
  static gpu::Kernel face_kernel();
  static void warm(gpu::Device &device) { device.warm_group({kernel(), face_kernel()}); }
  virtual void bake(gpu::Step &, const gpu::Views &assets) const = 0;
  virtual Sweep prepare(gpu::Step &, const Motion &) const = 0;
  virtual void points(gpu::Step &, float frac, const gpu::View &positions,
                      uint32_t count, const Contacts &out) const = 0;
  // Project centres out of the union of solids at a prescribed clearance.
  // Offsets contain three vector planes, impact time and signed distance.
  virtual void project(gpu::Step &,float frac,float clearance,uint32_t count,
                       gpu::Page positions,gpu::Page drift,gpu::Page offsets,gpu::Page normals,gpu::Page velocities) const = 0;
  // One occlusion bit per corner of each negative-face and centre stencil.
  virtual void stencils(gpu::Step &, float frac, float pitch, gpu::Page markers,
                        uint32_t count, gpu::Page blocked) const = 0;
  virtual const std::vector<core::Id>& receivers() const = 0;
  virtual void integrate(gpu::Step &, float frac, const core::DeviceGrid &, float dt,
                         const gpu::View &loads, const gpu::View *temperature) const = 0;
  virtual void faces(gpu::Step &, float frac, const core::DeviceGrid &, const Walls &out) const = 0;
};
std::unique_ptr<Colliders> colliders(const core::Assets &, const std::vector<Solid> &,
                                     ColliderDemand, const gpu::Limits &);
} // namespace physika::world
