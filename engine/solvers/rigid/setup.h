// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/contact.h"
#include "solvers/fracture/impact.h"
#include "world/program.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace physika {
// Right-handed. Metres, kilograms, seconds, radians. Quaternion XYZW.
inline constexpr float coordinate_limit = 1e9f;
struct Xform {
  float p[3], q[4], s[3];
};

struct Pose {
  size_t body; // stable scene index
  std::array<float, 7> transform;
};
using Frame = std::vector<Pose>;

struct CollisionShape {
  std::string kind;
  std::vector<float> data;
  std::array<double, 3> mean_square{-1, -1, -1};
  uint32_t axis = 2;
};

struct PieceSetup {
  fracture::Part impact;
  uint64_t id;
  bool active;
  uint8_t kinematic, deact, start_deact, use_margin;
  float mass, friction, restitution, lin_damp, ang_damp, margin;
  int mask;
  int locks = 0; // world translation XYZ, rotation XYZ
  float linear_sleep, angular_sleep;
  // 0 = unanimated, 1 = always animated, 2 = sampled Animated flag.
  float radius() const {
    auto &s = xf.s;
    return shape->data[0] * (shape->kind == "SPHERE"
                                 ? std::max({s[0], s[1], s[2]})
                                 : std::max(s[(shape->axis + 1) % 3], s[(shape->axis + 2) % 3]));
  }
  float half_height() const { return shape->data[1] * xf.s[shape->axis]; }
  bool recorded() const { return active && kinematic != 1; }
  // A sampled track can alternate between Animated and disabled without
  // ever releasing the body. It still needs poses in the output.
  bool has_dynamic_sample = false;
  bool becomes_dynamic() const { return recorded() && (!kinematic || has_dynamic_sample); }
  bool accepts_mode(int mode) const {
    return mode == 1 || (mode == 2 && (!active || kinematic == 2)) ||
           (mode == 0 && kinematic == 2 && becomes_dynamic());
  }
  struct Track {
    std::array<int, 2> animated{};
    std::array<Xform, 2> track{}, relative{};
  };
  std::unique_ptr<Track> samples;
  Xform xf;
  std::shared_ptr<const CollisionShape> shape;
  int chip_material = 0;
  int parent = -1;
  bool sampled = false;
  std::unique_ptr<std::vector<PieceSetup>> children;
};
struct LinkSetup {
  std::string type;
  uint32_t a, b;
  int enabled, nocoll, breaking;
  float force, torque = INFINITY;
  bool material_strength = false, independent_limits = false;
  float break_force() const { return force; }
  Xform xf{}, frame_b{};
  bool local_frames = false;
  float distance[2]{}, swing[2]{}, twist[2]{};
  float linear_target[3]{}, angular_target[3]{};
  struct Axis {
    float lo = 0, hi = -1, stiffness = 0, damping = 0;
  } axes[6];
  struct Motor {
    int enabled;
    float velocity, impulse;
  } motors[2];
};

struct CollisionError : std::runtime_error {
  uint64_t piece;
  CollisionError(uint64_t piece, const std::string &message) : std::runtime_error(message), piece(piece) {}
};

struct BudgetError : std::runtime_error {
  const char *code;
  uint64_t bytes;
  BudgetError(const char *code, uint64_t bytes, const std::string &message)
      : std::runtime_error(message), code(code), bytes(bytes) {}
};

struct Sources {
  uint64_t random_key = 0;
  std::set<size_t> ids;
  bool matches(size_t a, size_t b) const { return ids.empty() || ids.count(a) || ids.count(b); }
};
struct Chips : Sources {
  uint16_t stream;
  int material;
  float amount;
};
struct Settings {
  core::ContactRules contact;
  uint64_t seed = 0;
  std::vector<Chips> chips;
  float debris = -1;
  uint32_t event_consumers = 0;
  bool needs_events() const { return event_consumers || debris > 0; }
  float gravity[3]{}, time_scale = 0;
  int substeps = 0, iterations = 0, f0 = 0, f1 = 0;
  float dt = 0;
  float step_seconds() const { return dt; }
};
struct Material {
  float mass, friction, restitution, linear, angular;
};
struct Field {
  std::string type, shape, falloff;
  uint32_t owner;
  int side, inverse_square, global;
  float fps, weight, strength, damping, flow, size;
  float origin[3], axis[3];
  float noise = 0;
  unsigned seed = 0;
  bool project = false;
  bool curve() const { return shape == "CURVE" || shape == "CURVE_EDGES"; }
  bool points() const {
    return shape == "POINTS" || shape == "PARTICLE_POINT" || shape == "PARTICLE_LINE" ||
           shape == "PARTICLE_PLANE";
  }
  bool point_force() const { return shape == "POINT" || shape == "PARTICLE_POINT"; }
  int stride() const {
    if (shape == "SURFACE" || shape == "CURVE")
      return 3;
    return points() || shape == "EDGES" || shape == "CURVE_EDGES" ? 2 : 0;
  }
  bool host_sampled() const { return type == "TEXTURE" || type == "FLUID_FLOW"; }
  bool contributes() const {
    if (type == "NONE" || weight <= 0 || (stride() && geometry.empty()))
      return false;
    if (type == "GUIDE" || (type == "VORTEX" && !point_force()))
      return true;
    if (type == "CHARGE" || type == "LENNARDJ")
      return flow != 0;
    if (type == "TEXTURE")
      return strength != 0;
    if (strength != 0 || noise > 0)
      return true;
    if (type == "DRAG")
      return damping != 0;
    return type != "HARMONIC" && type != "FLUID_FLOW" && flow != 0;
  }
  struct Range {
    float minimum, maximum, power;
  } distance, radial;
  // Asset storage is immutable and outlives the solver. Packed points may be unaligned.
  struct Geometry {
    const std::byte *data = nullptr;
    size_t count = 0;
    size_t size() const { return count; }
    bool empty() const { return !count; }
    std::array<float, 3> operator[](size_t i) const {
      std::array<float, 3> point;
      std::memcpy(point.data(), data + 12*i, 12);
      return point;
    }
  } geometry;
  std::array<unsigned char, 256> permutation{};
};
struct Changes {
  struct Load { std::array<float,3> force, torque, end_force, end_torque; };
  std::map<size_t, Load> loads;
  std::map<size_t, Field> fields;
  std::map<size_t, Material> materials;
  std::map<size_t, std::array<float, 3>> sizes;
  std::map<size_t, CollisionShape> meshes;
  std::map<size_t, LinkSetup> joints;
  float gravity[3]{}, time_scale = -1, dt = 0;
  int substeps = 0, iterations = 0;

  void apply_world(Settings &settings) const {
    if (time_scale >= 0) {
      settings.time_scale = time_scale;
      settings.dt = dt;
      std::copy_n(gravity, 3, settings.gravity);
    }
    if (substeps) {
      settings.substeps = substeps;
      settings.iterations = iterations;
    }
  }
};
using HostSampler =
    std::function<std::vector<std::array<float, 4>>(int, size_t, const std::vector<std::array<float, 3>> &)>;
struct RigidSetup {
  // Borrowed tick-zero columns, consumed synchronously during body creation.
  const uint32_t *rows;
  const float *v, *w;
  bool has_fields = false;
  std::vector<world::Program> programs;
  std::map<int, Changes> changes;
  Settings settings;
  std::vector<PieceSetup> bodies;
  std::vector<LinkSetup> joints;
};

float minimum_half_extent(const std::vector<PieceSetup> &bodies);
} // namespace physika
