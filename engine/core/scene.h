// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <istream>
#include <functional>
#include <map>
#include <string>
#include <set>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace physika {
// Right-handed Z up. Metres, kilograms, seconds, radians. Quaternion XYZW.
inline constexpr float coordinate_limit = 1e9f;
// Bullet caps the combined coefficient. Individual Blender values can
// be large enough that even a finite pair overflows a float product.
inline float combined_friction(float a, float b) {
  return float(std::min(10.0, double(a) * b));
}

struct Xform {
  float p[3], q[4], s[3];
};

struct Pose {
  size_t body;  // stable scene index
  std::array<float, 7> transform;
};
using Frame = std::vector<Pose>;

struct CollisionShape {
  std::string kind;
  std::vector<float> data;
  std::array<double, 3> mean_square{-1, -1, -1};
};

struct BodyRec {
  std::string name, type;
  int kinematic, deact, start_deact, use_margin;
  float mass, friction, restitution, lin_damp, ang_damp, margin;
  int mask;
  int locks = 0;  // world translation XYZ, rotation XYZ
  float linear_sleep, angular_sleep;
  // 0 = unanimated, 1 = always animated, 2 = sampled Animated flag.
  float radius() const {
    auto &s = xf.s;
    return shape.data[0] * (shape.kind == "SPHERE" ? std::max({s[0], s[1], s[2]}) : std::max(s[0], s[1]));
  }
  float half_height() const { return shape.data[1] * xf.s[2]; }
  bool recorded() const { return type == "ACTIVE" && kinematic != 1; }
  // A sampled track can alternate between Animated and disabled without
  // ever releasing the body. It still needs poses in the output.
  bool has_dynamic_sample = false;
  bool becomes_dynamic() const { return recorded() && (!kinematic || has_dynamic_sample); }
  std::vector<int> animated;
  Xform xf;
  CollisionShape shape;
  int chip_material = 0;
  int parent = -1;
  std::vector<Xform> relative;
  bool sampled = false;
  std::vector<BodyRec> children;
  std::vector<Xform> track;
};
struct Joint {
  std::string name, type, a, b;
  int enabled, nocoll, breaking;
  float threshold;
  float break_force() const {
    constexpr float reference_hz = 240;
    return threshold * reference_hz;
  }
  Xform xf;
  struct Axis { float lo = 0, hi = -1, stiffness = 0, damping = 0; } axes[6];
  struct Motor { int enabled; float velocity, impulse; } motors[2];
};

struct BudgetError : std::runtime_error {
  const char *code;
  uint64_t bytes;
  BudgetError(const char *code, uint64_t bytes, const std::string &message)
      : std::runtime_error(message), code(code), bytes(bytes) {}
};

struct Sources {
  std::set<size_t> ids;
  bool matches(size_t a, size_t b) const { return ids.empty() || ids.count(a) || ids.count(b); }
};
struct Chips : Sources {
  int material;
  float amount;
};
struct Dust : Sources {
  std::string material;
  float voxel = 0, amount = 0, turbulence = 0;
};
struct Settings {
  std::vector<Dust> dust;
  std::vector<Chips> chips;
  bool emits_dust() const {
    return std::any_of(dust.begin(), dust.end(), [](const Dust &d) { return d.amount > 0; });
  }
  float debris = -1;
  bool needs_events() const { return debris > 0 || emits_dust(); }
  bool effects() const { return debris >= 0 || !dust.empty(); }
  float gravity[3]{}, fps = 0, time_scale = 0;
  int substeps = 0, iterations = 0, f0 = 0, f1 = 0;
  float step_seconds() const { return time_scale / fps / substeps; }
};
struct Material {
  float mass, friction, restitution, linear, angular;
};
struct Field {
  std::string type, shape, falloff, owner;
  int side, inverse_square, global;
  float fps, weight, strength, damping, flow, size;
  float origin[3], axis[3];
  float noise = 0;
  unsigned seed = 0;
  bool project = false;
  bool curve() const { return shape == "CURVE" || shape == "CURVE_EDGES"; }
  bool points() const {
    return shape == "POINTS" || shape == "PARTICLE_POINT" || shape == "PARTICLE_LINE" || shape == "PARTICLE_PLANE";
  }
  bool point_force() const { return shape == "POINT" || shape == "PARTICLE_POINT"; }
  int stride() const {
    if (shape == "SURFACE" || shape == "CURVE") return 3;
    return points() || shape == "EDGES" || shape == "CURVE_EDGES" ? 2 : 0;
  }
  bool contributes() const {
    if (type == "NONE" || weight <= 0 || (stride() && geometry.empty())) return false;
    if (type == "GUIDE" || (type == "VORTEX" && !point_force())) return true;
    if (type == "CHARGE" || type == "LENNARDJ") return flow != 0;
    if (type == "TEXTURE") return strength != 0;
    if (strength != 0 || noise > 0) return true;
    if (type == "DRAG") return damping != 0;
    return type != "HARMONIC" && type != "FLUID_FLOW" && flow != 0;
  }
  struct Range { float minimum, maximum, power; } distance, radial;
  std::vector<std::array<float, 3>> geometry;
  std::array<unsigned char, 256> permutation{};
};
struct Changes {
  std::map<size_t, Field> fields;
  std::map<size_t, Material> materials;
  std::map<size_t, std::array<float, 3>> sizes;
  std::map<size_t, CollisionShape> meshes;
  std::map<size_t, Joint> joints;
  float gravity[3]{}, time_scale = -1;
  int substeps = 0, iterations = 0;

  void apply_world(Settings &settings) const {
    if (time_scale >= 0) {
      settings.time_scale = time_scale;
      std::copy_n(gravity, 3, settings.gravity);
    }
    if (substeps) {
      settings.substeps = substeps;
      settings.iterations = iterations;
    }
  }
};
using HostSampler = std::function<std::vector<std::array<float, 4>>(
    int, size_t, const std::vector<std::array<float, 3>> &)>;
struct Scene {
  HostSampler sample_host;
  std::map<int, Changes> changes;
  Settings settings;
  std::vector<BodyRec> bodies;
  std::vector<Joint> joints;
};

Scene read_scene(std::istream &input);
float minimum_half_extent(const std::vector<BodyRec> &bodies);
}  // namespace physika
