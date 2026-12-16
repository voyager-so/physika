// SPDX-License-Identifier: MIT OR Apache-2.0
#include "scene.h"
#include "effects.h"
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace physika {
static constexpr int frame_limit = 1048574;  // Blender's frame-number limit

static void require(bool valid, const char *message) {
  if (!valid) throw std::runtime_error(message);
}

static bool flag(int v) { return v == 0 || v == 1; }

static bool between(float v, float lo, float hi) { return v >= lo && v <= hi; }

static void end_line(std::istringstream &in) {
  require(bool(in), "missing or invalid fields");
  if (in.eof()) return;
  in >> std::ws;
  require(in.eof(), "unexpected trailing fields");
}

static Xform read_xform(std::istringstream &in, bool allow_flat = false) {
  Xform x{};
  for (float &v : x.p) in >> v;
  for (float &v : x.q) in >> v;
  for (float &v : x.s) in >> v;
  require(bool(in), "invalid transform");
  for (float v : x.p) require(std::abs(v) <= coordinate_limit, "position out of range");
  for (float v : x.s) require((allow_flat ? v >= 0 : v > 0) && v <= coordinate_limit, "invalid scale");
  float length_sq = 0;
  for (float v : x.q) length_sq += v * v;
  require(between(length_sq, 0.99f, 1.01f), "rotation must be a unit quaternion");
  return x;
}

static float rotation_cosine(const Xform &a, const Xform &b) {
  auto normalized = [](const Xform &x) {
    const auto &q = x.q;
    float length = std::sqrt((q[0]*q[0] + q[1]*q[1]) + (q[2]*q[2] + q[3]*q[3]));
    return std::array<float, 4>{q[0]/length, q[1]/length, q[2]/length, q[3]/length};
  };
  auto u = normalized(a), v = normalized(b);
  float dot = (u[0]*v[0] + u[1]*v[1]) + (u[2]*v[2] + u[3]*v[3]);
  return std::min(1.f, std::abs(dot));
}

static void read_shape(std::istringstream &in, BodyRec &b) {
  bool hull = b.shape.kind == "CONVEX_HULL";
  bool mesh = b.shape.kind == "MESH";
  int count = 0;
  if (b.shape.kind == "COMPOUND" || (b.shape.kind == "EMPTY" && b.type == "PASSIVE")) return;
  if (b.shape.kind == "BOX") count = 3;
  else if (b.shape.kind == "SPHERE") count = 1;
  else if (b.shape.kind == "CAPSULE" || b.shape.kind == "CYLINDER") count = 2;
  else if (hull) {
    int vertices = 0;
    in >> vertices;
    require(in && vertices >= 1 && vertices <= (1 << 24), "invalid convex hull vertex count");
    b.shape.data.push_back(float(vertices));
    count = 3 * vertices;
  } else {
    require(mesh, "unsupported collision shape");
    if ((in >> std::ws).peek() == 'm') {
      std::string marker;
      in >> marker;
      require(marker == "moments", "invalid mesh moments");
      for (auto &value : b.shape.mean_square) {
        in >> value;
        require(in && value >= 0 && value <= double(coordinate_limit) * coordinate_limit,
                "invalid mesh moments");
      }
    }
  }
  for (int i = 0; mesh || i < count; ++i) {
    if (mesh && (in.eof() || (in >> std::ws).eof())) break;
    float v = 0;
    in >> v;
    require(bool(in), "missing or invalid collision shape data");
    if (mesh || hull)
      require(std::abs(v) <= coordinate_limit && std::abs(v * b.xf.s[i % 3]) <= coordinate_limit,
              "collision vertex out of range");
    else
      require(v > 0 && v <= coordinate_limit && v * std::min({b.xf.s[0], b.xf.s[1], b.xf.s[2]}) > 0 &&
              v * std::max({b.xf.s[0], b.xf.s[1], b.xf.s[2]}) <= coordinate_limit,
              "invalid collision dimensions");
    b.shape.data.push_back(v);
  }
  if (mesh) require(!b.shape.data.empty() && b.shape.data.size() % 9 == 0, "incomplete triangle mesh");
}

Scene read_scene(std::istream &fh) {
  Scene scene;
  auto &[plumes, chips, debris, gravity, fps, time_scale, substeps, iterations, f0, f1] = scene.settings;
  auto &bodies = scene.bodies;
  auto &joints = scene.joints;
  bool header = false;
  std::string line;
  bool world = false;
  size_t line_number = 0;
  std::unordered_map<std::string, size_t> by_name;
  std::unordered_map<std::string, size_t> constraint_names;
  try {
    while (std::getline(fh, line)) {
      ++line_number;
      std::istringstream in(line);
      std::string kind;
      if (!(in >> kind)) continue;
      if (!header) {
        require(kind == "physika", "expected physika scene header");
        std::string version;
        in >> version;
        require(version == "1", "unsupported scene version");
        end_line(in);
        header = true;
        continue;
      }
      require(world || kind == "world", "expected the world record first");
      if (kind == "world") {
        require(!world, "duplicate world record");
        int split;
        in >> gravity[0] >> gravity[1] >> gravity[2] >> fps >> substeps >> iterations >> time_scale >> f0 >> f1 >> split;
        end_line(in);
        require(fps > 0 && time_scale >= 0 && substeps >= 1 && substeps <= 32767 &&
                iterations >= 1 && iterations <= 1000 && flag(split), "invalid world settings");
        require(f0 >= -frame_limit && f1 <= frame_limit && f0 <= f1, "invalid frame range");
        for (float v : gravity) require(std::abs(v) <= coordinate_limit, "gravity out of range");
        float dt = scene.settings.step_seconds();
        require(time_scale == 0 || (dt > 0 && std::isfinite(dt) && std::isfinite(1.f / dt)), "invalid simulation time step");
        for (float v : gravity) require(std::isfinite(v * dt), "gravity and time step out of range");
        world = true;
      } else if (kind == "debris") {
        require(chips.empty() && debris < 0, "duplicate debris record");
        in >> debris;
        end_line(in);
        require(effects::debris_amount(debris), "invalid debris amount");
      } else if (kind == "chip_material") {
        std::string name, material;
        in >> name >> material;
        end_line(in);
        int preset = effects::debris_material(material);
        require(by_name.count(name) && preset > 0, "invalid chip material");
        bodies[by_name.at(name)].chip_material = preset;
      } else if (kind == "chips" || kind == "dust") {
        auto sources = [&](Sources &scope) {
          std::string id;
          while (in >> id) {
            require(by_name.count(id), "unknown effect source");
            scope.ids.insert(by_name.at(id));
          }
        };
        if (kind == "chips") {
          require(debris < 0 || !chips.empty(), "duplicate debris record");
          auto &c = chips.emplace_back();
          std::string material;
          in >> material >> c.amount;
          c.material = effects::debris_material(material);
          require(in && effects::debris_amount(c.amount) && c.material >= 0, "invalid chips");
          sources(c);
          require(!c.ids.empty(), "missing chip sources");
          debris = std::max(debris, c.amount);
          continue;
        }
        auto &dust = plumes.emplace_back();
        in >> dust.material >> dust.voxel >> dust.amount >> dust.turbulence;
        require(bool(in), "invalid dust settings");
        sources(dust);
        require(effects::smoke_material(dust.material) >= 0 && effects::smoke_voxel(dust.voxel) &&
                effects::smoke_amount(dust.amount) && effects::smoke_turbulence(dust.turbulence),
                "invalid dust settings");
      } else if (kind == "body") {
        BodyRec b{};
        int enabled;
        in >> b.name >> b.type >> b.kinematic >> enabled >> b.shape.kind >> b.mass >> b.friction >> b.restitution >>
            b.lin_damp >> b.ang_damp >> b.deact >> b.start_deact >> b.use_margin >> b.margin >>
            b.mask >> b.linear_sleep >> b.angular_sleep;
        require(in && (b.type == "ACTIVE" || b.type == "PASSIVE") &&
                (flag(b.kinematic) || (b.kinematic == 2 && b.type == "ACTIVE")) &&
                b.mask >= 0 && b.mask < (1 << 20) && b.linear_sleep >= 0 && std::isfinite(b.linear_sleep) &&
                b.angular_sleep >= 0 && std::isfinite(b.angular_sleep) && flag(enabled) && flag(b.deact) && flag(b.start_deact) && flag(b.use_margin),
                "invalid body settings");
        require(b.type == "PASSIVE" || enabled, "disabled active body");
        require(between(b.mass, 1e-12f, coordinate_limit) && (b.friction >= 0 && std::isfinite(b.friction)) &&
                between(b.restitution, 0, 1) && between(b.lin_damp, 0, 1) && between(b.ang_damp, 0, 1) &&
                between(b.margin, 0, coordinate_limit), "invalid body material or mass");
        b.xf = read_xform(in, b.shape.kind == "CONVEX_HULL" || b.shape.kind == "MESH");
        read_shape(in, b);
        end_line(in);
        require(bodies.size() < (1u << 23), "too many rigid bodies");
        require(by_name.emplace(b.name, bodies.size()).second, "duplicate body name");
        bodies.push_back(std::move(b));
      } else if (kind == "locks") {
        std::string id;
        int mask;
        in >> id >> mask;
        require(in && by_name.count(id) && mask > 0 && mask < 64, "invalid axis locks");
        auto &body = bodies[by_name.at(id)];
        require(body.recorded() && !body.locks, "expected a simulated body without axis locks");
        body.locks = mask;
        end_line(in);
      } else if (kind == "child") {
        BodyRec child{};
        in >> child.name >> child.shape.kind >> child.margin;
        require(in && by_name.count(child.name) && between(child.margin, 0, coordinate_limit),
                "invalid compound child");
        auto &parent = bodies[by_name.at(child.name)];
        require(parent.shape.kind == "COMPOUND" && child.shape.kind != "COMPOUND",
                "expected a leaf of a compound");
        child.type = parent.type;
        child.xf = read_xform(in);
        read_shape(in, child);
        end_line(in);
        parent.children.push_back(std::move(child));
      } else if (kind == "follow") {
        std::string child, parent;
        in >> child >> parent;
        require(in && by_name.count(child) && by_name.count(parent) && child != parent, "invalid follow bodies");
        auto &b = bodies[by_name.at(child)];
        require(!b.track.empty() && b.parent < 0 && bodies[by_name.at(parent)].type == "ACTIVE",
                "invalid follow relationship");
        b.parent = int(by_name.at(parent));
        for (auto &mode : b.animated) {
          b.relative.push_back(read_xform(in));
          if (b.type == "PASSIVE") {
            in >> mode;
            require(in && (mode == 1 || mode == 2), "invalid passive follow mode");
          }
        }
        end_line(in);
      } else if (kind == "stepping") {
        int frame, steps, passes;
        in >> frame >> steps >> passes;
        require(in && frame > f0 && frame <= f1 && steps >= 1 && steps <= 32767 &&
                passes >= 1 && passes <= 1000, "invalid stepping");
        auto &change = scene.changes[frame];
        require(!change.substeps, "duplicate stepping");
        change.substeps = steps;
        change.iterations = passes;
        end_line(in);
      } else if (kind == "track") {
        std::string name;
        int n = 0;
        in >> name >> n;
        require(in && n == f1 - f0 + 1, "track must contain one sample per frame");
        auto it = by_name.find(name);
        require(it != by_name.end(), "track refers to an unknown body");
        auto &b = bodies[it->second];
        require(b.kinematic && b.track.empty(), "unexpected or duplicate track");
        for (int i = 0; i < n; ++i) {
          Xform sample = read_xform(in);
          if (i == 0) {
            for (int d = 0; d < 3; ++d)
              require(sample.p[d] == b.xf.p[d], "initial track position differs from body position");
            require(rotation_cosine(sample, b.xf) >= 0.99999f,
                    "initial track rotation differs from body rotation");
          } else {
            for (int d = 0; d < 3; ++d) {
              require(std::abs(sample.s[d] - b.track.front().s[d]) <= 1e-5f * b.track.front().s[d],
                      "animated scale is unsupported");
            }
          }
          int animated = 1;
          if (b.kinematic == 2) in >> animated;
          require(in && (flag(animated) || animated == 2), "invalid Animated flag");
          b.animated.push_back(animated);
          if (animated == 0) b.has_dynamic_sample = true;
          b.track.push_back(sample);
        }
        end_line(in);
      } else if (kind == "field") {
        int frame;
        int id;
        Field f{};
        in >> frame >> id >> f.owner >> f.type;
        require(in && frame > f0 && frame <= f1 && id >= 0 && (f.owner == "-" || by_name.count(f.owner)),
                "invalid field sample");
        static const std::unordered_set<std::string> types = {
            "NONE", "GUIDE", "FORCE", "WIND", "VORTEX", "MAGNET", "HARMONIC", "DRAG",
            "CHARGE", "LENNARDJ", "TURBULENCE", "TEXTURE", "FLUID_FLOW"};
        require(types.count(f.type), "invalid field type");
        if (f.type != "NONE") {
          in >> f.shape >> f.falloff >> f.side >> f.inverse_square >> f.global;
          require(in && (f.shape == "POINT" || f.shape == "LINE" || f.shape == "PLANE" ||
                         f.stride()) &&
                  (f.falloff == "SPHERE" || f.falloff == "CONE" || f.falloff == "TUBE") &&
                  f.side >= -1 && f.side <= 1 && flag(f.inverse_square) && flag(f.global), "invalid field shape");
          in >> f.fps >> f.weight >> f.strength >> f.damping >> f.flow >> f.size;
          for (auto &x : f.origin) in >> x;
          for (auto &x : f.axis) in >> x;
          for (auto *r : {&f.distance, &f.radial}) in >> r->minimum >> r->maximum >> r->power;
          require(in && f.fps >= 1, "invalid field parameters");
          if (f.type == "TURBULENCE") {
            for (auto &h : f.permutation) {
              unsigned value;
              in >> value;
              require(in && value < 256, "invalid noise table");
              h = static_cast<unsigned char>(value);
            }
          }
          if (f.stride()) {
            size_t count;
            in >> count;
            require(in && count % f.stride() == 0, "invalid field geometry");
            for (size_t j = 0; j < count; ++j) {
              auto &v = f.geometry.emplace_back();
              in >> v[0] >> v[1] >> v[2];
              require(bool(in), "invalid field vertex");
            }
          }
          if (!in.eof()) in >> std::ws;
          if (!in.eof()) {
            std::string extra;
            in >> extra;
            if (extra == "project" && f.type == "TEXTURE" && f.global) {
              f.project = true;
            } else {
              in >> f.noise >> f.seed;
              require(in && extra == "noise" && f.type != "TEXTURE" && f.noise > 0, "invalid field option");
            }
          }
        }
        end_line(in);
        if (!f.contributes()) f.type = "NONE";  // Keep owner exclusion.
        require(scene.changes[frame].fields.emplace(id, std::move(f)).second, "duplicate field");
      } else if (kind == "resize" || kind == "deform") {
        int frame;
        std::string id;
        in >> frame >> id;
        require(in && frame > f0 && frame <= f1 && by_name.count(id), "invalid geometry sample");
        auto i = by_name.at(id);
        auto &body = bodies[i];
        auto &change = scene.changes[frame];
        if (kind == "resize") {
          std::array<float, 3> scale;
          bool flat = body.shape.kind == "CONVEX_HULL" || body.shape.kind == "MESH";
          for (float &v : scale) {
            in >> v;
            require(in && (flat ? v >= 0 : v > 0) && v <= coordinate_limit, "invalid resize");
          }
          require(body.shape.kind != "COMPOUND" && change.sizes.emplace(i, scale).second, "invalid resize target");
        } else {
          require(body.shape.kind == "MESH" && body.type == "PASSIVE", "deform requires a passive mesh");
          BodyRec sample{};
          sample.type = body.type;
          sample.xf = body.xf;
          sample.shape.kind = "MESH";
          read_shape(in, sample);
          require(sample.shape.data.size() == body.shape.data.size() &&
                  change.meshes.emplace(i, std::move(sample.shape)).second, "invalid mesh update");
        }
        end_line(in);
      } else if (kind == "environment" || kind == "material") {
        int frame = 0;
        in >> frame;
        require(in && frame > f0 && frame <= f1, "invalid change frame");
        auto &change = scene.changes[frame];
        if (kind == "environment") {
          require(change.time_scale < 0, "duplicate environment");
          for (auto &g : change.gravity) {
            in >> g;
            require(in && std::abs(g) <= coordinate_limit, "invalid gravity");
          }
          in >> change.time_scale;
          require(in && change.time_scale >= 0, "invalid time scale");
        } else {
          std::string id;
          Material m{};
          in >> id >> m.mass >> m.friction >> m.restitution >> m.linear >> m.angular;
          require(in && by_name.count(id) && between(m.mass, 1e-12f, coordinate_limit) &&
                  (m.friction >= 0 && std::isfinite(m.friction)) && between(m.restitution, 0, 1) &&
                  between(m.linear, 0, 1) && between(m.angular, 0, 1), "invalid material");
          require(change.materials.emplace(by_name.at(id), m).second, "duplicate material");
        }
        end_line(in);
      } else if (kind == "constraint" || kind == "joint_sample") {
        Joint c{};
        int frame = f0;
        if (kind == "joint_sample") {
          in >> frame >> c.name;
          require(in && frame > f0 && frame <= f1 && constraint_names.count(c.name), "invalid joint sample");
          c = joints[constraint_names.at(c.name)];
        } else {
          in >> c.name >> c.type >> c.a >> c.b;
        }
        in >> c.enabled >> c.nocoll >> c.breaking >> c.threshold;
        require(in && flag(c.enabled) && flag(c.nocoll) && flag(c.breaking) &&
                std::isfinite(c.threshold) && c.threshold >= 0, "invalid constraint settings");
        require(c.type == "FIXED" || c.type == "POINT" || c.type == "HINGE" ||
                c.type == "SLIDER" || c.type == "PISTON" || c.type == "GENERIC" ||
                c.type == "GENERIC_SPRING" || c.type == "MOTOR", "unsupported constraint type");
        require(c.a != c.b && by_name.count(c.a) && by_name.count(c.b), "invalid constraint endpoints");
        const BodyRec &a = bodies[by_name.at(c.a)], &b = bodies[by_name.at(c.b)];
        require(a.recorded() || b.recorded(),
                "constraint needs a dynamic endpoint");
        if (frame == f0) {
          require(constraint_names.emplace(c.name, joints.size()).second, "duplicate constraint name");
          c.xf = read_xform(in);
        }
        if (c.type == "MOTOR") {
          for (auto &m : c.motors) {
            in >> m.enabled >> m.velocity >> m.impulse;
            require(in && flag(m.enabled) && std::abs(m.velocity) <= coordinate_limit &&
                    between(m.impulse, 0, coordinate_limit), "invalid motor");
          }
        } else if (c.type != "FIXED" && c.type != "POINT") {
          for (auto &a : c.axes) {
            in >> a.lo >> a.hi >> a.stiffness >> a.damping;
            require(in && std::abs(a.lo) <= coordinate_limit && std::abs(a.hi) <= coordinate_limit &&
                    between(a.stiffness, 0, coordinate_limit) && between(a.damping, 0, coordinate_limit),
                    "invalid constraint limits or spring");
          }
        }
        end_line(in);
        if (frame == f0) joints.push_back(std::move(c));
        else require(scene.changes[frame].joints.emplace(constraint_names.at(c.name), c).second,
                     "duplicate joint sample");
      } else {
        throw std::runtime_error("unknown record type: " + kind);
      }
    }
  } catch (const std::runtime_error &e) {
    throw std::runtime_error("scene line " + std::to_string(line_number) + ": " + e.what());
  }
  require(fh.eof() && !fh.bad(), "could not read the scene");
  require(world, "missing world record");
  Settings current = scene.settings;
  for (auto &[frame, change] : scene.changes) {
    change.apply_world(current);
    float step = current.step_seconds();
    require(current.time_scale == 0 || (step > 0 && std::isfinite(step) && std::isfinite(1.f / step)),
            "invalid time scale");
    for (float g : current.gravity) require(std::isfinite(g * step), "gravity and time step out of range");
  }
  for (auto &b : bodies) {
    require(!b.kinematic || !b.track.empty(), "missing Animated track");
    require(b.shape.kind != "COMPOUND" || !b.children.empty(), "empty compound");
  }
  require(std::any_of(bodies.begin(), bodies.end(), [](const auto &b) { return b.recorded(); }),
          "the scene has no dynamic rigid bodies");
  return scene;
}
}  // namespace physika
