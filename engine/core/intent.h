// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "asset.h"
#include "clock.h"
#include "contact.h"
#include "frame.h"
#include "ids.h"
#include "names.h"
#include <functional>
#include <stdexcept>

namespace physika::core {
struct Error : std::runtime_error {
  Error(std::string code, std::string message, std::string fix, std::string path = {},
        std::string target = {}, uint64_t bytes = 0)
      : std::runtime_error(message), code(code), module(code.substr(0, code.find('.'))),
        target(target), path(path), fix(fix), bytes(bytes) {}
  std::string code, module, target, path, fix;
  uint64_t bytes = 0;
};
struct Object {
  std::string key, name;
  Id id, parent = 0, piece = 0, link = 0;
};
struct MeshFlow {
  Id piece;
  float thickness, volume, inherit, normal;
  std::array<float,16> sample;
  uint32_t absolute, velocity;
  std::vector<float> mask; // triangle corners in collision asset order
  float heatRate = 0, heatRateKs = 0; // W/m³ or local K/s
  uint32_t tick = 0;
  std::vector<std::array<float,8>> particles; // centre, radius, velocity and normalisation
  std::array<float,3> color{.7f,.7f,.7f};
};
struct Whitewater {
  uint32_t types = 7; // spray, foam, bubbles
  float airMin = 5, airMax = 20, crestMin = 2, crestMax = 8, energyMin = 1, energyMax = 5;
  float airRate = 40, crestRate = 200, buoyancy = .5f, drag = .6f;
  float lifeMin = 4, lifeMax = 10; // seconds
};
struct Record {
  std::string kind, name, material;
  std::vector<std::string> targets;
  std::map<std::string, float> parameters, profile;
  std::vector<MeshFlow> flows;
  std::optional<std::array<float,3>> sootColor;
  struct LiquidBox {
    Vec3 center, size, velocity;
    std::string behavior;
  };
  std::vector<LiquidBox> liquidBoxes;
  std::optional<std::array<Vec3,2>> liquidBounds;
  uint32_t closed = 0;
  float buoyancy = 1, heatLift = 1;
  Whitewater whitewater;
};
struct Prototype {
  Hash collision;
  std::optional<Hash> mesh;
  Vec3 com{};
  std::array<float, 9> inertia{};
};
struct Shape {
  std::string kind;
  uint32_t axis = 2;
  std::vector<float> data;
  std::array<double, 3> mean_square{-1, -1, -1};
  struct Child { Hash shape; Vec3 P; Quat orient; Vec3 scale; float margin; };
  std::vector<Child> children;
};
Shape decode_shape(ByteView);
Bytes encode_shape(const Shape &);
struct Block {
  Hash hash;
  std::string pack;
  uint64_t offset, bytes;
};
using Blocks = std::vector<Block>;
using Read = std::function<void(const Block &, void *)>;
using Write = std::function<void(const Block &, const void *)>;
struct Track {
  int64_t tick;
  float frac;
  std::string table;
  uint32_t count;
  std::map<std::string, Blocks> columns;
};
struct ForceProgram {
  std::string force, torque;
  std::vector<Id> targets;
  std::map<std::string, std::vector<float>> inputs;
  std::map<std::string, Id> bodies;
};
struct Intent {
  Up up;
  std::array<double, 3> origin;
  Clock clock;
  Vec3 gravity;
  uint64_t seed;
  uint32_t substeps, iterations;
  ContactRules contact;
  Streams streams;
  std::vector<Id> dense;
  std::vector<Object> objects;
  std::vector<Record> records;
  std::vector<ForceProgram> programs;
  std::vector<Prototype> prototypes;
  std::map<std::string, TableDecl> schemas;
  std::vector<GridDecl> grids;
  std::vector<Track> tracks;
  std::vector<LineageSpan> lineage;
  Tables initial;
  Assets assets;
  std::vector<std::string> slots;
  Hash initial_key{};
};
} // namespace physika::core
