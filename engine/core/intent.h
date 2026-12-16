// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "asset.h"
#include "clock.h"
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
struct Record {
  std::string kind, name, material;
  std::vector<std::string> targets;
  std::map<std::string, float> parameters, profile;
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
struct Intent {
  Up up;
  std::array<double, 3> origin;
  Clock clock;
  Vec3 gravity;
  uint64_t seed;
  uint32_t substeps, iterations;
  Streams streams;
  std::vector<Id> dense;
  std::vector<Object> objects;
  std::vector<Record> records;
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
