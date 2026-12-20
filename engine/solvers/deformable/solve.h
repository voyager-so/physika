// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "world/module.h"
#include <cmath>
#include <filesystem>

namespace physika::deformable {
using core::Vec3;
using core::Quat;
using U = uint32_t;

// Packed rows shared with the Slang bindings.
struct Edge {
  U a, b;
  float rest, compliance, initial, duration;
  U tensionOnly = 0;
  U c = UINT32_MAX, d = UINT32_MAX;
  float fraction = 0, projection = 0, limit = 0, maxForce = 0;
};
struct Fabric {
  float density, stretch, bend, friction, shell;
  Vec3 wind;
  float selfGap, selfFriction = 0, entrainment = 1, pressure = 0;
  Vec3 acceleration{0, 0, -9.81f};
  float diffusion = 150;
  U backfaceCull = 0;
  float drag = 0;
};
struct Node {
  Vec3 rest;
  float goal, h2 = 1e30f;
  float farPin = -1, farSpan = 1e30f, closure = 0;
  U partners = 0;
  float anchor = -1, span = 1e30f, compliance = 0;
  U chamber = 0, first = 0, end = 0, patch = 0;
};
struct Pressure {
  bool enabled = false;
  float target = -1, scale = 0, density = 0;
};
struct Block {
  U root, faces, count, points, size;
};
struct Chamber {
  U root, first, count, size;
  float target, orientation, scale, density, freeFraction;
};

struct Points {
  std::vector<Vec3> position, velocity;
  std::vector<float> inverseMass, spacing;
  std::vector<U> pin, owner;
  std::vector<Node> nodes;
};
struct Surface {
  std::vector<U> triangles, offsets, incident;
  std::vector<Fabric> materials;
  std::vector<bool> dynamic;
  std::vector<U> closed, patches;
};

// All sources of distance rows compete for the same endpoint colors.
class Distances {
  std::vector<std::vector<bool>> used;
  std::vector<std::vector<Edge>> groups;

public:
  explicit Distances(U n) : used(n) {}
  void add(Edge edge, bool prescribed);
  struct Schedule {
    std::vector<Edge> edges;
    std::vector<U> counts;
  };
  Schedule pack() &&;
};

struct Model {
  Points points;
  Surface surface;
  Distances::Schedule distances;
  U frames, bodies, fields, quality, baseSteps;
  float fps, shell, minShell;
  std::vector<Block> blocks;
  std::vector<Chamber> chambers;
  U contactSteps;
  Vec3 origin, fieldOrigin;

  // The importer puts the simulated cloth first, even when every
  // vertex is pinned. Native batches can order their sheets freely.
  bool isCloth(U sheet) const {
    return surface.dynamic[sheet] || (quality && sheet == 0);
  }
};
void buildChambers(Model &, const std::vector<Pressure> &, const std::vector<U> &);

// The adapter streams one rigid asset at a time, then one sample per
// committed interval. Retry never advances the source.
struct Collider {
  core::Shape shape;
  bool open;
};
struct Motion {
  world::Forces fields;
  std::vector<Vec3> targets, positions;
  std::vector<Quat> rotations;
};
struct Source {
  std::function<Collider(Vec3 &, Quat &)> collider;
  std::function<void(Motion &)> sample;
  std::function<void(core::Checkpoint &)> cursor;
};

inline float length(Vec3 x) {
  return std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
}
inline Vec3 sub(Vec3 a, Vec3 b) {
  for (int i = 0; i < 3; i++)
    a[i] -= b[i];
  return a;
}

void warm(gpu::Device &);
void solve(Model &, Source &, const std::filesystem::path &raw, core::Hash key,
           U target, U threads, const std::filesystem::path &folder, gpu::Session *,
           int64_t &published);
} // namespace physika::deformable
