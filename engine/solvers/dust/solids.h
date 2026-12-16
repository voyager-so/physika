// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/rigid/setup.h"
#include "event.h"
#include <memory>

namespace JPH { class AABox; class Body; class Shape; class Vec3; }

namespace physika::dust {
struct Hit;
// Keep Jolt shapes alive across glue regrouping.
class Solids {
  struct Data;
  std::unique_ptr<Data> data;
 public:
  Solids();
  ~Solids();
  void add(const JPH::Body &, const PieceSetup &, int birth = 0);
  void retire(size_t id, const JPH::Body &, int end = 0);
  void begin_frame();
  void replace(size_t id, const JPH::Shape &shape);
  void record(const Frame &poses);
  void update(const Frame &poses, const Frame &animated, bool first, int offset = 0);
  void visit_bounds(const JPH::AABox &path, const std::function<void(const JPH::AABox &)> &visit) const;
  bool crossing(const JPH::Vec3 &from, const JPH::Vec3 &to, Hit &hit,
                const std::function<bool(size_t)> &accept = {}) const;
  bool move(XYZ start, XYZ &end, XYZ &velocity, float dt, float birth) const;
};
}
