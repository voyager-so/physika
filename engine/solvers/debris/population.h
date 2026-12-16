// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/rigid/solver.h"
#include "core/ids.h"

namespace physika::debris {
struct ColliderMotion { dust::XYZ p, v, w; };
using Birth = std::function<core::Id(const dust::Event &, size_t, uint32_t)>;
class Population {
  struct Data;
  std::unique_ptr<Data> data;
 public:
  explicit Population(rigid::Solver &);
  ~Population();
  void checkpoint(core::Checkpoint &);
  uint64_t allocated() const;
  uint32_t size() const;
  void begin(const Frame &);
  void advance(size_t substep, const Frame &, const std::vector<ColliderMotion> &);
  void emit(std::vector<dust::Event> &, uint32_t, const Birth &, uint64_t limit);
  void publish(int64_t tick, core::Table &);
};
}
