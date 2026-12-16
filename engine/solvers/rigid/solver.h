// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/scene.h"
#include "solvers/dust/solids.h"
#include "solvers/dust/event.h"
#include <memory>
#include <set>

namespace physika::rigid {
struct ChipSample {
  dust::XYZ position, rotation, scale;
  float first, last, material;
};
inline constexpr unsigned scratch_bytes = 1024u * 1024u * 1024u;

struct Stats {
  size_t constraints = 0, recoveries = 0;
  std::vector<size_t> emitted_chips;
  int broken = 0;
  float slop = 0;
  // Bound diagnostic output independently of scene size.
  struct Sample {
    std::set<size_t> ids;
    void add(size_t i) { if (ids.size() < 8) ids.insert(i); }
  };
  Sample capped_velocity, fast_kinematic, outside, moving;
};

class Solver {
 public:
  Solver(Scene scene, int threads);
  ~Solver();
  const Settings &settings() const;
  // Zero-based interval from sample to sample + 1, then each substep in order.
  void begin_frame(int sample);
  void step(int sample, int substep);
  void capture(int frame, Frame &out);
  std::vector<dust::Event> take_dust();
  dust::Solids &solids();
  Frame animated() const;
  size_t chip_count() const;
  void chips(int frame, std::vector<ChipSample> &);
  const Stats &stats() const;

 private:
  struct State;
  std::unique_ptr<State> state;
};

}  // namespace physika::rigid
