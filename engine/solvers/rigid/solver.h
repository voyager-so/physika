// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/checkpoint.h"
#include "solvers/rigid/setup.h"
#include "solvers/dust/solids.h"
#include "solvers/dust/event.h"
#include <memory>
#include <set>

namespace physika::debris { class Population; }
namespace physika::rigid {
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

struct Shard {
  size_t index, parent, root;
  float mass;
  fracture::Part solid;
};
class Solver {
 public:
  Solver(RigidSetup scene, int threads);
  ~Solver();
  const Settings &settings() const;
  // Zero-based interval from sample to sample + 1, then each substep in order.
  using Sample = std::function<void(int)>;
  void checkpoint(core::Checkpoint &, int tick, const Sample &);
  void begin_frame(int sample);
  void step(int sample, int substep, const HostSampler &);
  std::vector<dust::Event> take_dust();
  dust::Solids &solids();
  std::vector<Shard> births();
  Frame shards() const;
  size_t live_shards() const;
  uint64_t shard_bytes() const;
  std::vector<dust::Event> reports();
  void sample_pose(size_t i, Xform pose, Xform relative, int mode);
  void sample_inputs(int tick, Changes);
  struct Motion {
    std::array<float,7> pose;
    dust::XYZ v, w, scale;
    float mass;
    bool asleep, kinematic, alive;
  };
  Motion motion(size_t i, int tick);

  const Stats &stats() const;

 private:
  friend class debris::Population;
  struct State;
  std::unique_ptr<State> state;
};

}  // namespace physika::rigid
