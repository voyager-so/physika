// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/checkpoint.h"
#include "solvers/rigid/setup.h"
#include "solids.h"
#include <map>
#include <set>

namespace physika::dust {
using Origin = std::array<int, 3>;
using Tiles = std::map<Origin, std::array<float, 512>>;

// Retained cloud allocations plus the entire frame's estimated VDB trees.
struct Budget {
  uint64_t bytes;
  uint64_t limit = 512ull << 20;
  size_t record = 0;
  void check(uint64_t extra) const {
    if (bytes + extra > limit)
      throw BudgetError("smoke.memory", bytes + extra, std::to_string(record) +
                        " Combined smoke allocation exceeds the available budget.");
  }
  void add(uint64_t extra) { check(extra); bytes += extra; }
};

struct Tree {
  Budget &budget;
  std::set<Origin> lower, upper;
  uint64_t bytes = 65536;
  explicit Tree(Budget &b) : budget(b) {}
  void leaf(Origin p) {
    uint64_t extra = 4096;
    if (lower.insert({p[0]&~127, p[1]&~127, p[2]&~127}).second) extra += 49152;
    if (upper.insert({p[0]&~4095, p[1]&~4095, p[2]&~4095}).second) extra += 327680;
    budget.add(extra);
    bytes += extra;
  }
};

class Cloud {
  struct Particle {
    XYZ p, v;
    float age, area, settling, birth;
  };
  std::vector<Particle> particles;
  float time = 0;

 public:
  void checkpoint(core::Checkpoint &io) {
    // Growth and peak admission are based on retained allocation.
    size_t capacity = particles.capacity();
    io(capacity);
    io.require(capacity <= (1u << 20));
    size_t n = particles.size();
    io(n);
    io.require(n <= capacity);
    if (io.reading()) {
      io.admit(n, sizeof(Particle), sizeof(Particle));
      io.admit(capacity - n, 0, sizeof(Particle));
      particles.reserve(capacity);
      particles.resize(n);
    }
    io.array(particles.data(), n);
    io(time);
  }
  uint64_t allocated() const { return particles.capacity() * sizeof(Particle); }
  Tiles frame(const Settings &, const Dust &, std::vector<Event> events, const Solids &, int threads, uint32_t tick, Tree &);
};
}
