// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/scene.h"
#include "solids.h"
#include <random>
#include <map>
#include <set>

namespace physika::dust {
using Origin = std::array<int, 3>;
using Tiles = std::map<Origin, std::array<float, 512>>;

// Retained cloud allocations plus the entire frame's estimated VDB trees.
struct Budget {
  uint64_t bytes;
  size_t record = 0;
  void check(uint64_t extra) const {
    if (bytes + extra > (512ull << 20))
      throw BudgetError("smoke.memory", bytes + extra, std::to_string(record) +
                        " Combined smoke allocation exceeds 512 MiB.");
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
  std::mt19937 rng{724};
  float time = 0;

 public:
  uint64_t allocated() const { return particles.capacity() * sizeof(Particle); }
  Tiles frame(const Settings &, const Dust &, std::vector<Event> events, const Solids &, int threads, Tree &);
};
}
