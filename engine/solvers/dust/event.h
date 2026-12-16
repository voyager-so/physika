// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace physika::dust {
inline constexpr float skin = .0005f;  // contact separation in metres
using XYZ = std::array<float, 3>;
struct Event {
  XYZ position, velocity;
  float speed, yield;
  float closing = -1;  // negative for a bond rupture
  int material = 0;
  float birth = 0;  // Fraction of the frame elapsed at emission.
  size_t a = 0, b = 0;  // Incident fragment indices.
  std::vector<XYZ> rim;  // Patch samples for airborne fines. Chips use the centroid.
};

inline void prepare(std::vector<Event> &events) {
  for (const auto &e : events) {
    if (!std::isfinite(e.speed) || !std::isfinite(e.closing) || !(e.yield >= 0 && e.yield <= 2))
      throw std::runtime_error("invalid dust event");
    for (auto &p : e.rim)
      for (float x : p)
        if (!std::isfinite(x)) throw std::runtime_error("non-finite dust contact");
    for (int i = 0; i < 3; ++i)
      if (!std::isfinite(e.position[i]) || !std::isfinite(e.velocity[i]))
        throw std::runtime_error("non-finite dust event");
  }
  // Contact callbacks race on worker threads. Assign random samples in spatial order.
  std::sort(events.begin(), events.end(), [](const Event &a, const Event &b) {
    return std::tie(a.position,a.velocity,a.speed,a.yield,a.closing,a.material,a.birth,a.rim,a.a,a.b) < std::tie(b.position,b.velocity,b.speed,b.yield,b.closing,b.material,b.birth,b.rim,b.a,b.b);
  });
}
}
