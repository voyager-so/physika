// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
  size_t link = size_t(-1);
  XYZ normal{}, relative{};
  float impulse = 0;
  std::vector<XYZ> rim;  // Patch samples for airborne fines. Chips use the centroid.
  bool emit = true;
  uint32_t ordinal = 0;
  uint64_t incident_a = 0, incident_b = 0;  // Persistent endpoints before emitter selection.
};

template<class Identity>
inline void prepare(std::vector<Event> &events, Identity identity) {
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
  // Link and incident piece identities precede spatial tie breakers, so a
  // host rotation cannot reorder distinct breaks and exchange their draws.
  auto key = [&](const Event &e) {
    return std::make_tuple(e.birth, identity(e),
                           std::tie(e.speed, e.yield, e.closing, e.material, e.position, e.velocity,
                                    e.rim, e.normal, e.relative, e.impulse, e.emit));
  };
  std::sort(events.begin(), events.end(), [&](const Event &a, const Event &b) { return key(a) < key(b); });
}
}
