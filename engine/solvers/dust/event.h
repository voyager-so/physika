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
// Published as events.rigid.emit. All nonzero modes also emit chips.
// The three patch shapes repeat for a jet into B and a jet into A.
// Keep the original values for patches without a directed jet.
enum class Emission : uint8_t {
  none, full, along_normal, against_normal,
  into_b, along_into_b, against_into_b,
  into_a, along_into_a, against_into_a
};
inline Emission direct(Emission patch, bool a, bool b) {
  return patch == Emission::none || a == b ? patch :
         Emission(uint8_t(patch) + (b ? 3 : 6));
}
inline Emission shape(Emission emission) {
  return emission == Emission::none ? emission : Emission(1 + (uint8_t(emission)-1)%3);
}
inline float direction(Emission emission) {
  return emission >= Emission::into_a ? -1.f : emission >= Emission::into_b ? 1.f : 0.f;
}
struct Event {
  XYZ position, velocity;
  float speed, yield;
  float closing = -1;  // negative for a bond rupture
  int material = 0;
  float birth = 0;  // Fraction of the frame elapsed at emission.
  size_t a = 0, b = 0;  // Incident fragment indices.
  size_t link = size_t(-1);
  XYZ normal{}, relative{}, linear{}, angular{};
  float impulse = 0;
  std::vector<XYZ> rim;  // Patch samples for airborne fines. Chips use the centroid.
  Emission emit = Emission::full;
  uint32_t ordinal = 0;
  uint64_t contact_pair = 0;  // Solver body pair before compound leaf selection.
  bool opening = false;  // Previously reported failure, now separated.
  std::vector<XYZ> site_velocity;
  float site_area = 0;  // m² of new surface represented by each equal-area sample
  uint64_t incident_a = 0, incident_b = 0;  // Persistent endpoints before emitter selection.
};

// Preserve a swept hit just inside the interval even when converting to
// frame time would round it onto the following knot.
inline float impact_time(float begin, float end, float fraction) {
  float time = begin + fraction * (end - begin);
  return fraction < 1 && time >= end ? std::nextafter(end, begin) : time;
}

// Cuts are published at the end of the step that broke the bond.
// A swept impact can land anywhere in a step. Compare with the same
// float boundary used by the solver, including for nonbinary fractions.
inline int emission_step(float birth, bool cut, int steps) {
  int boundary = int(std::round(birth * steps));
  if (cut || birth < float(boundary) / steps) --boundary;
  return std::clamp(boundary, 0, steps - 1);
}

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
