// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <cstdint>

namespace physika::dust {
// Dry airborne fraction. Mineral masonry, wood fibres and glass splinters
// share the three stable chip classes. Surface counts both exposed sides.
// 0.25 mm damaged skin at 2350 kg/m³, ~5% lofted. Milling at 25 kJ/kg
// with 5% of dissipated work feeding airborne fines.
struct Powder {
  float kg_per_m2, kg_per_joule;
  float mass(float surface, float work) const {
    return kg_per_m2 * surface + kg_per_joule * work;
  }
};
inline Powder powder(uint32_t material) {
  switch (material) {
    case 1: return {.0006f, 2.5e-8f};
    case 2: return {.00024f, 1.e-8f};
    default: return {.03f, 2.e-6f};
  }
}
// Spherical grains, Qext ~2, diameter 10 µm and density 2400 kg/m³.
inline constexpr float extinction = 125.f; // m²/kg
}
