// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace physika::core {
enum class Mix { product, geometric_mean, minimum, maximum, average };

inline float combine(Mix rule, float a, float b) {
  switch (rule) {
    case Mix::geometric_mean: return float(std::sqrt(double(a) * b));
    case Mix::minimum: return std::min(a, b);
    case Mix::maximum: return std::max(a, b);
    case Mix::average: return (a + b) * .5f;
    // Bullet caps the combined coefficient, even for large finite inputs.
    case Mix::product: return float(std::min(10.0, double(a) * b));
  }
  std::abort();
}

struct ContactRules {
  Mix friction = Mix::product, restitution = Mix::product;
};
} // namespace physika::core
