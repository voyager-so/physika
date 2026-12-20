// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/ids.h"
#include "solvers/dust/event.h"

namespace physika::debris {
struct Trail {
  core::Id a, b;
  dust::XYZ start, delta;
  float begin, end, area;
};
} // namespace physika::debris
