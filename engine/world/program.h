// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/intent.h"

namespace physika::world {
struct Program {
  std::vector<uint32_t> targets, code;
  uint32_t force, torque;
};
Program compile(const core::ForceProgram &, const std::function<uint32_t(core::Id)> &resolve);
void evaluate(const Program &, const float *state, size_t bodies, float time, float dt,
              size_t begin, size_t end, float *loads);
}
