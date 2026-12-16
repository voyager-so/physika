// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/rigid/solver.h"
#include <functional>

namespace physika {
using FrameSink = std::function<void(int, const Frame &)>;
double simulate(rigid::Solver &solver, const FrameSink &emit);
}
