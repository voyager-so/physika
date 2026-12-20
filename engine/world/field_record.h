// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/rigid/setup.h"
#include "forces.h"

namespace physika::world {
enum class BatchMode : uint32_t { all, query, sampled, accumulate };
void append_field(Forces &, const Field &, core::Id, int32_t);
core::ByteView bind_field(Forces &, const Field &, int32_t);
void evaluate_batch(const Forces &, core::ByteView, const ForceInputs<const void *> &, uint32_t count, float *out,
                    BatchMode, uint32_t sources);
Field decode_field(const core::Table &, const core::Assets &, uint32_t);
}
