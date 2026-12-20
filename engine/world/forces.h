// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/intent.h"
#include "gpu/plan.h"

namespace physika::world {
// Packed SoA. Host samples indexed by field then point, four floats per pair.
template<class Column> struct ForceInputs {
  Column id, P, v, samples;
};
struct Forces {
  core::Bytes records, payload;
  uint32_t count;
};
// A fluid sample is a complete destination-frame snapshot. No held fields
// or mutable field state need to be reconstructed on retry or resume.
struct FluidFields : Forces {
  float maxGuideSpeed = 0, maxAcceleration = 0;
};
inline constexpr uint32_t fluidPayloadLimit = 16u << 20;
struct FluidFieldCapacity {
  uint32_t rows = 0;
  uint64_t bytes() const { return rows ? 128ull*rows+fluidPayloadLimit : 0; }
};
FluidFieldCapacity fluid_field_capacity(const std::vector<core::Track> &);
FluidFields fluid_fields(const core::Tables &, const core::Assets &, int64_t tick);
Forces forces(const core::Table &fields, const core::Assets &, int32_t seed_frame);
void evaluate(const Forces &, const ForceInputs<const void *> &, uint32_t count,
              float *force_xyz);
// Reserve forces/params as four u32 words. Each dispatch snapshots 16 bytes.
void warm_forces(gpu::Device &);
void evaluate(gpu::Step &, const gpu::View &records, const gpu::View &payload,
              uint32_t fields, const ForceInputs<gpu::View> &, uint32_t count,
              const gpu::View &force_xyz);
} // namespace physika::world
