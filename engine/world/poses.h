// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "gpu/plan.h"
#include "core/vsim.h"

namespace physika::world {
struct PoseDemand {
  float h = 0; // smallest positive consumer spacing, zero for no motion input
  // Leave events and sites both zero for motion-only consumers.
  uint32_t pieces = 0, knots = 0, events = 0, sites = 0;
};
struct Batch {
  uint32_t count;
  gpu::Views columns;
};
struct Poses {
  int64_t tick;
  Batch pieces, knots, events, event_sites;
  gpu::Value ready;
};
class PoseRing {
 public:
  virtual ~PoseRing() = default;
  virtual std::optional<Poses> publish(const core::Generation &, gpu::Executor &,
                                       const std::function<bool(gpu::Progress)> &, gpu::Chunks *pending = nullptr) = 0;
  virtual Poses seed(const core::Generation &, gpu::Executor &) = 0;
  virtual void retire(int64_t tick, gpu::Value last_reader) = 0;
};
std::vector<core::TableDecl> pose_schema(PoseDemand);
gpu::Plan pose_plan(PoseDemand, uint32_t depth, const gpu::Limits &);
std::unique_ptr<PoseRing> pose_ring(PoseDemand, uint32_t depth, gpu::Device &, const gpu::Views &);
} // namespace physika::world
