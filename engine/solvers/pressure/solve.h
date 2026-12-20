// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "core/sparse.h"

namespace physika::pressure {
struct Report {
  double relative_l2 = 0, discarded_divergence = 0;
  bool rebuilt = false;
};
struct Cache;
struct Workspace;
struct Solver {
  gpu::Device &device;
  core::Vec3 ambient{};
  uint64_t host_bytes = UINT64_MAX, device_bytes = UINT64_MAX;
  std::shared_ptr<Cache> cache{};
  // Only the graph and its allocation survive a tick. No pressure or
  // Krylov iterate is an input to the next tick.
  std::shared_ptr<Workspace> workspace{};
  static constexpr unsigned bindings_count = 26;
  static constexpr unsigned cycles = 8, maximum = 64;
  unsigned budget = cycles;
  static constexpr unsigned page_shift(uint64_t bytes) {
    return bytes >= (1024ull << 20) ? 3 : bytes >= (512ull << 20) ? 2 : bytes >= (256ull << 20) ? 1 : 0;
  }
  // Four row pages and at most two hierarchy rows per fine voxel.
  static constexpr unsigned tile_limit(uint64_t bytes) {
    return (4u << (22 + page_shift(bytes))) / (2 * 512);
  }
  // Linear part of the solve() allocations. Two hierarchy rows, fifteen
  // edges, five double-length vectors and six vectors including the shell.
  // The last term covers seam, shell and graph directory words.
  static constexpr uint64_t bytes_per_tile =
      512ull * (2 * 24 + 15 * 8 + 5 * 2 * 4) + 6 * 608 * 4 + (384 + 96 * 13 + 194) * 4;
  static std::vector<gpu::Kernel> kernels();
  // One immutable tile directory per tentative tick. All substeps
  // enqueue device work. Collect the final report after publication.
  void solve(gpu::Step &, const core::DeviceGrid &, float dt, float rho);
  // Volume source minus incident flux, in face-speed units, after
  // removing the incompatible mean of every sealed component.
  gpu::Page compatible_rhs() const;
  void measure(gpu::Page prior_status={});
  Report report() const;
  bool complete() const;
  std::shared_ptr<Workspace> retain() const;
};
} // namespace physika::pressure
