// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "world/module.h"
#include <set>
#include "solvers/debris/trail.h"
namespace physika::smoke {
float mixing_rate(float speed, float length, float burn, float heat);

// 1.2 kg/m³ air at a nominal 15:1 air/fuel mass ratio.
inline constexpr float premix = 1.2f / 15.f;
void extend_plume(std::vector<core::Key>& seeds, const int32_t low[3], const int32_t high[3]);
void warm_kernels(gpu::Device&, bool surfaces);
// Three complete MAC pages in the correction kernel.
// Smaller bindings fit a single page because pressure limits those
// devices to 16,384 tiles (128 MiB for the widest scalar pack).
inline constexpr uint32_t page_bytes = 256u << 20;
inline constexpr uint32_t max_tiles = 3 * (page_bytes / (core::face_slots * 4));
struct Receiver {
  core::Id id;
  core::Vec3 impulse, moment;
  float hot, remaining;
  double closing, magnitude;
};
struct Feedback {
  // Resolved authored outlets. Rigid advances a separate wave from each
  // launch position and checkpoints its unspent directions.
  std::set<core::Id> outlets;
  double start = 0;
  float strength = 0, speed = 0;
  std::vector<Receiver> state[2];
  std::function<core::Vec3(core::Id)> local_center;
  std::shared_ptr<const std::vector<debris::Trail>> trails;
};
std::unique_ptr<world::Module> create(core::Record, std::string grid, uint32_t tiles,
                                      std::shared_ptr<Feedback> = std::make_shared<Feedback>());
}
