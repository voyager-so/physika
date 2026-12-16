// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/dust/cloud.h"
#include "transforms.h"
#include "solvers/rigid/solver.h"
#include <cstdint>
#include <filesystem>
#include <set>

namespace physika::dust {
// Stream each completed frame privately. Publish only after the final
// occupancy and free-space checks, with no replay of the rigid solve or cloud.
class Bake {
  std::filesystem::path tile_path, chip_path;
  OutputFile tiles, chips;
  std::vector<Cloud> clouds;
  int threads;
  uint64_t disk = 0, tile_bytes = 0, motion_bytes = 0;

  uint64_t chip_bytes = 0;

 public:
  size_t chip_count() const { return chip_bytes / sizeof(rigid::ChipSample); }
  explicit Bake(int workers) : threads(workers) {}
  void check_range(const Scene &scene, const TransformWriter &motion, const std::filesystem::path &path) {
    int frames = scene.settings.f1 - scene.settings.f0 + 1;
    // Blender also stages a rigid cache with slots for passive bodies.
    motion_bytes = motion.size(frames);
    disk = motion_bytes + frames * (28*scene.bodies.size() + 4096);
    const uint64_t volume = scene.settings.dust.size() * uint64_t(frames) * (65536 + 8);
    const auto minimum = disk + volume;
    if (minimum > 16*1024*MiB)
      throw BudgetError("bake.disk", minimum, "dust cache estimate exceeds 16 GiB, reduce body count or frame count");
    check_output_space(path, minimum + 64*MiB, motion.size(frames));
  }

  void open(const OutputStage &stage) {
    tile_path = stage.file("tiles");
    chip_path = stage.file("chips");
    tiles.open(tile_path, 0);
  }

  void discard(OutputStage &stage) noexcept {
    tiles.discard();
    chips.discard();
    stage.discard_file(tile_path);
    stage.discard_file(chip_path);
  }

  void capture(rigid::Solver &solver, int frame, const Frame &poses) {
    const auto &settings = solver.settings();
    auto events = solver.take_dust();
    auto written = 8 + uint64_t(frame-settings.f0+1)*28*poses.size() + tile_bytes + chip_bytes;
    Budget budget{0};
    for (size_t i = 0; i < settings.dust.size(); ++i) {
      budget.record = i;
      budget.add(sizeof(Cloud) + 65536 + (clouds.empty() ? 0 : clouds[i].allocated()));
    }
    if (!settings.dust.empty()) {
      solver.solids().update(poses, solver.animated(), frame == settings.f0);
      clouds.resize(settings.dust.size());
    }
    auto reserve = [&](uint64_t pending) {
      if (disk > 16*1024*MiB)
        throw BudgetError("bake.disk", disk, "combined cache estimate exceeds 16 GiB, reduce debris amount or frame count or increase voxel width");
      check_output_space(tile_path, disk - written + 64*MiB, std::max({motion_bytes, tile_bytes, chip_bytes + pending}));
    };
    static_assert(sizeof(rigid::ChipSample) == 48);
    auto bytes = solver.chip_count()*sizeof(rigid::ChipSample);
    disk += bytes;
    if (bytes || clouds.empty()) reserve(bytes);
    if (bytes) {
      std::vector<rigid::ChipSample> samples;
      solver.chips(frame, samples);
      if (!chip_bytes) chips.open(chip_path, bytes);
      chips.write(samples.data(), bytes);
      chip_bytes += bytes;
    }
    written += bytes;
    for (size_t i = 0; i < clouds.size(); ++i) {
      const auto &d = settings.dust[i];
      std::vector<Event> selected;
      for (auto &event : events)
        if (d.matches(event.a, event.b)) selected.push_back(event);
      budget.record = i;
      Tree tree(budget);
      auto grid = clouds[i].frame(settings, d, std::move(selected), solver.solids(), threads, tree);
      uint64_t count = grid.size(), size = 8 + 2060*count;
      disk += size + tree.bytes;
      tile_bytes += size;
      reserve(0);
      written += size;
      tiles.write(&count, sizeof(count));
      for (auto &[origin, values] : grid) {
        tiles.write(origin.data(), 3 * sizeof(int));
        tiles.write(values.data(), 512 * sizeof(float));
      }
    }
  }

  uint64_t finish(const std::filesystem::path &path) {
    tiles.finish();
    if (chip_bytes) chips.finish();
    // Staged files already occupy space on the destination filesystem.
    check_output_space(path, disk - motion_bytes - tile_bytes - chip_bytes + 64*MiB,
                       std::max({motion_bytes, tile_bytes, chip_bytes}));
    return disk;
  }
};
}
