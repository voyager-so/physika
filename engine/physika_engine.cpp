// SPDX-License-Identifier: MIT OR Apache-2.0
//   physika_engine SCENE OUTPUT [--threads N]
// stdout: "PROGRESS done total" after each frame, then "DONE {json}". stderr: "ERROR message" on failure (exit 1).
// Motion: int32 frames, int32 bodies, then float32 [frames][bodies][7] (x y z, quaternion x y z w) for every
// ACTIVE body in mode 0 or 2, in scene order, for every frame from the first to the last.
#include "world/world.h"
#include "output/transforms.h"
#include "output/dust.h"
#include <Jolt/Jolt.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <csignal>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <thread>
#ifndef _WIN32
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace physika::fracture { int cut(); }
using namespace physika;
static void require(bool valid, const char *message) {
  if (!valid) throw std::runtime_error(message);
}
using Path = std::filesystem::path;

static uint64_t memory_floor = 0;

static uint64_t address_space_in_use() {
#ifdef __linux__
  // Virtual mappings, not RSS: Jolt reserves large buffers on demand.
  if (auto *statm = std::fopen("/proc/self/statm", "r")) {
    unsigned long long pages = 0;
    int read = std::fscanf(statm, "%llu", &pages);
    std::fclose(statm);
    long page_size = sysconf(_SC_PAGESIZE);
    if (read == 1 && page_size > 0) return pages * page_size;
  }
#endif
  return 0;
}

static uint64_t address_space_limit() {
#ifndef _WIN32
  rlimit limit;
  if (getrlimit(RLIMIT_AS, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY)
    return limit.rlim_cur;
#endif
  return UINT64_MAX;
}

static void memory_error(uint64_t requested = 0) {
  auto limit = address_space_limit();
  auto used = limit == UINT64_MAX ? 0 : address_space_in_use();
  std::fprintf(stderr, "ERROR budget bake.memory %llu Out of memory. ",
               static_cast<unsigned long long>(requested ? requested : memory_floor));
  if (requested && used && requested > limit - std::min(used, limit))
    std::fprintf(stderr, "Raise the process address-space limit above %llu MiB (currently %llu MiB). ",
                 static_cast<unsigned long long>(whole_mib(used + requested)),
                 static_cast<unsigned long long>(limit / MiB));
  else if (requested)
    std::fprintf(stderr, "Could not allocate another %llu MiB. ",
                 static_cast<unsigned long long>(whole_mib(requested)));
  else if (memory_floor)
    std::fprintf(stderr, "The engine needs at least %llu MiB of address space for its buffers. ",
                 static_cast<unsigned long long>(whole_mib(memory_floor)));
  std::fputs("Use fewer bodies or frames, or run with more memory.\n", stderr);
}

class StagedMotion {
  static inline std::atomic<StagedMotion *> active{nullptr};
  OutputStage stage;
  TransformWriter &writer;
  dust::Bake *effects;
  const Path file;
  const uint64_t bytes;

 public:
  StagedMotion(const Path &target, TransformWriter &output, int frames, dust::Bake *density)
      : stage(target, output.size(frames), density ? nullptr : "motion"), writer(output), effects(density),
        file(stage.file("motion")), bytes(output.size(frames)) {}

  void open(int frames, const Path &target) {
    if (effects) effects->open(stage);
    writer.open(file, frames, effects ? std::filesystem::perms::unknown : std::filesystem::status(target).permissions());
    active.store(this);
  }

  ~StagedMotion() {
    active.store(nullptr);
    writer.discard();
  }

  void publish(const Path &path) {
    writer.finish();
    stage.publish(effects ? effects->finish(path) : bytes);
  }

  static void discard_active() noexcept {
    // The engine captures and writes poses on the main thread between Jolt
    // updates, so a failed Jolt job cannot interrupt a pose write.
    if (auto *motion = active.load()) {
      motion->writer.discard();
      if (motion->effects) motion->effects->discard(motion->stage);
      motion->stage.discard_file(motion->file);
    }
  }
};

// Jolt expects its allocator to return valid memory, including in worker jobs
// where unwinding would leave the physics update incomplete.
static void *checked_allocation(void *pointer, size_t bytes) {
  if (pointer) return pointer;
  static std::atomic_flag failing = ATOMIC_FLAG_INIT;
  if (failing.test_and_set()) {
    // Let the first failing worker complete diagnostics and cleanup.
    for (;;) std::this_thread::yield();
  }
  memory_error(bytes);
  StagedMotion::discard_active();
  std::_Exit(1);
}

static void install_allocator() {
  JPH::RegisterDefaultAllocator();
  static const auto allocate = JPH::Allocate;
  static const auto reallocate = JPH::Reallocate;
  static const auto aligned_allocate = JPH::AlignedAllocate;
  JPH::Allocate = [](size_t bytes) { return checked_allocation(allocate(bytes), bytes); };
  JPH::Reallocate = [](void *block, size_t before, size_t bytes) {
    return checked_allocation(reallocate(block, before, bytes), bytes);
  };
  JPH::AlignedAllocate = [](size_t bytes, size_t alignment) {
    return checked_allocation(aligned_allocate(bytes, alignment), bytes);
  };
}

static int run(int argc, Path::value_type **argv) {
#ifdef _WIN32
  if (argc == 3 && Path(argv[1]) == "--check-replacement") {
    check_replacement(argv[2]);
    return 0;
  }
  if (argc == 4 && Path(argv[1]) == "--publish") {
    publish_file(argv[2], argv[3], std::filesystem::file_size(argv[2]));
    return 0;
  }
#endif
  if (argc == 2 && Path(argv[1]) == "--fracture") return fracture::cut();
  require(argc == 3 || (argc == 5 && Path(argv[3]) == "--threads"),
          "usage: physika_engine SCENE OUTPUT [--threads N]");
  int threads = int(std::max(1u, std::thread::hardware_concurrency()));
  if (argc == 5) {
    const auto count = Path(argv[4]).u8string();
    const char *end = count.data() + count.size();
    auto result = std::from_chars(count.data(), end, threads);
    require(result.ec == std::errc() && result.ptr == end && threads > 0 && threads <= 256, "invalid thread count");
  }

  memory_floor = rigid::scratch_bytes;
  // ---- parse
  auto t_parse = std::chrono::steady_clock::now();
  const Path input_path(argv[1]), requested_output(argv[2]);
  require(std::filesystem::is_regular_file(input_path), "scene input must be a regular file");
  auto output_status = std::filesystem::status(requested_output);
  require(!std::filesystem::exists(output_status) || std::filesystem::is_regular_file(output_status),
          "output file must be a regular file");
  std::ifstream fh(input_path, std::ios::binary);  // text mode on Windows stops at 0x1A
  require(fh.is_open(), "cannot open the scene file");
  std::error_code file_error;
  require(!std::filesystem::equivalent(input_path, requested_output, file_error), "output must differ from the scene file");
  Scene scene = read_scene(fh);
  // Host-only data (Blender textures and fluid grids). Batch every dynamic
  // centre in one request so evaluation needs one round trip per field/step.
  scene.sample_host = [](int frame, size_t index, const auto &points) {
    std::cout << "SAMPLE " << frame << ' ' << index << std::setprecision(9);
    for (auto &p : points) std::cout << ' ' << p[0] << ' ' << p[1] << ' ' << p[2];
    require(bool(std::cout << std::endl), "cannot send host field request");
    std::vector<std::array<float, 4>> result(points.size());
    for (auto &row : result)
      for (float &v : row)
        require(bool(std::cin >> v), "invalid host field response");
    return result;
  };
  const unsigned n = unsigned(scene.bodies.size());
  double parse_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_parse).count();
  TransformWriter output(scene);
  std::optional<StagedMotion> stage;
  dust::Bake density(threads);
  auto output_path = requested_output;
  const auto recorded = output.count();
  const int frame_count = scene.settings.f1 - scene.settings.f0 + 1;
  const auto motion_bytes = output.size(frame_count);
  if (!scene.settings.effects()) {
    // Preserve symlinks and place the stage beside the actual output, which
    // may be on a different filesystem from the link.
    while (std::filesystem::is_symlink(std::filesystem::symlink_status(output_path))) {
      auto target = std::filesystem::read_symlink(output_path);
      output_path = target.is_absolute() ? target : output_path.parent_path() / target;
    }
#ifdef _WIN32
    check_replacement(output_path);
#endif
    check_output_space(output_path, motion_bytes, motion_bytes);
  } else {
    require(!std::filesystem::exists(std::filesystem::symlink_status(output_path)), "dust output already exists");
    density.check_range(scene, output, output_path);
  }
  memory_floor += recorded * sizeof(Pose);
  auto limit = address_space_limit();
  if (limit != UINT64_MAX) {
    auto minimum = memory_floor + address_space_in_use();
    if (minimum > limit)
      throw BudgetError("bake.memory", minimum, "Insufficient memory under the process address-space limit. Need at least " +
                               std::to_string(whole_mib(minimum)) + " MiB, limit " +
                               std::to_string(limit / MiB) + " MiB. Raise the limit or use fewer bodies or frames.");
  }
  install_allocator();
  auto t_build = std::chrono::steady_clock::now();
  rigid::Solver solver(std::move(scene), threads);
  double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_build).count();
  const auto &settings = solver.settings();
  stage.emplace(output_path, output, frame_count, settings.effects() ? &density : nullptr);
  stage->open(frame_count, output_path);
  double sim_s = simulate(solver, [&](int f, const Frame &frame) {
    output.write(frame);
    if (settings.effects()) density.capture(solver, f, frame);
    std::printf("PROGRESS %d %d\n", f - settings.f0 + 1, frame_count);
    std::fflush(stdout);
  });
  stage->publish(output_path);
  const auto &stats = solver.stats();
  if (!stats.capped_velocity.ids.empty())
    std::fprintf(stderr, "WARNING A body reached Jolt's linear or angular speed limit\n");
  if (!stats.fast_kinematic.ids.empty())
    std::fprintf(stderr, "WARNING A fast Animated body can miss collisions between substeps\n");
  std::printf(
      "DONE {\"parse_seconds\": %.4f, \"build_seconds\": %.4f, \"sim_seconds\": %.4f, \"bodies\": %u, "
      "\"recorded\": %zu, \"constraints\": %zu, \"broken\": %d, \"threads\": %d, \"steps_per_frame\": %d, "
      "\"frames\": %d, \"slop\": %g, \"surface_recoveries\": %zu",
      parse_s, build_s, sim_s, n, recorded, stats.constraints, stats.broken, threads, settings.substeps,
      frame_count, stats.slop, stats.recoveries);
  std::printf(", \"chips\": %zu", density.chip_count());
  if (!stats.emitted_chips.empty()) {
    std::printf(", \"emitted_chips\": [");
    for (size_t i = 0; i < stats.emitted_chips.size(); ++i)
      std::printf("%s%zu", i ? "," : "", stats.emitted_chips[i]);
    std::printf("]");
  }
  auto sample = [](const char *key, const rigid::Stats::Sample &values) {
    std::printf(", \"%s\": [", key);
    bool first = true;
    for (size_t id : values.ids) {
      std::printf("%s%zu", first ? "" : ",", id);
      first = false;
    }
    std::printf("]");
  };
  sample("outside", stats.outside);
  sample("moving", stats.moving);
  sample("capped", stats.capped_velocity);
  sample("fast", stats.fast_kinematic);
  std::puts("}");
  return 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) {
#else
int main(int argc, char **argv) {
  std::signal(SIGXFSZ, SIG_IGN);  // Let writes return EFBIG and unwind staging.
  // Jolt can terminate on an internal failure. Avoid allocating
  // or touching stdio inside a signal handler.
  for (int signal : {SIGABRT, SIGBUS, SIGFPE, SIGILL, SIGSEGV}) {
    std::signal(signal, [](int) {
      constexpr char message[] = "ERROR Jolt engine encountered an internal failure\n";
      (void)write(STDERR_FILENO, message, sizeof(message) - 1);
      std::_Exit(1);
    });
  }
#endif
  try {
    return run(argc, argv);
  } catch (const std::bad_alloc &) {
    memory_error();
    return 1;
  } catch (const physika::BudgetError &e) {
    std::fprintf(stderr, "ERROR budget %s %llu %s\n", e.code, static_cast<unsigned long long>(e.bytes), e.what());
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "ERROR %s\n", e.what());
    return 1;
  }
}
