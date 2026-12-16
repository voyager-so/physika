// SPDX-License-Identifier: MIT OR Apache-2.0
#include "physika.h"
#include "world/world.h"
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {
struct Cancelled {};
}

extern "C" int physika_bake_v1(const char *scene, size_t length, int threads, physika_sink sink,
                                void *context, char *error, size_t capacity) {
  auto fail = [&](const char *message) {
    if (error && capacity) std::snprintf(error, capacity, "%s", message);
    return 1;
  };
  if (error && capacity) *error = 0;
  if (!scene || !sink || threads < 1 || threads > 256) return fail("invalid bake arguments");
  try {
    std::istringstream input(std::string(scene, length));
    input.imbue(std::locale::classic());
    auto parsed = physika::read_scene(input);
    parsed.sample_host = [](int, size_t, const auto &) -> std::vector<std::array<float, 4>> {
      throw std::runtime_error("host sampling requires an external sampler");
    };
    physika::rigid::Solver solver(std::move(parsed), threads);
    std::vector<physika_pose> poses;
    physika::simulate(solver, [&](int frame, const physika::Frame &samples) {
      poses.resize(samples.size());
      for (size_t i = 0; i < samples.size(); ++i) {
        poses[i].body = samples[i].body;
        const auto &v = samples[i].transform;
        std::copy(v.begin(), v.end(), poses[i].transform);
      }
      if (sink(context, frame, poses.data(), poses.size())) throw Cancelled{};
    });
    return 0;
  } catch (const Cancelled &) {
    return 2;
  } catch (const std::exception &e) {
    return fail(e.what());
  } catch (...) {
    return fail("unknown simulation error");
  }
}
