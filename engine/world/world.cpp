// SPDX-License-Identifier: MIT OR Apache-2.0
#include "world.h"
#include <chrono>

namespace physika {
double simulate(rigid::Solver &solver, const FrameSink &emit) {
  const auto &settings = solver.settings();
  Frame frame;
  double sim_s = 0;
  solver.capture(settings.f0, frame);
  emit(settings.f0, frame);
  for (int f = settings.f0; f < settings.f1; ++f) {
    auto t0 = std::chrono::steady_clock::now();
    int sample = f - settings.f0;
    solver.begin_frame(sample);
    for (int k = 0; k < settings.substeps; ++k) {
      solver.step(sample, k);
    }
    sim_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    solver.capture(f + 1, frame);
    emit(f + 1, frame);
  }
  return sim_s;
}
}
