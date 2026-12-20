// SPDX-License-Identifier: MIT OR Apache-2.0
#include "solvers/pressure/solve.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
using namespace physika;
using namespace gpu;
using namespace core;
using Field = std::vector<float>;
static_assert(physika::pressure::Solver::tile_limit(128ull << 20) == 16384);
static_assert(physika::pressure::Solver::tile_limit(256ull << 20) == 32768);
static_assert(physika::pressure::Solver::tile_limit(512ull << 20) >= 58254);

int main(int argc, char **argv) try {
  auto device = gpu::open();
  if (device->limits().bindings < pressure::Solver::bindings_count)
    return 77;
  device->warm_group(pressure::Solver::kernels());
  std::vector<Key> keys{{-8, 0, 0}, {0, 0, 0}};
  Field aperture(3456), rhs(1024), wall(3456), mac(3456);
  bool scale = argc == 2 && std::string(argv[1]) == "--scale";
  // A 6 x 2 x 4 tile box exercises packed seams and a shared level
  // with more than 128 rows. Check the projected field independently.
  bool box = argc == 2 && std::string(argv[1]) == "--box";
  int nx = box ? 6 : 39, ny = box ? 2 : 39;
  if (scale || box) {
    unsigned count = box ? 48 : 58254;
    keys.clear();
    for (int i = 0; i < int(count); ++i)
      keys.push_back({8 * (i % nx), 8 * (i / nx % ny), 8 * (i / (nx * ny))});
    aperture.assign(count * 1728, 1);
    wall.resize(aperture.size());
    mac.resize(aperture.size());
    rhs.resize(count * 512);
    for (unsigned i = 0; i < rhs.size(); ++i)
      rhs[i] = float(int((i * 2654435761u) >> 24) - 128) / 128;
  } else if (argc > 1) {
    std::ifstream f(argv[1], std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    uint32_t n;
    f.read((char *)&n, 4);
    keys.resize(n);
    aperture.resize(n * 1728);
    rhs.resize(n * 512);
    wall.resize(aperture.size());
    mac.resize(aperture.size());
    f.read((char *)keys.data(), n * 12);
    f.read((char *)aperture.data(), n * 6912);
    f.read((char *)rhs.data(), n * 2048);
    for (auto &a : aperture)
      a = 1 - a;
    for (auto &v : rhs)
      v = -v;
  } else {
    // One sealed 16x8x8 room. Normal flow crosses only the first half of
    // the seam. Deliberately poison the unused positive face.
    for (int t = 0; t < 2; ++t)
      for (int k = 0; k < 512; ++k) {
        auto i = t * 1728 + k;
        aperture[i] = (k % 8) ? 1.f : (t && k < 256 ? .25f : 0.f);
        aperture[i + 512] = k / 8 % 8 ? 1.f : 0.f;
        aperture[i + 1024] = k / 64 ? 1.f : 0.f;
        if (t && !(k % 8)) {
          wall[i] = k < 256 ? .25f : 0;
          mac[i] = 2;
        }
        rhs[t * 512 + k] = .125f;
      }
    mac[1536] = 100;
  }
  Views views;
  std::vector<std::unique_ptr<Buffer>> storage;
  auto put = [&](std::string name, const void *data, uint32_t n,
                 uint32_t stride) {
    size_t bytes = size_t(n) * stride;
    auto buffer = device->allocate({bytes, Memory::upload});
    std::memcpy(buffer->mapped(), data, bytes);
    views[name] = {{buffer->view()}, n, stride, n, {buffer->mapped()}};
    // Match smoke's 256 MiB MAC bindings. Keep the tiny moving seam
    // exactly on a page boundary too.
    if (stride == 6912) {
      auto &v = views.at(name);
      v.per_page = argc == 1 ? 1u : (256u << 20) / stride;
      v.pages.clear();
      for (uint32_t first = 0; first < n; first += v.per_page) {
        auto page = buffer->view();
        page.offset += size_t(first) * stride;
        page.bytes = size_t(std::min(n - first, v.per_page)) * stride;
        v.pages.push_back(page);
      }
    }
    storage.push_back(std::move(buffer));
  };
  uint32_t n = uint32_t(keys.size());
  put("keys", keys.data(), n, 12);
  put("mac", mac.data(), n, 6912);
  put("wall", wall.data(), n, 6912);
  put("aperture", aperture.data(), n, 6912);
  put("expansion", rhs.data(), n, 2048);
  put("pressure", rhs.data(), n, 2048);
  if (scale) {
    Field().swap(aperture);
    Field().swap(wall);
  }
  DeviceGrid grid{};
  grid.h = 1;
  grid.directory.keys = views.at("keys");
  grid.fields = views;
  Chunks chunks;
  Step step{views, views, chunks, [](const View &view, ByteView bytes) {
              std::memcpy(view.mapped[0], bytes.data, bytes.size);
            }};
  Value ready = 0;
  pressure::Solver solver{*device};
  auto flush = [&] {
    ready = device->executor().run(chunks, ready, 0, {}).signal;
    device->wait(ready);
    uint64_t ns = 0;
    for (auto &t : device->executor().collect())
      ns += t.nanoseconds;
    if (argc > 1)
      std::cout << "GPU batch ms " << ns * 1e-6 << std::endl;
    chunks.clear();
  };
  auto project = [&] {
    solver.solve(step, grid, 1.f / 24, 1.2f);
    solver.measure();
    flush();
  };
  Field previous(scale ? 0 : mac.size());
  Field replay[2] = {previous, previous};
  for (int pass = 0; pass < (scale ? 2 : 4); ++pass) {
    if (pass == 2)
      solver.cache.reset();
    auto u = static_cast<float *>(views.at("mac").mapped[0]);
    std::memcpy(u, mac.data(), mac.size() * 4);
    if (argc == 1) {
      // A moving fractional seam changes conductance without changing
      // connectivity.
      for (unsigned k = 0; k < 256; k += 8) {
        aperture[1728 + k] = (pass % 2) ? .5f : .25f;
        static_cast<float *>(views.at("aperture").mapped[0])[1728 + k] =
            aperture[1728 + k];
      }
    }
    auto start = std::chrono::steady_clock::now();
    project();
    auto time = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    auto report = solver.report();
    std::cout << device->limits().device << " pressure ms " << time
              << " relative L2 " << report.relative_l2 << " discarded "
              << report.discarded_divergence << std::endl;
    if (!(report.relative_l2 < 1e-4))
      return 1;
    if (!pass && (argc == 1 || box)) {
      // A truncated solve must not publish just because the command
      // list ended. Keep its result out of the subsequent replay.
      Field saved(u,u+mac.size());
      std::memcpy(u,mac.data(),mac.size()*4);
      pressure::Solver shortSolve{*device};
      shortSolve.budget=1;
      shortSolve.solve(step,grid,1.f/24,1.2f);
      shortSolve.measure();
      flush();
      if (shortSolve.report().relative_l2>1e-4 && shortSolve.complete()) return 1;
      std::memcpy(u,saved.data(),saved.size()*4);
      // A fresh tick can reuse the hierarchy but must cold-start PCG.
      Field cold(u, u + mac.size());
      std::memcpy(u, mac.data(), mac.size() * 4);
      pressure::Solver fresh{*device};
      fresh.workspace = solver.retain();
      fresh.solve(step, grid, 1.f / 24, 1.2f);
      fresh.measure();
      for (auto &chunk : chunks)
        if (chunk.kind == "pressure.graph")
          return 1;
      flush();
      if (!fresh.complete() || fresh.report().rebuilt ||
          std::memcmp(cold.data(), u, mac.size() * 4))
        return 1;
    }
    if (scale || box) {
      double err = 0, norm = 0;
      for (uint32_t t = 0; t < n; ++t) {
        uint32_t next[] = {(t + 1) % nx == 0 ? absent : t + 1,
                           (t / nx + 1) % ny == 0 ? absent : t + nx, t + nx * ny};
        for (uint32_t k = 0; k < 512; ++k) {
          double source = rhs[512 * t + k], residual = source;
          for (uint32_t axis = 0; axis < 3; ++axis) {
            auto hi =
                positive_face(t, axis, k, next[axis] < n ? next[axis] : absent);
            residual += double(u[t * 1728 + negative_face(axis, k)]) -
                        u[hi[0] * 1728 + hi[1]];
          }
          err += residual * residual;
          norm += source * source;
        }
      }
      std::cout << "MAC relative L2 " << std::sqrt(err / norm) << std::endl;
      if (!(err < norm * 1e-8))
        return 6;
    }
    if (pass >= 2 && std::memcmp(replay[pass % 2].data(), u, mac.size() * 4))
      return 2;
    if (!scale)
      std::memcpy(replay[pass % 2].data(), u, mac.size() * 4);
    if (argc == 1) {
      if (report.discarded_divergence != .125 || u[1536] != 0)
        return 3;
      double err = 0;
      for (int t = 0; t < 2; ++t)
        for (int k = 0; k < 512; ++k) {
          double div = 0;
          for (unsigned a = 0; a < 3; ++a) {
            auto hi = positive_face(t, a, k, !t && !a ? 1 : absent);
            auto flux = [&](unsigned f) {
              return aperture[f] * u[f] + (1 - aperture[f]) * wall[f];
            };
            div += flux(hi[0] * 1728 + hi[1]) -
                   flux(t * 1728 + negative_face(a, k));
          }
          err += div * div;
        }
      std::cout << "seam L2 " << std::sqrt(err) << std::endl;
      if (!(std::sqrt(err) < 1e-4 * 8 * .6875))
        return 4;
    }
  }
  if (argc == 1) {
    auto field = [&](const char *name) {
      return static_cast<float *>(views.at(name).mapped[0]);
    };
    // One internal cut leaves alternate routes inside the first octet.
    // The remaining three cuts together split it, even though the room
    // stays connected through adjacent octets.
    auto cut = field("aperture");
    cut[1] = 0;
    std::copy(mac.begin(), mac.end(), field("mac"));
    project();
    if (solver.report().rebuilt || !(solver.report().relative_l2 < 1e-4))
      return 6;
    cut[9] = cut[65] = cut[73] = 0;
    std::copy(mac.begin(), mac.end(), field("mac"));
    project();
    std::cout << "split " << (solver.report().rebuilt) << " relative L2 "
              << solver.report().relative_l2 << std::endl;
    if (!solver.report().rebuilt || !(solver.report().relative_l2 < 1e-4))
      return 7;
    std::fill_n(field("aperture"), 3456, 1.f);
    std::fill_n(field("expansion"), 1024, 0.f);
    solver.ambient = {2, -3, 1};
    auto u = field("mac");
    for (unsigned i = 0; i < 3456; ++i) {
      auto k = i % 1728;
      u[i] = solver.ambient[k < 1536 ? k / 512 : (k - 1536) / 64];
    }
    std::fill_n(u + 1536, 64, 0.f);
    previous.assign(u, u + 3456);
    project();
    if (solver.report().relative_l2 != 0 ||
        !std::equal(previous.begin(), previous.end(), u))
      return 5;
  }
  return 0;
} catch (const Error &e) {
  std::cerr << e.what() << std::endl;
  return e.code == "gpu.absent" ? 77 : 1;
}
