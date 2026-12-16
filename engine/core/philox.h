// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <array>
#include <cstdint>

namespace physika::core {
// Philox4x32-10. Each birth gets an independent sequence of four-word blocks.
class Draws {
  uint32_t seed, stream, tick, event, particle, draw = 0;
  std::array<uint32_t, 4> words{};
 public:
  Draws(uint64_t key, uint32_t stream, uint32_t tick, uint32_t event, uint32_t particle)
      : seed(uint32_t(key)), stream(stream ^ uint32_t(key >> 32)), tick(tick), event(event), particle(particle) {}
  uint32_t word() {
    if (!(draw & 3)) {
      uint32_t a = seed, b = stream;
      words = {draw / 4, particle, event, tick};
      for (int i = 0; i < 10; ++i) {
        uint64_t x = 0xd2511f53ULL * words[0], y = 0xcd9e8d57ULL * words[2];
        words = {uint32_t(y >> 32) ^ words[1] ^ a, uint32_t(y),
                 uint32_t(x >> 32) ^ words[3] ^ b, uint32_t(x)};
        a += 0x9e3779b9u;
        b += 0xbb67ae85u;
      }
    }
    return words[draw++ & 3];
  }
  float operator()() { return float(word() >> 8) * 0x1p-24f; }
};
}
