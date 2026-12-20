// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <cstdint>

namespace physika::smoke {
struct Params {
  float drag;
  uint32_t base, items, sources;
  float h, dt, time, turbulence;
  float up[3], settling, lifetime, begin, end;
  uint32_t capacity;
  uint32_t first_source;
  float burn, heat, cooling, soot, wind[3];
  float ignition, swirlSize, disturbance, shredding, sharpening, vorticity;
  float gravity[3], drift[3], premix;
  int32_t low[3], high[3];
  uint32_t closed;
  float buoyancy, heatLift, decay, fade, burnLimit, flameCurl, heatDecay;
  uint32_t sweep, obstacles;
  float premixed, heatRate, heatRateKs, outletSigma, mixingRate;
  uint32_t fieldCount, colored;
  float sootColor[3];
  uint32_t sinks;
  float flameLow;
};
struct Source {
  float p[3], area, v[3], birth, kick, end, incident[3], scale=1;
};
static_assert(sizeof(Params) == 260 && sizeof(Source) == 56);
}
