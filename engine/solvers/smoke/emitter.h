// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
namespace physika::smoke {
// Packed SI sample shared by mesh voxelisation, particles and burning pieces.
// Weight normalises the compact spatial kernel on the voxel lattice.
struct EmitterSample {
  float p[3], radius, velocity[3], begin, end;
  float density, fuel, temperature, flame, mask, mode, weight;
};
static_assert(sizeof(EmitterSample) == 64);
} // namespace physika::smoke
