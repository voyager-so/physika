// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "grid.h"
#include "gpu/plan.h"

namespace physika::core {
inline constexpr uint32_t face_slots = 3 * 512 + 3 * 64;
constexpr uint32_t negative_face(uint32_t axis, uint32_t local) { return axis * 512 + local; }
constexpr uint32_t high_face(uint32_t axis, uint32_t u, uint32_t v) {
  return 1536 + axis * 64 + u + 8 * v;
}
struct Directory {
  gpu::View keys, nbrs0, nbrs1, lookup;
  gpu::Page size; // uint2 {active tiles, lookup mask}
};
struct DeviceGrid {
  float h;
  Directory directory;
  gpu::Views fields;
  std::optional<std::array<Key, 2>> clip;
};
struct Candidates {
  gpu::View origins; // unsorted i32x3, duplicates allowed
  gpu::Page count;   // u32
};
class Sparse {
 public:
  virtual ~Sparse() = default;
  virtual gpu::Plan plan() const = 0;
  virtual uint64_t uploads() const = 0; // staging bytes per rebuild
  static gpu::Kernel kernel();
  static void warm(gpu::Device &device) { device.warm(kernel()); }
  virtual DeviceGrid bind(const gpu::Views &) const = 0;
  virtual void rebuild(gpu::Step &, const Candidates &, const Directory &out,
                       gpu::Page required_tiles) const = 0;
};
std::unique_ptr<Sparse> sparse(const GridDecl &, uint32_t candidate_capacity, const gpu::Limits &);

// {tile row, slot} keeps page addressing independent of tile stride.
constexpr std::array<uint32_t, 2> positive_face(uint32_t row, uint32_t axis, uint32_t local,
                                                uint32_t neighbour) {
  const auto stride = 1u << (3 * axis);
  if ((local & (7 * stride)) != 7 * stride)
    return {row, negative_face(axis, local + stride)};
  if (neighbour != absent)
    return {neighbour, negative_face(axis, local - 7 * stride)};
  return {row, high_face(axis, (local >> (axis == 0 ? 3 : 0)) & 7,
                         (local >> (axis == 2 ? 3 : 6)) & 7)};
}
} // namespace physika::core
