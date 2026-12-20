// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "table.h"
#include <array>
#include <optional>

namespace physika::core {
using Key = std::array<int32_t, 3>;
using Vec3 = std::array<float, 3>;
inline constexpr uint32_t absent = UINT32_MAX;
constexpr int32_t tile_origin(int32_t i) { return i - int32_t(uint32_t(i) & 7); }
constexpr uint32_t cell(int32_t x, int32_t y, int32_t z) {
  return (uint32_t(x) & 7) + 8 * (uint32_t(y) & 7) + 64 * (uint32_t(z) & 7);
}
constexpr uint32_t fingerprint(Key k) {
  return (uint32_t(k[0] / 8) * 73856093u) ^ (uint32_t(k[1] / 8) * 19349663u)
       ^ (uint32_t(k[2] / 8) * 83492791u);
}
enum class FieldClass { fog, level_set, vector };
struct FieldDecl {
  ColumnDecl column;
  FieldClass kind;
  Vec3 background{};
};
struct GridDecl {
  std::string name;
  float h;
  std::vector<FieldDecl> fields;
  uint32_t capacity = 0; // tiles
  std::optional<std::array<Key, 2>> clip;
  uint32_t initial = UINT32_MAX; // host reservation, capped by capacity
};
struct Grid {
  explicit Grid(GridDecl);
  GridDecl schema;
  Table keys, neighbours, lookup, values; // values.count() == keys.count()*512
  void reserve(uint32_t tiles);
  void resize(uint32_t tiles);
  void rebuild(); // validate sorted keys and rebuild neighbours and lookup
  uint32_t tile_row(Key origin) const;
};
using Grids = std::map<std::string, Grid, std::less<>>;
} // namespace physika::core
