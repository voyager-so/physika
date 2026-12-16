// SPDX-License-Identifier: MIT OR Apache-2.0
#include "intent.h"
#include <algorithm>
#include <cmath>
#include <tuple>

namespace physika::core {
namespace {
TableDecl fields(const GridDecl &g) {
  if (!(g.h > 0 && std::isfinite(g.h)))
    throw Error("core.grid", "Invalid voxel size", "Use a positive finite size", g.name);
  for (int i = 0; g.clip && i < 3; ++i)
    if ((*g.clip)[0][i] > (*g.clip)[1][i])
      throw Error("core.grid", "Inverted clip", "Check clip bounds", g.name);
  TableDecl d{g.name, {}};
  for (auto &f : g.fields) {
    auto &c = f.column;
    if (c.name == "keys" || c.name == "lookup" || c.name == "nbrs0" || c.name == "nbrs1" ||
        c.type != Type::f32 || c.lanes != (f.kind == FieldClass::vector ? 3 : 1) ||
        f.kind < FieldClass::fog || f.kind > FieldClass::vector ||
        !std::all_of(f.background.begin(), f.background.end(), [](float x){ return std::isfinite(x); }))
      throw Error("core.grid", "Invalid field", "Check field name, class, type and background", c.name);
    d.columns.push_back(c);
  }
  return d;
}

uint32_t slots(uint32_t n) {
  if (n > UINT32_MAX / 512)
    throw Error("core.capacity", "Too many voxels", "Reduce tile count");
  uint32_t m = 1;
  while (m < 2*n) m *= 2;
  return m;
}

Key read_key(const int32_t *p) { return {p[0], p[1], p[2]}; }
auto order(Key k) { return std::make_tuple(k[2], k[1], k[0]); }
}

Grid::Grid(GridDecl g)
    : schema(std::move(g)), keys({schema.name, {{"keys", Type::i32, 3, PUBLISHED, ""}}}),
      neighbours({schema.name, {{"nbrs0", Type::u32, 3, PUBLISHED, ""},
                                {"nbrs1", Type::u32, 3, PUBLISHED, ""}}}),
      lookup({schema.name, {{"lookup", Type::u32, 2, PUBLISHED, ""}}}), values(fields(schema)) {
  reserve(schema.capacity);
  rebuild();
}

void Grid::reserve(uint32_t n) {
  lookup.reserve(slots(n));
  neighbours.reserve(n);
  values.reserve(n * 512);
  keys.reserve(n);
  schema.capacity = keys.capacity();
}

void Grid::resize(uint32_t n) {
  keys.resize(n);
  values.resize(n * 512);
  neighbours.resize(n);
  lookup.resize(0);
}

uint32_t Grid::tile_row(Key k) const {
  if (!lookup.count()) return absent;
  auto *p = keys.get<int32_t>("keys", 3);
  auto *l = lookup.get<uint32_t>("lookup", 2);
  uint32_t mask = lookup.count()-1, h = fingerprint(k);
  for (uint32_t i = h & mask;; i = (i+1) & mask) {
    auto r = l[2*i+1];
    if (r == absent || (l[2*i] == h && read_key(p+3*r) == k)) return r;
  }
}

void Grid::rebuild() {
  lookup.resize(slots(keys.count()));
  auto *l = lookup.get<uint32_t>("lookup", 2);
  auto *p = keys.get<int32_t>("keys", 3);
  for (uint32_t i = 0; i < lookup.count(); ++i) {
    l[2*i] = 0;
    l[2*i+1] = absent;
  }
  auto mask = lookup.count()-1;
  for (uint32_t r = 0; r < keys.count(); ++r) {
    Key k = read_key(p+3*r);
    if (cell(k[0],k[1],k[2]) || (r && order(k) <= order(read_key(p+3*r-3))))
      throw Error("core.keys", "Invalid tile origins", "Align to 8 and sort unique keys by z,y,x", schema.name);
    uint32_t h = fingerprint(k), i = h & mask;
    while (l[2*i+1] != absent) i = (i+1) & mask;
    l[2*i] = h;
    l[2*i+1] = r;
  }
  uint32_t *nbr[] = {neighbours.get<uint32_t>("nbrs0",3), neighbours.get<uint32_t>("nbrs1",3)};
  for (uint32_t r = 0; r < keys.count(); ++r)
    for (int face = 0; face < 6; ++face) {
      Key k = read_key(p+3*r);
      int64_t x = int64_t(k[face/2]) + (face%2 ? 8 : -8);
      auto &row = nbr[face/3][3*r + face%3];
      row = absent;
      if (x >= INT32_MIN && x <= INT32_MAX) {
        k[face/2] = int32_t(x);
        row = tile_row(k);
      }
    }
}
} // namespace physika::core
