// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/sparse.h"
#include <algorithm>
#include "probe_test.cpp"

int main() {
  using namespace physika::core;
  static_assert(fingerprint({8,-8,0}) == fingerprint({-8,8,0}));
  Grid grid({"probe", 1.f, {}, 4});
  grid.resize(4);
  const int32_t origins[] = {-16,-8,0, 8,-8,0, 0,0,0, -8,8,0};
  auto keys = grid.keys.get<int32_t>("keys", 3);
  std::copy_n(origins, 12, keys);
  grid.rebuild();
  auto slots = grid.lookup.count();
  auto raw = grid.lookup.get<uint32_t>("lookup", 2);
  std::vector<Vector<uint32_t, 2>> lookup(slots);
  for (uint32_t i = 0; i < slots; ++i) lookup[i] = {raw[2*i], raw[2*i+1]};
  int32_t query[] = {int32_t(slots-1), -9,-1,7, 8,-8,0, -1,15,7, 7,7,7, 8,7,7,
                     INT32_MIN,INT32_MAX,-1, -8,0,0};
  constexpr uint32_t n = (sizeof(query)/sizeof(*query) - 1)/3;
  float values[3072];
  for (unsigned i = 0; i < 3072; ++i) values[i] = float(i);
  uint32_t out[3*n]{};
  GlobalParams_0 globals{{keys,12}, {lookup.data(),slots}, {query,3*n+1}, {out,3*n}, {values,3072}};
  ComputeVaryingInput range{};
  range.endGroupID = {n,1,1};
  probe_test(&range, nullptr, &globals);
  for (uint32_t i = 0; i < n; ++i) {
    auto v = query + 1 + 3*i;
    Key k{tile_origin(v[0]), tile_origin(v[1]), tile_origin(v[2])};
    auto row = grid.tile_row(k), offset = cell(v[0],v[1],v[2]);
    bool inside = v[0] >= -8 && v[0] <= 8 && v[1] >= -8 && v[1] <= 8 && v[2] >= 0 && v[2] <= 7;
    auto sample = inside && row != absent ? ((row%2)*512 + offset)*3+2 : 99;
    if (out[3*i] != row || out[3*i+1] != offset || out[3*i+2] != sample) return 1;
  }
  for (unsigned axis = 0; axis < 3; ++axis) {
    for (unsigned i = 0; i < 512; ++i) {
      unsigned xyz[] = {i%8,(i/8)%8,i/64};
      if (xyz[axis] != 7) continue;
      auto high = physika::core::positive_face(4,axis,i,absent);
      auto seam = physika::core::positive_face(4,axis,i,5);
      unsigned u = xyz[axis == 0 ? 1 : 0], v = xyz[axis == 2 ? 1 : 2];
      if (high[0] != 4 || high[1] != 1536 + 64*axis + u + 8*v) return 2;
      xyz[axis] = 0;
      if (seam[0] != 5 || seam[1] != axis*512 + cell(xyz[0],xyz[1],xyz[2])) return 3;
    }
  }
  physika::gpu::Limits limits{8192,256,0,8,{64,1,1}};
  GridDecl schema{"fog", .25f, {{{"vel", Type::f32, 3, BOTH},FieldClass::vector}}, 5,
                  std::array<Key,2>{{{-9,-8,-7},{8,9,10}}}};
  auto service = sparse(schema, 9, limits);
  physika::gpu::Views views;
  for (auto &a : service->plan()) {
    auto l = layout(a,limits,2);
    if (a.name == "fog/keys" && a.roles != BOTH) return 4;
    if (a.name == "fog/vel" && (a.stride != 6144 || l.pages != 5 || l.slots != 4)) return 5;
    views.emplace(a.name,physika::gpu::View{physika::gpu::Pages(l.pages),a.capacity,a.stride,l.per_page});
  }
  auto bound = service->bind(views);
  if (bound.clip != schema.clip || bound.h != schema.h || bound.fields.at("vel").pages.size() != 5)
    return 6;
  try { sparse(schema, 1024, limits); }
  catch (const Error &e) { return e.code == "sparse.layout" ? 0 : 7; }
  return 8;
}
