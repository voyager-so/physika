// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
[[vk::binding(0,0)]] StructuredBuffer<int> keys;
[[vk::binding(1,0)]] StructuredBuffer<uint2> lookup;
[[vk::binding(2,0)]] StructuredBuffer<int> query;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> result;
[[vk::binding(4,0)]] StructuredBuffer<float> values;
[shader("compute")]
[numthreads(1,1,1)]
void probe_test(uint3 id : SV_DispatchThreadID) {
    uint i = 3 * id.x;
    int3 v = int3(query[i+1], query[i+2], query[i+3]);
    uint row = tile_row(tile_origin(v), keys, lookup, uint(query[0]));
    result[3*id.x] = row;
    result[3*id.x+1] = cell(v);
    result[3*id.x+2] = uint(field_component(v, int3(-8,-8,0), int3(8,8,7),
                                              row, 2, values, 3, 2, 99.0));
}
