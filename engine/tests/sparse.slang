// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
[[vk::binding(0,0)]] StructuredBuffer<int> origins;
[[vk::binding(1,0)]] StructuredBuffer<uint2> slots;
[[vk::binding(2,0)]] StructuredBuffer<uint> dimensions;
[[vk::binding(3,0)]] StructuredBuffer<int> queries;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> results;
[shader("compute")]
[numthreads(1,1,1)]
void sparse_check(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    int3 v = int3(queries[3*i], queries[3*i+1], queries[3*i+2]);
    uint row = tile_row(tile_origin(v), origins, slots, dimensions[1]);
    uint offset = cell(v);
    results[8*i] = row;
    results[8*i+1] = offset;
    for (uint a = 0; a < 3; ++a) {
        uint2 face = positive_face(row, a, offset, (i & 1) == 0 ? 17u : 0xffffffffu);
        results[8*i+2+2*a] = face.x;
        results[8*i+3+2*a] = face.y;
    }
}
