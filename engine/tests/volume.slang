// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
// Renderer-side probe. Sample the live volume through its published hash
// directory. Only a peak per leaf crosses back to the test process.
[[vk::binding(0,0)]] StructuredBuffer<int> origins;
[[vk::binding(1,0)]] StructuredBuffer<uint2> slots;
[[vk::binding(2,0)]] StructuredBuffer<float> density;
[[vk::binding(3,0)]] StructuredBuffer<uint> mask;
[[vk::binding(4,0)]] RWStructuredBuffer<float> peaks;
[shader("compute")]
[numthreads(1,1,1)]
void sample_volume(uint3 tid : SV_DispatchThreadID) {
    uint i=tid.x;
    int3 key=int3(origins[3*i],origins[3*i+1],origins[3*i+2]);
    uint row=tile_row(key,origins,slots,mask[0]);
    if(row!=i) { peaks[i]=-1; return; }
    float peak=0;
    for(uint j=0;j<512;++j) peak=max(peak,density[row*512+j]);
    peaks[i]=peak;
}
