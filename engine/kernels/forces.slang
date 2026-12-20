// SPDX-License-Identifier: MIT OR Apache-2.0
// One thread per receiver. All offsets and strides below are in 32-bit words.
[[vk::binding(0,0)]] StructuredBuffer<uint> params;
[[vk::binding(1,0)]] StructuredBuffer<uint> records;
[[vk::binding(2,0)]] StructuredBuffer<uint> payload;
[[vk::binding(3,0)]] StructuredBuffer<uint> ids;
[[vk::binding(4,0)]] StructuredBuffer<float> positions;
[[vk::binding(5,0)]] StructuredBuffer<float> velocities;
[[vk::binding(6,0)]] StructuredBuffer<float> samples;
[[vk::binding(7,0)]] RWStructuredBuffer<float> result;

#define PARTICLE_RECEIVERS
#include "field_eval.slang"

[shader("compute")]
[numthreads(64,1,1)]
void force_eval(uint3 tid : SV_DispatchThreadID) {
    uint i=tid.x+params[2], count=params[0];
    if (i>=count) return;
    uint off=i*3;
    float3 p=float3(positions[off],positions[off+1],positions[off+2]);
    float3 v=float3(velocities[off],velocities[off+1],velocities[off+2]);
    // Rigid batches may need a host round trip between fields. A query
    // emits a projected point per contributing source in receiver order.
    uint mode=params[3];
    float3 total=0;
    if (mode>=2) total=float3(result[off],result[off+1],result[off+2]);
    total=evaluateFields(params[1],p,v,total,mode,i,count,0);
    if (mode==1) return;
    result[off]=total.x; result[off+1]=total.y; result[off+2]=total.z;
}
