// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] RWStructuredBuffer<float> positions;
[[vk::binding(5,0)]] RWStructuredBuffer<float> masks;
[[vk::binding(6,0)]] RWStructuredBuffer<uint> highSides;
[shader("compute")]
[numthreads(64,1,1)]
void smoke_centres(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=c.base+tid.x, row=i/512;
    int3 origin=key(keys,row);
    float3 p=float3(origin+local(i))*c.h;
    for(uint a=0;a<3;++a) positions[3*i+a]=p[a];
    masks[i]=insideBox(c,origin+local(i)) ? 1 : 0;
    if(i%512==0) {
        uint sides=0;
        for(uint a=0;a<3;++a) if(locate(origin+8*axisVector(a))==none) sides|=1u<<a;
        highSides[row]=sides;
    }
}
