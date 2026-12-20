// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] FaceField coverage;
[[vk::binding(7,0)]] WritableField<1728> aperture;
[[vk::binding(10,0)]] WritableField<1728> wall;
[[vk::binding(13,0)]] ScalarField beforeEmission;
[[vk::binding(17,0)]] RWStructuredBuffer<float> expansionRate;
// Pressure is overwritten by projection. Reuse its page for heater
// increments until emit, so overlapping sources see the same carrier.
[[vk::binding(18,0)]] RWStructuredBuffer<float> heating;
[[vk::binding(19,0)]] RWStructuredBuffer<uint> changed;
[[vk::binding(20,0)]] WritableScalars inlet;
[[vk::binding(24,0)]] RWStructuredBuffer<float> sink;
[shader("compute")]
[numthreads(64,1,1)]
void smoke_boundary(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    // Save parcel temperature before mesh and point sources add ignition heat.
    // Reuse the impulse buffer until emit: extinction, fuel, V/T, V.
    inlet[i]=0;
    if(c.sinks!=0) sink[i]=0;
    if(c.burn>0) heating[i]=0;
    expansionRate[i]=c.burn>0 ? beforeEmission[i].z : 0;
    int3 x=key(keys,i/512)+local(i);
    for(uint a=0;a<3;++a)
        for(uint side=0;side<2;++side) {
            uint f=owned(i,x,a,side);
            if(f==none) continue;
            int coord=x[a]+int(side);
            bool low=coord==boxLow(c)[a] && (c.closed&(1u<<(2*a)))!=0;
            bool high=coord-1==boxHigh(c)[a] && (c.closed&(2u<<(2*a)))!=0;
            float open=(low||high) ? 0 : (c.obstacles!=0 ? 1-coverage[f] : 1);
            // A changed matrix invalidates the tentative solve. Its
            // rows still address the same keys, but it cannot commit.
            if(c.sweep!=0 && open!=aperture[f]) InterlockedOr(changed[0],8);
            if(low||high||c.obstacles==0) wall[f]=0;
            aperture[f]=open;
        }
}
