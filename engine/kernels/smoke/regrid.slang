// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] StructuredBuffer<int> oldKeys;
[[vk::binding(5,0)]] StructuredBuffer<uint2> oldLookup;
[[vk::binding(6,0)]] StructuredBuffer<uint> oldSize;
[[vk::binding(7,0)]] StructuredBuffer<float> oldDensity;
[[vk::binding(8,0)]] StructuredBuffer<float> oldFuel;
[[vk::binding(9,0)]] StructuredBuffer<float> oldHeat;
[[vk::binding(10,0)]] FaceField oldMac;
[[vk::binding(13,0)]] WritableScalars scalars;
[[vk::binding(17,0)]] WritableField<1728> mac;

uint previous(int3 x) {
    uint r=tile_row(tile_origin(x),oldKeys,oldLookup,oldSize[1]);
    return r==none ? none : 512*r+cell(x);
}
[[vk::binding(20,0)]] StructuredBuffer<float> oldMixed;
[[vk::binding(21,0)]] RWStructuredBuffer<float> mixed;
[[vk::binding(22,0)]] StructuredBuffer<float> oldColor;
[[vk::binding(23,0)]] RWStructuredBuffer<float> color;
[shader("compute")]
[numthreads(64,1,1)]
void smoke_regrid(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    uint row=i/512;
    int3 origin=key(keys,row);
    int3 x=origin+local(i);
    // Sorted tile runs often keep their row. Check the actual key because
    // a growing edge can displace an entire suffix without changing count.
    uint j=none;
    if(row<oldSize[0]) {
        if(all(key(oldKeys,row)==origin)) j=i;
    }
    if(j==none) j=previous(x);
    float4 q=0;
    if(j!=none) {
        q.x=oldDensity[j];
        if(c.burn>0) q.yz=float2(oldFuel[j],oldHeat[j]-293.);
    }
    if(c.premixed>0) mixed[i]=j==none ? 0 : oldMixed[j];
    if(c.colored!=0)
        for(uint k=0;k<3;++k) color[3*i+k]=j==none ? 0 : oldColor[3*j+k];
    scalars[i]=q;
    for(uint a=0;a<3;++a) {
        int3 e=axisVector(a);
        for(uint side=0;side<2;++side) {
            if(side!=0 && local(i)[a]!=7) continue;
            uint slot=faceAt(i,none,a,side!=0);
            int3 y=x+int(side)*e;
            // The low face belongs to this cell. Only a tile seam can
            // require another lookup when the old owner disappeared.
            uint right=side==0 ? j : previous(y);
            uint left=side==0 ? none : j;
            if(side==0 && j==none && local(i)[a]==0) left=previous(y-e);
            // Newly uncovered gas enters with the authored ambient wind.
            float u=float3(c.windX,c.windY,c.windZ)[a];
            if(right!=none) u=oldMac[faceAt(right,none,a,false)];
            else if(left!=none) u=oldMac[faceAt(left,none,a,true)];
            mac[slot]=(side!=0 && locate(y)!=none) ? 0 : u;
        }
    }
}
