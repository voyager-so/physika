// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] FaceField mac;
[[vk::binding(7,0)]] WritableScalars scalars;
[[vk::binding(11,0)]] RWStructuredBuffer<float> density;
[[vk::binding(12,0)]] WritableField<1536> velocity;
[[vk::binding(15,0)]] RWStructuredBuffer<float> fuel;
[[vk::binding(16,0)]] RWStructuredBuffer<float> heat;
[[vk::binding(17,0)]] RWStructuredBuffer<float> flame;
[[vk::binding(18,0)]] RWStructuredBuffer<uint> status;
[[vk::binding(19,0)]] RWStructuredBuffer<uint> occupied;
[[vk::binding(20,0)]] ScalarField alternate;
[[vk::binding(24,0)]] StructuredBuffer<uint> sweep;
[[vk::binding(25,0)]] RWStructuredBuffer<float> mixed;
groupshared uint live;
[shader("compute")]
[numthreads(64,1,1)]
void smoke_publish(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    uint lane=tid.x&63, first=c.base+(tid.x>>6)*512;
    if(lane==0) live=0;
    GroupMemoryBarrierWithGroupSync();
    for(uint i=first+lane;i<first+512;i+=64) {
        int3 x=key(keys,i/512)+local(i);
        float4 q=(sweep[5]&1)!=0?alternate[i]:scalars[i];
        q=finishTransport(c,i,q,mixed);
        scalars[i]=q;
        if(q.x>1e-4 || (c.burn>0 && (q.y>1e-4 || abs((293.+q.z)-293.)*.001>1e-4)))
        {
            // A live cell on an unallocated face needs another transport
            // stencil. Explicit clip planes still use their authored BC.
            uint mask=1;
            int3 cellInTile=local(i);
            for(uint axis=0;axis<3;++axis) {
                int offset=cellInTile[axis]==0 ? -1 : (cellInTile[axis]==7 ? 1 : 0);
                if(offset==0 || (offset<0 ? x[axis]<=boxLow(c)[axis] : x[axis]>=boxHigh(c)[axis])) continue;
                if(locate(x+offset*axisVector(axis))==none) mask=3;
            }
            InterlockedOr(live,mask);
        }
        density[i]=q.x;
        if(c.burn>0) {
            fuel[i]=q.y;
            heat[i]=293.+q.z;
            flame[i]=q.w;
        }
        float3 v=centred(mac,i,x);
        for(uint a=0;a<3;++a) velocity[3*i+a]=v[a];
        // Check every face before committing, including unshared high faces.
        // The next predictor tests transport against its own moving aperture.
        for(uint a=0;a<3;++a) {
            if(!isfinite(mac[faceAt(i,none,a,false)])) requestRefinement(status);
            uint high=owned(i,x,a,1);
            if(high!=none && !isfinite(mac[high])) requestRefinement(status);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) occupied[first/512]=live|status[1+first/512];
}
