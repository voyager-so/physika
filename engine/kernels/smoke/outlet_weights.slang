// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] FaceField openFace;
[[vk::binding(7,0)]] RWStructuredBuffer<float> source;
#include "outlet.slang"

// The float immediately above 2147483520 is outside signed int range.
int cellBound(float v) {
    if(v>=2147483648.) return 2147483647;
    if(v<=-2147483648.) return -2147483647-1;
    return int(v);
}

// One group per moving inlet. Renormalize only the portion covered by
// solids. Mass outside the shot must still leave through the open clip.
groupshared float2 sums[64];
[shader("compute")]
[numthreads(64,1,1)]
void smoke_outlet_weights(uint3 group:SV_GroupID, uint lane:SV_GroupIndex) {
    Params c=parameters[0];
    uint u=(c.first_source+c.base/64+group.x)*14;
    float begin=source[u+7], end=source[u+9];
    float l=max(c.begin,begin), r=min(c.end,end);
    if(end>0 ? r<=l : begin<c.begin) return;
    float3 origin=float3(source[u],source[u+1],source[u+2]);
    float3 incident=float3(source[u+10],source[u+11],source[u+12]);
    float3 motion=0;
    if(end>0) motion=float3(source[u+4],source[u+5],source[u+6])*((.5*(l+r)-begin)/(end-begin));
    float3 centre=(origin+motion)/c.h;
    float sigma=c.burn>0 ? c.outletSigma : 1.;
    float radius=c.burn>0 ? max(4.,6*sigma) : 4.;
    // Match the host support margin for cells that round to the same
    // world position. Allow another ulp for forming the bounds in FP32.
    // Clip in integers so even a one-cell sliver survives at large origins.
    float3 pad=radius+(4.*1.1920928955078125e-7)*abs(centre);
    float3 lower=floor(centre-pad), upper=ceil(centre+pad);
    int3 lo=max(boxLow(c),int3(cellBound(lower.x),cellBound(lower.y),cellBound(lower.z)));
    int3 hi=min(boxHigh(c),int3(cellBound(upper.x),cellBound(upper.y),cellBound(upper.z)));
    if(any(hi<lo)) return;
    int3 dims=hi-lo+1;
    float2 sum=0;
    for(int z=0;z<dims.z;++z)
    for(int y=int(lane/8);y<dims.y;y+=8)
    for(int x=int(lane%8);x<dims.x;x+=8) {
        int3 pos=lo+int3(x,y,z);
        float3 delta=(float3(pos)*c.h-origin)-motion;
        float r2=dot(delta,delta)/(c.h*c.h);
        if(r2>radius*radius) continue;
        uint i=locate(pos);
        if(i==none) continue;
        float w=outletWeight(r2,sigma);
        sum.x+=w;
        if(!incidentSide(pos,incident,origin,c.h)) continue;
        float aperture=openArea(i,pos);
        if(aperture>0 && !occluded(pos,-delta/c.h,any(incident!=0)))
            sum.y+=w*admission(c,aperture);
    }
    sums[lane]=sum;
    for(uint step=32;step>0;step/=2) {
        GroupMemoryBarrierWithGroupSync();
        if(lane<step) sums[lane]+=sums[lane+step];
    }
    // A rupture supplies a finite mass. Divide by the discrete accessible
    // integral, including the incident plane. Fully sealed powder stays
    // trapped. Flow inlets retain their open-boundary loss convention.
    if(lane==0) {
        float target=c.burn>0 ? sums[0].x : 15.74961;
        source[u+13]=sums[0].y>0 ? target/sums[0].y : 0;
    }
}
