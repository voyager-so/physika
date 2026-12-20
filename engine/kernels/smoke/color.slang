// SPDX-License-Identifier: MIT OR Apache-2.0
#include "trace.slang"
// Mesh sources already require single-page scalar buffers.
[[vk::binding(17,0)]] StructuredBuffer<float4> alternate;
[[vk::binding(18,0)]] StructuredBuffer<float4> predicted;
[[vk::binding(19,0)]] StructuredBuffer<float> limiter;
[[vk::binding(20,0)]] StructuredBuffer<float> color;
[[vk::binding(21,0)]] RWStructuredBuffer<float> result;
[[vk::binding(22,0)]] StructuredBuffer<float> sink;

float density(uint i) {
    return (size[5]&1)!=0 ? alternate[i].x : scalars[i].x;
}
float3 tint(uint i) {
    return float3(color[3*i],color[3*i+1],color[3*i+2]);
}
[shader("compute")]
[numthreads(64,1,1)]
void smoke_color(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    uint i=tid.x+262144u*tid.y;
    if(i>=c.items || size[0]!=0 || (size[2]|size[3])==0) return;
    prepareTrace(i);
    c.dt=asfloat(size[4]);
    int3 x=key(keys,i/512)+local(i);
    float3 rgb=0;
    if(insideBox(c,x) && (c.sinks==0 || sink[i]<=0)) {
        // First mix the upwind transfers. Then exchange the correction
        // between those mixtures. The limiter bounds the total returned
        // mass by the predictor, even for initially empty donors.
        float retained=c.sweep==1 ? density(i) : predicted[i].x;
        float incoming=0;
        for(uint a=0;a<3;++a)
            for(uint side=0;side<2;++side) {
                uint j=traceCell(x+(side==0 ? -1 : 1)*axisVector(a));
                float flux=courant(c,i,j,a,side);
                if(flux==0 || (j==none && flux<0)) continue;
                float transfer;
                if(c.sweep==1) {
                    transfer=-flux*density(flux>0 ? i : j);
                } else {
                    if(j==none) continue;
                    uint src=flux>0 ? i : j, dst=flux>0 ? j : i;
                    transfer=fluxCorrection(flux,float3(density(src)),predicted[dst].xyz).x;
                    transfer*=limitFace(uint(limiter[i]),uint(limiter[j]),transfer);
                }
                if(transfer<=0) retained+=transfer;
                else {
                    rgb+=transfer*tint(j);
                    incoming+=transfer;
                }
            }
        retained=max(0.,retained);
        float total=incoming+retained;
        if(total>0) rgb=(rgb+retained*tint(i))/total;
    }
    for(uint k=0;k<3;++k) result[3*i+k]=rgb[k];
}
