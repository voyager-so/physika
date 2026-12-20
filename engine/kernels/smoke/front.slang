// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
#include "noise.slang"
[[vk::binding(4,0)]] ScalarField scalars;
[[vk::binding(8,0)]] FaceField aperture;
[[vk::binding(11,0)]] RWStructuredBuffer<float> front;

// Convert extinction and fuel to equivalent fractions of one premix.
// A clean flame has no soot tracer. Use sensible heat as product proxy.
float3 parcel(float4 q, Params c) {
    float heat=saturate(q.z/max(c.heat-293.,1.));
    return float3(q.y/max(c.premix,1e-6), c.soot>0 ? q.x/c.soot : heat, heat);
}
float progress(float3 p) {
    return p.y/max(p.x+p.y,1e-6);
}

[shader("compute")]
[numthreads(64,1,1)]
void smoke_front(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    float4 q=scalars[i];
    if(q.w<=0) {
        front[i]=0;
        return;
    }
    float3 p=parcel(q,c);
    float u=progress(p);
    int3 x=key(keys,i/512)+local(i);
    float3 gradient=0;
    for(uint a=0;a<3;++a) {
        for(uint side=0;side<2;++side) {
            int sign=side==0 ? -1 : 1;
            int3 neighbor=x+sign*axisVector(a);
            if(!insideBox(c,neighbor)) continue;
            uint j=locate(neighbor);
            if(j==none) continue;
            float open=aperture[faceAt(i,j,a,side!=0)];
            if(open>0)
                gradient[a]+=.5*sign*open*(progress(parcel(scalars[j],c))-u);
        }
    }
    // Material coordinates travel with the gas. Compress rich concentrations
    // so an inlet cannot cross arbitrarily many noise periods in one tick.
    float3 uvw=float3(p.xy/(1.+p.xy),p.z);
    float fold=smoke_noise3_grad(uvw*5.).x+.5*smoke_noise3_grad(uvw*10.).x;
    float slope=length(gradient);
    float distance=(u-.5)/max(slope,.05);
    float sheet=saturate(1.-abs(distance+.6*fold));
    // Unresolved or well-mixed cells can burn without a resolved sheet.
    float resolved=smoothstep(.01,.1,slope);
    // Cycles squares front to obtain the emitting area. Fade the
    // sheet with reaction power and the visible T^8 tail in cool
    // cells before interpolation into the ambient volume.
    float t=saturate((293.+q.z)/1400.);
    front[i]=lerp(q.w,sheet*sqrt(q.w),resolved)*t*t*t*t;
}
