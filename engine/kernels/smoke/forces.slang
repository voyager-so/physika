// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] ScalarField omega;
[[vk::binding(8,0)]] ScalarField deltaV;
[[vk::binding(12,0)]] FaceField faceVelocity;
[[vk::binding(15,0)]] WritableField<1728> mac;

[[vk::binding(18,0)]] WritableScalars scalars;

[[vk::binding(22,0)]] StructuredBuffer<float> enthalpy;
[[vk::binding(23,0)]] StructuredBuffer<float> sink;

float3 forceAt(Params c,uint i,int3 x) {
    if(omega[i].w==0) return deltaV[i].xyz;
    float3 grad=0;
    for(uint a=0;a<3;++a)
        for(int side=-1;side<=1;side+=2) {
            uint j=locate(x+side*axisVector(a));
            if(j!=none) grad[a]+=side*omega[j].w;
        }
    return deltaV[i].xyz+cross(grad,omega[i].xyz)*rsqrt(dot(grad,grad)+1e-8);
}
[shader("compute")]
[numthreads(64,1,1)]
void smoke_forces(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    float4 q=scalars[i];
    q.x=deltaV[i].w;
    // At constant pressure rho/rho_ambient = 293/T. Carry excess
    // enthalpy per volume, normalized by ambient density, cp and 293 K.
    // Mixing excess K directly overheats entrained air.
    if(c.burn>0) q.z=enthalpy[i];
    // Conduction can deliver heat after emission has cleared a drain.
    // Absorb it before the first donor sweep, keeping carrier motion.
    scalars[i]=(c.sinks!=0 && sink[i]>0) ? float4(0) : q;
    int3 x=key(keys,i/512)+local(i);
    float3 dv=forceAt(c,i,x);
    float3 wind=float3(c.windX,c.windY,c.windZ);
    float decay=exp(-c.drag*c.dt);
    for(uint a=0;a<3;++a) {
        int3 y=x-axisVector(a);
        uint j=locate(y);
        uint f=faceAt(i,none,a,false);
        mac[f]=wind[a]+(faceVelocity[f]-wind[a])*decay+(j==none ? dv[a] : .5*(dv[a]+forceAt(c,j,y)[a]));
        if(local(i)[a]==7) {
            uint high=faceAt(i,none,a,true);
            mac[high]=locate(x+axisVector(a))==none ? wind[a]+(faceVelocity[high]-wind[a])*decay+dv[a] : 0;
        }
    }
}
