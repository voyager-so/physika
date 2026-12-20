// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] FaceField faceVelocity;
[[vk::binding(7,0)]] ScalarField deltaV;
[[vk::binding(11,0)]] WritableScalars omega;
[[vk::binding(15,0)]] ScalarField scalars;
[shader("compute")]
[numthreads(64,1,1)]
void smoke_curl(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    float gate=saturate(max(scalars[i].x,scalars[i].z/900.));
    float fuel=transportFuel(c,scalars[i]);
    float strength=.5*c.dt*(c.vorticity+c.flameCurl*fuel);
    if(c.flameLow>0) gate=1;
    else strength=min(.22,strength);
    if(gate*strength<=0 && (c.flameLow==0 || c.flameCurl==0)) {
        omega[i]=0;
        return;
    }
    int3 x=key(keys,i/512)+local(i);
    float3 w=0;
    for(uint a=0;a<3;++a) {
        int3 e=axisVector(a);
        for(int side=-1;side<=1;side+=2) {
            int3 y=x+side*e;
            uint j=locate(y);
            if(j!=none) w+=side*cross(float3(e),centred(faceVelocity,j,y)+(c.flameLow>0 ? float3(0) : deltaV[j].xyz));
        }
    }
    omega[i]=float4(w*gate*strength,length(w));
}
