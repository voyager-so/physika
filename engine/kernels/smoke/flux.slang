// SPDX-License-Identifier: MIT OR Apache-2.0
float volumeFlux(float wallSpeed,float open,float speed) {
    return wallSpeed+open*(speed-wallSpeed);
}
#ifdef PHYSIKA_CPP
#include "common.slang"
[[vk::binding(4,0)]] FaceField aperture;
[[vk::binding(7,0)]] FaceField wall;
[[vk::binding(10,0)]] FaceField mac;
[[vk::binding(13,0)]] WritableField<1728> volume;

// Projection returns the speed through the open portion of the face.
// A whole voxel travels with the integrated flux per unit face area.
// Keep the open-face speed intact for momentum donors and checkpoints.
[shader("compute")]
[numthreads(64,1,1)]
void smoke_flux(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    int3 x=key(keys,i/512)+local(i);
    for(uint a=0;a<3;++a)
        for(uint side=0;side<2;++side) {
            uint f=owned(i,x,a,side);
            if(f!=none) volume[f]=volumeFlux(wall[f],aperture[f],mac[f]);
        }
}
#endif
