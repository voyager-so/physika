// SPDX-License-Identifier: MIT OR Apache-2.0
#include "params.slang"
[[vk::binding(1,0)]] StructuredBuffer<int> keys;
[[vk::binding(2,0)]] StructuredBuffer<uint2> lookup;
[[vk::binding(3,0)]] StructuredBuffer<uint> size;

// Pages end between complete tiles. Match the 256 MiB range
// in the host layout. Keep individual bindings for Metal and Vulkan.
struct FaceField {
    StructuredBuffer<float> a,b,c;
    __subscript(uint i) -> float {
        get {
            const uint n=(268435456/6912)*1728;
            if(i<n) return a[i];
            if(i<2*n) return b[i-n];
            return c[i-2*n];
        }
    }
}
struct WritableField<let stride : int> {
    RWStructuredBuffer<float> a,b,c;
    __subscript(uint i) -> float {
        get {
            const uint n=(268435456/(4*stride))*stride;
            if(i<n) return a[i];
            if(i<2*n) return b[i-n];
            return c[i-2*n];
        }
        [nonmutating] set {
            const uint n=(268435456/(4*stride))*stride;
            if(i<n) a[i]=newValue;
            else if(i<2*n) b[i-n]=newValue;
            else c[i-2*n]=newValue;
        }
    }
}
uint locate(int3 x) {
    uint r=tile_row(tile_origin(x),keys,lookup,size[1]);
    return r==none ? none : r*512+cell(x);
}
// Face ownership is identical for both incident voxels. Missing pressure
// neighbours are open boundaries at zero gauge pressure.
uint faceAt(uint i, uint j, uint a, bool high) {
    if(!high) return (i/512)*1728+negative_face(a,i%512);
    uint2 slot=positive_face(i/512,a,i%512,j==none ? none : j/512);
    return slot.x*1728+slot.y;
}

int3 axisVector(uint a) {
    int3 e=0; e[a]=1;
    return e;
}
// A thread owns its low faces and only the unshared exterior high faces.
uint owned(uint i, int3 x, uint a, uint side) {
    if(side==0) return faceAt(i,none,a,false);
    if(local(i)[a]!=7 || locate(x+axisVector(a))!=none) return none;
    return faceAt(i,none,a,true);
}
float3 centred(FaceField field, uint i, int3 x) {
    float3 v;
    for(uint a=0;a<3;++a)
        v[a]=.5*field[faceAt(i,none,a,false)]+.5*field[faceAt(i,locate(x+axisVector(a)),a,true)];
    return v;
}

void requestRefinement(RWStructuredBuffer<uint> status) {
#ifdef PHYSIKA_CPP
        status[0]=1;
#else
        InterlockedOr(status[0],1);
#endif
}
