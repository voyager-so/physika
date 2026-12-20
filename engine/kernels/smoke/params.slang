// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
struct Params {
    float drag; uint base, items, sources;
    float h, dt, time, turbulence;
    float upX, upY, upZ, settling;
    float lifetime, begin, end;
    uint capacity;
    uint first_source;
    float burn, heat, cooling, soot, windX, windY, windZ;
    float ignition, swirlSize, disturbance, shredding, sharpening, vorticity;
    float gravityX, gravityY, gravityZ;
    float driftX, driftY, driftZ, premix;
    int lowX, lowY, lowZ, highX, highY, highZ;
    uint closed;
    float buoyancy, heatLift, decay, fade, burnLimit, flameCurl, heatDecay;
    uint sweep, obstacles;
    float premixed, heatRate, heatRateKs, outletSigma, mixingRate;
    uint fieldCount, colored;
    float sootColor[3];
    uint sinks;
    float flameLow; // authored reaction curve, in excess K
};
[[vk::binding(0,0)]] StructuredBuffer<Params> parameters;
int3 boxLow(Params c) { return int3(c.lowX,c.lowY,c.lowZ); }
int3 boxHigh(Params c) { return int3(c.highX,c.highY,c.highZ); }
bool insideBox(Params c,int3 x) { return all(x>=boxLow(c)) && all(x<=boxHigh(c)); }
static const uint none=0xffffffffu;
int3 key(StructuredBuffer<int> k, uint i) { return int3(k[3*i],k[3*i+1],k[3*i+2]); }
int3 local(uint i) { return int3(i&7,(i>>3)&7,(i>>6)&7); }

struct ScalarField {
    StructuredBuffer<float4> a,b,c,d;
    __subscript(uint i) -> float4 {
        get {
            const uint n=268435456/16;
            if(i<n) return a[i];
            if(i<2*n) return b[i-n];
            if(i<3*n) return c[i-2*n];
            return d[i-3*n];
        }
    }
}
struct WritableScalars {
    RWStructuredBuffer<float4> a,b,c,d;
    __subscript(uint i) -> float4 {
        get {
            const uint n=268435456/16;
            if(i<n) return a[i];
            if(i<2*n) return b[i-n];
            if(i<3*n) return c[i-2*n];
            return d[i-3*n];
        }
        [nonmutating] set {
            const uint n=268435456/16;
            if(i<n) a[i]=newValue;
            else if(i<2*n) b[i-n]=newValue;
            else if(i<3*n) c[i-2*n]=newValue;
            else d[i-3*n]=newValue;
        }
    }
}

// Between combustion and publication, w holds premixed fuel instead
// of flame activity when the two populations travel independently.
float transportFuel(Params c, float4 q) {
    return q.y+(c.flameLow==0 && c.premixed>0 ? q.w : 0);
}

// Convert the transported thermal fraction and split fuel back to the
// public parcel only after the last accepted scalar sweep.
float4 finishTransport(Params c, uint i, float4 q, RWStructuredBuffer<float> mixed) {
    // Imported domains transport linear heat and the reaction coordinate.
    // Preserve the raw coordinate across ticks, exposing only its square root.
    if(c.flameLow>0) {
        if(c.premixed>0) {
            mixed[i]=q.y>0 ? saturate(q.w) : 0;
            q.w=sqrt(mixed[i]);
        }
        return q;
    }
    if(c.burn>0) q.z=293.*q.z/(1.-q.z);
    if(c.premixed>0) {
        float flame=mixed[i];
        mixed[i]=q.w;
        q=float4(q.x,q.y+q.w,q.z,flame);
    }
    return q;
}
