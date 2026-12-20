// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
#include "heat.slang"
// One thread owns a cell and its negative faces. Bin offsets index stable
// sample indices, including half a voxel of padding for face sampling.
struct Window {
    float h, begin, end;
    uint rows, lattice, absolute, velocity;
    float premixed, heatRate, heatRateKs, jet[3];
    uint colored;
    float tint[3];
    float flameLow;
};
[[vk::binding(0,0)]] StructuredBuffer<Window> window;
[[vk::binding(1,0)]] StructuredBuffer<int> keys;
[[vk::binding(2,0)]] StructuredBuffer<uint> offsets;
[[vk::binding(3,0)]] StructuredBuffer<uint> indices;
[[vk::binding(4,0)]] StructuredBuffer<float> samples;
[[vk::binding(5,0)]] RWStructuredBuffer<float4> scalars;
[[vk::binding(6,0)]] RWStructuredBuffer<float> mac;
[[vk::binding(7,0)]] StructuredBuffer<uint> highSides;

[[vk::binding(8,0)]] StructuredBuffer<uint2> lookup;
[[vk::binding(9,0)]] StructuredBuffer<uint> gridSize;
[[vk::binding(10,0)]] RWStructuredBuffer<float> mixed;

[[vk::binding(11,0)]] RWStructuredBuffer<float> heating;
[[vk::binding(12,0)]] StructuredBuffer<float> beforeEmission;
[[vk::binding(13,0)]] RWStructuredBuffer<float4> inlet;
[[vk::binding(14,0)]] RWStructuredBuffer<float> color;
[[vk::binding(15,0)]] RWStructuredBuffer<float> sink;
[[vk::binding(16,0)]] RWStructuredBuffer<float> inletColor;

// The positive upwind difference counts where a directed jet enters
// the nozzle. Along a row of full cells this charges one cross-section,
// not a second source at the exit or one source per interior voxel.
float discharge(Window w,int3 x,float coverage) {
    float flux=0;
    for(uint axis=0;axis<3;++axis) {
        float speed=w.jet[axis];
        if(speed==0) continue;
        int3 y=x;
        y[axis]+=speed>0 ? -1 : 1;
        uint r=tile_row(tile_origin(y),keys,lookup,gridSize[1]);
        float upstream=r==0xffffffffu ? 0 : samples[16*(512*r+cell(y))+13];
        flux+=abs(speed)*(coverage-upstream);
    }
    return max(0.,flux)/w.h;
}

void injectFace(uint k, float coverage, float mode, float v) {
    float u=mac[k];
    float target=saturate(coverage)*v;
    if(mode==1) mac[k]=lerp(u,v,saturate(coverage));
    else if(target*u<0) mac[k]=u+target;
    else if(abs(target)>abs(u)) mac[k]=target;
}
float shape(float3 delta, float radius, float smoothing) {
    if(smoothing>0) return saturate(.5+(radius-length(delta))/smoothing);
    float q = saturate(1 - dot(delta,delta)/(radius*radius));
    return q*q;
}
[shader("compute")]
[numthreads(64,1,1)]
void smoke_samples(uint3 id : SV_DispatchThreadID) {
    uint i=id.x+262144u*id.y, row=i/512, slot=i%512;
    Window w=window[0];
    if(row>=w.rows) return;
    int3 origin=int3(keys[3*row],keys[3*row+1],keys[3*row+2]);
    float3 p=w.h*float3(origin+int3(slot&7,(slot>>3)&7,slot>>6));
    uint first=i,last=i+1;
    if(w.lattice==0) { first=offsets[row]; last=offsets[row+1]; }
    for(uint j=first;j<last;++j) {
        uint s=16*j;
        if(w.lattice==0) s=16*indices[j];
        float begin=samples[s+7], end=samples[s+8], mode=samples[s+14];
        float dt=min(w.end,end)-max(w.begin,begin);
        if(mode==1) dt=(w.begin<=begin && begin<w.end) ? 1 : 0;
        if(dt<=0) continue;
        float3 d=p-float3(samples[s],samples[s+1],samples[s+2]);
        float radius=samples[s+3];
        // Absolute sources and sinks describe occupancy, not a conserved
        // amount distributed over the particle support.
        float smoothWidth=(w.lattice==0 && (mode==2 || w.absolute!=0)) ? w.h : 0;
        float scale=samples[s+13]*(smoothWidth>0 ? 1 : samples[s+15]);
        float a=scale*shape(d,radius,smoothWidth);
        if(mode==2) {
            // Positive marks an absorbing cell. Otherwise accumulate
            // log survival per second, weighted by active time. Only
            // accepted transport sweeps apply the partial removal.
            if(a>=1) {
                sink[i]=1;
                scalars[i]=0;
                heating[i]=0;
                inlet[i]=0;
                if(w.premixed>0) mixed[i]=0;
            } else if(a>0 && sink[i]<=0) {
                sink[i]+=log(1-a)*(dt/(w.end-w.begin));
            }
        } else {
            float4 amount=float4(samples[s+9],samples[s+10],samples[s+11]-293,samples[s+12]);
            float4 q=scalars[i];
            // Blender authors a temperature difference even for additive
            // fuel and smoke. Replenish the contrast without accumulating
            // a fresh ignition temperature at every tick.
            float4 target=amount*a;
            // Blender writes heatIn from the pre-emission parcel at
            // every solver step. Overlapping flows don't successively
            // cancel one another. The last covered input owns the target.
            if(w.flameLow>0 && a>0) {
                float prior=beforeEmission[i];
                // Coverage gates the heat write. Only mass targets
                // carry the coverage multiplier in Blender.
                q.z=prior*amount.z<0 ? prior+amount.z :
                    (abs(amount.z)>abs(prior) ? amount.z : prior);
                q.z=max(-292.,q.z);
            } else if(abs(target.z)>abs(q.z)) q.z=max(-292.,target.z);
            if(mode==0 && (w.heatRate>0 || w.heatRateKs>0))
                heating[i]+=sourceRise(w.heatRate,w.heatRateKs,a*dt,293.+beforeEmission[i]);
            if(w.absolute!=0) {
                q.xy=max(q.xy,target.xy);
                q.w=max(q.w,target.w);
                // Absolute targets fill the nozzle. Through-flow carries
                // those concentrations even when the nozzle is full.
                // Additive sources already prescribe rates.
                if(w.lattice!=0 && w.velocity!=0 && mode==0 && amount.y>0 && a>0) {
                    int3 x=origin+int3(slot&7,(slot>>3)&7,slot>>6);
                    float volume=dt*discharge(w,x,scale);
                    if(volume>0) {
                        // Keep through-flow separate from the absolute
                        // fill until emit accepts it through an open face.
                        float incoming=volume*amount.x;
                        if(w.colored!=0 && incoming>0) {
                            float prior=inlet[i].x;
                            for(uint k=0;k<3;++k)
                                inletColor[3*i+k]=prior>0 ? lerp(inletColor[3*i+k],w.tint[k],incoming/(prior+incoming))
                                                          : w.tint[k];
                        }
                        inlet[i]+=volume*float4(amount.xy,1./max(1.,samples[s+11]),1.);
                    }
                }
            } else {
                q.xy+=dt*target.xy;
                q.w+=dt*target.w;
            }
            // Blender seeds reaction from coverage, independently of fuel loading.
            // Only a stronger source can refresh a partially spent parcel.
            if(w.flameLow>0 && w.premixed>0 && target.y>0 && q.y>0) {
                float value=1.-pow(1.-saturate(a),2.);
                float fraction=target.y*(w.absolute!=0 ? 1. : dt)/q.y;
                mixed[i]=lerp(mixed[i],max(value,mixed[i]),saturate(fraction));
            } else if(w.flameLow==0 && w.premixed>0) mixed[i]+=w.premixed*max(0.,q.y-scalars[i].y);
            // Only newly deposited mass changes the local mixture.
            float added=q.x-scalars[i].x;
            if(w.colored!=0 && added>0)
                for(uint k=0;k<3;++k)
                    color[3*i+k]=lerp(color[3*i+k],w.tint[k],added/q.x);
            scalars[i]=q;
        }
        // Outflow removes the tracer. Braking its carrier makes pressure
        // projection divert the incoming plume around the sink.
        if(mode==2 || w.velocity==0) continue;
        for(uint axis=0;axis<3;++axis) {
            float3 face=d;
            face[axis]-=.5*w.h;
            float coverage=scale*shape(face,radius,smoothWidth);
            uint k=row*face_slots+negative_face(axis,slot);
            float speed=samples[s+4+axis];
            if(w.lattice!=0) {
                // Both adjacent lattice samples overlap their common face.
                int3 left=origin+int3(slot&7,(slot>>3)&7,slot>>6);
                left[axis]-=1;
                uint r=tile_row(tile_origin(left),keys,lookup,gridSize[1]);
                if(r!=0xffffffffu) {
                    uint other=16*(512*r+cell(left));
                    float b=.5625*samples[other+13];
                    if(coverage+b>0) speed=(coverage*speed+b*samples[other+4+axis])/(coverage+b);
                    coverage+=b;
                }
            }
            injectFace(k,coverage,mode,speed);
            if(((slot>>(3*axis))&7)==7 && (highSides[row]&(1u<<axis))!=0) {
                face[axis]+=w.h;
                uint2 hi=positive_face(row,axis,slot,0xffffffffu);
                injectFace(row*face_slots+hi.y,scale*shape(face,radius,smoothWidth),mode,
                           samples[s+4+axis]);
            }
        }
    }
}
