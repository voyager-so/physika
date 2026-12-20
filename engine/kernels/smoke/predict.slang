// SPDX-License-Identifier: MIT OR Apache-2.0
#include "trace.slang"
[[vk::binding(17,0)]] WritableScalars result;
[[vk::binding(21,0)]] WritableField<1728> faces;
[[vk::binding(24,0)]] RWStructuredBuffer<uint> status;
[[vk::binding(25,0)]] ScalarField alternate;
[[vk::binding(29,0)]] RWStructuredBuffer<uint> tick;

// State shared with correction: flags, lookup mask, remaining intervals
// (low/high), scalar dt and accepted-sweep parity (zero before acceptance).
// One invocation advances the dyadic schedule after each candidate.
void advance(bool last) {
    uint lo=status[2], hi=status[3];
    if((lo|hi)==0) return;
    float dt=asfloat(status[4]);
    if((status[0]&1)!=0) {
        tick[0]|=1;
        lo=hi=0;
    } else if((status[0]&2)!=0) {
        dt*=.5f;
        if(dt==0 || (hi>>31)!=0) {
            tick[0]|=1;
            lo=hi=0;
        } else {
            hi=(hi<<1)|(lo>>31);
            lo<<=1;
        }
    } else {
        status[5]=(status[5]&1)==0?1:2;
        if(lo==0) --hi;
        --lo;
        while((lo|hi)!=0 && (lo&1)==0) {
            lo=(lo>>1)|(hi<<31);
            hi>>=1;
            dt*=2;
        }
    }
    if(last && (lo|hi)!=0 && (tick[0]&1)==0) tick[0]|=4;
    status[0]=0;
    status[2]=lo;
    status[3]=hi;
    status[4]=asuint(dt);
}
float4 donor(uint i) {
    return (status[5]&1)!=0?alternate[i]:scalars[i];
}
[[vk::binding(30,0)]] RWStructuredBuffer<float> mixed;
[shader("compute")]
[numthreads(64,1,1)]
void smoke_predict(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    uint i=tid.x+262144u*tid.y;
    if(i>=c.items) return;
    if(c.sweep==3) {
        status[0]=0;
        status[1]=size[1];
        status[2]=1;
        status[3]=0;
        status[4]=asuint(c.dt);
        status[5]=0;
        return;
    }
    if(c.sweep>=4) { advance(c.sweep==5); return; }
    if(c.sweep==2) {
        if(c.burn==0 && (status[5]&1)==0) return;
        scalars[i]=finishTransport(c,i,donor(i),mixed);
        return;
    }
    if((status[2]|status[3])==0) return;
    float faceDt=c.dt;
#ifndef PHYSIKA_CPP
    prepareTrace(i);
#endif
    c.dt=asfloat(status[4]);
    int3 x=key(keys,i/512)+local(i);
    // Forward upwind sweep. A cell cannot give away more than its volume.
    float outgoing=0, inflow=0;
    float3 incoming=0;
    for(uint a=0;a<3;++a)
        for(uint side=0;side<2;++side) {
            uint j=traceCell(x+(side==0 ? -1 : 1)*axisVector(a));
            float flux=courant(c,i,j,a,side);
            if(!isfinite(flux)) requestRefinement(status);
            // A fast parcel may entirely leave the grid before publication.
            // Record the donor, even if this candidate needs a shorter dt.
            if(j==none && flux>0 && insideBox(c,x+(side==0 ? -1 : 1)*axisVector(a))) {
                float4 q=donor(i);
                if(q.x>1e-4 || (c.burn>0 && (transportFuel(c,q)>1e-4 || abs(q.z)>(c.flameLow>0 ? .1 : .1/293.))))
#ifdef PHYSIKA_CPP
                    tick[1+i/512]|=2;
#else
                    InterlockedOr(tick[1+i/512],2);
#endif
            }
            outgoing+=max(0.,flux);
            inflow+=max(0.,-flux);
            if(j!=none && flux<0) incoming-=flux*donor(j).xyz;
        }
    if(!isfinite(outgoing) || !isfinite(inflow)) requestRefinement(status);
    else if(outgoing>1 && (any(donor(i).xyz!=0) || (c.premixed>0 && donor(i).w!=0))) {
#ifdef PHYSIKA_CPP
        status[0]|=2;
#else
        InterlockedOr(status[0],2);
#endif
    }
    float retained=max(0.,1-outgoing);
    float3 q=incoming+retained*donor(i).xyz;
    // Concentrations dilute with the expanding parcel. Mix thermal content
    // by transported volume, with ambient inflow at zero excess.
    float volumeWeight=retained+inflow;
    q.z=volumeWeight>0 ? q.z/volumeWeight : 0;
    // The corrector reads integrated flame directly from scalars.
    // Partial tiles contain padding beyond an open face. Discard the
    // outgoing flux on every sweep so the padding cannot feed it back.
    result[i]=insideBox(c,x) ? float4(q,volumeWeight) : float4(0);
    if(c.sweep!=0) return;
    float lo,hi;
    for(uint a=0;a<3;++a) {
        for(uint side=0;side<2;++side) {
            uint f=owned(i,x,a,side);
            if(f==none) {
                if(local(i)[a]==7) faces[faceAt(i,none,a,true)]=0;
                continue;
            }
            int3 y=x+int(side)*axisVector(a);
            float3 travel=carrier(y,a)*(faceDt/c.h);
            float u=sampleFace(mac,y,-travel,a,lo,hi);
            faces[f]=u;
        }
    }
}
