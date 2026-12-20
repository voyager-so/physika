// SPDX-License-Identifier: MIT OR Apache-2.0
#include "trace.slang"
[[vk::binding(17,0)]] ScalarField qHat;
[[vk::binding(21,0)]] FaceField uHat;
[[vk::binding(24,0)]] WritableScalars result;
[[vk::binding(28,0)]] WritableField<1728> faces;

float4 donor(uint i) {
    return (size[5]&1)!=0?result[i]:scalars[i];
}

// MacCormack in flux form. The reverse upwind sweep samples the
// predictor on the opposite side. Return half the forward/reverse error
// with opposite signs at the two cells, so correction cannot create mass.
float3 correction(uint i,uint j,float flux) {
    float3 delta=fluxCorrection(flux,donor(flux>0 ? i : j).xyz,qHat[flux>0 ? j : i].xyz);
    // Exchange equal heat, not equal K. A fully drained cell cannot
    // participate in the thermal correction on either side of a face.
    delta.z=qHat[i].w>0 && qHat[j].w>0 ? delta.z/qHat[i].w : 0;
    return delta;
}

// Test the worst increase and decrease separately. Then any subset of
// corrections remains bounded even if an adjacent cell reverts a face.
uint budgets(Params c,uint i,int3 x) {
    float3 lo=donor(i).xyz,hi=lo;
    float3 lower=0,upper=0;
    if(!any(hi!=0) && !any(qHat[i].xyz!=0)) return 0;
    for(uint a=0;a<3;++a)
        for(uint side=0;side<2;++side) {
            uint j=traceCell(x+(side==0 ? -1 : 1)*axisVector(a));
            float flux=courant(c,i,j,a,side);
            if(j==none || flux==0) continue;
            float3 delta=correction(i,j,flux);
            lower+=min(0.,delta);
            upper+=max(0.,delta);
            lo=min(lo,donor(j).xyz);
            hi=max(hi,donor(j).xyz);
        }
    return budget(hi-qHat[i].xyz,upper) | (budget(qHat[i].xyz-lo,-lower)<<12);
}
[shader("compute")]
[numthreads(64,1,1)]
void smoke_correct(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    uint i=tid.x+262144u*tid.y;
    if(i>=c.items) return;
    float faceDt=c.dt;
    if((size[2]|size[3])==0) return;
#ifndef PHYSIKA_CPP
    prepareTrace(i);
#endif
    c.dt=asfloat(size[4]);
    int3 x=key(keys,i/512)+local(i);
    if(c.sweep!=0) {
        if(size[0]!=0) return;
        // Scalar phases bind the absorbing cell mask in the second
        // velocity page. No return flux from an outflow cell.
        if(!insideBox(c,x) || (c.sinks!=0 && faces.b[i]>0)) {
            // A zero limiter also prevents a correction across the outlet.
            if(c.sweep==2) faces.a[i]=0;
            else if((size[5]&1)!=0) scalars[i]=0;
            else result[i]=0;
            return;
        }
        // The scalar launches bind expansion scratch in place of the
        // velocity output. Share one limiter decision across all six faces.
        if(c.sweep==2) {
            faces.a[i]=float(budgets(c,i,x));
            return;
        }
        float3 q=qHat[i].xyz;
        uint allow=uint(faces.a[i]);
        float ready=donor(i).w;
        // A conservative donor sweep for the premixed component shares
        // the accepted face flux and time subdivision of the fuel sweep.
        float incoming=0, outgoing=0;
        if(allow!=0 || c.premixed>0) {
            for(uint a=0;a<3;++a)
                for(uint side=0;side<2;++side) {
                    int3 y=x+(side==0 ? -1 : 1)*axisVector(a);
                    uint j=traceCell(y);
                    float flux=courant(c,i,j,a,side);
                    if(c.premixed>0) {
                        outgoing+=max(0.,flux);
                        if(j!=none && flux<0) incoming-=flux*donor(j).w;
                    }
                    if(j==none || flux==0 || allow==0) continue;
                    float3 delta=correction(i,j,flux);
                    uint other=uint(faces.a[j]);
                    for(uint k=0;k<3;++k) {
                        float weight=limitFace(allow>>(4*k),other>>(4*k),delta[k]);
                        // Thermal correction per remaining volume can
                        // overflow at a drained cell. Never form zero * inf.
                        if(weight>0) q[k]+=delta[k]*weight;
                    }
                }
        }
        // Rigid feedback integrates burn at a fixed position over this tick.
        if(c.premixed>0) ready=incoming+max(0.,1-outgoing)*ready;
        float4 value=float4(max(0.,q.xy),q.z,ready);
        // Attenuate the accepted mixture, including arrivals. The fourth
        // channel is transported only when it holds premixed fuel.
        if(c.sinks!=0 && faces.b[i]<0) {
            float keep=exp(faces.b[i]*c.dt);
            value.xyz*=keep;
            if(c.premixed>0) value.w*=keep;
        }
        if((size[5]&1)!=0) scalars[i]=value;
        else result[i]=value;
        return;
    }
    // Velocity spans the whole motion interval. Complete it on the first
    // trace even when the donor sweep needs a smaller scalar interval.
    float lo,hi,unusedLo,unusedHi;
    for(uint a=0;a<3;++a) {
        for(uint side=0;side<2;++side) {
            uint f=owned(i,x,a,side);
            if(f==none) {
                if(local(i)[a]==7) faces[faceAt(i,none,a,true)]=0;
                continue;
            }
            int3 y=x+int(side)*axisVector(a);
            float3 travel=carrier(y,a)*(faceDt/c.h);
            sampleFace(mac,y,-travel,a,lo,hi);
            float back=sampleFace(uHat,y,travel,a,unusedLo,unusedHi);
            // Limit symmetrically around the donor bound. Remove the
            // overshoot from the available increment, so a round trip
            // missing by more than twice the local headroom gets none.
            float delta=.5*(mac[f]-back);
            float start=uHat[f];
            float bound=delta>0 ? hi-start : start-lo;
            float change=min(abs(delta),max(0.,2*bound-abs(delta)));
            // Both passes must support the correction. Fade the
            // limited fraction quadratically to zero at a rejected trace.
            float fraction=delta==0 ? 0 : change/abs(delta);
            faces[f]=isfinite(delta) ? start+delta*fraction*fraction : start;
        }
    }
}
