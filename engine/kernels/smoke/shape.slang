// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
#include "noise.slang"
[[vk::binding(4,0)]] ScalarField scalars;
[[vk::binding(8,0)]] ScalarField impulse;
[[vk::binding(12,0)]] WritableScalars shaped;
[[vk::binding(16,0)]] FaceField aperture;

[[vk::binding(19,0)]] FaceField incoming;
[[vk::binding(22,0)]] StructuredBuffer<uint> records;
[[vk::binding(23,0)]] StructuredBuffer<uint> payload;
#include "field_eval.slang"
[[vk::binding(24,0)]] RWStructuredBuffer<float> enthalpy;
[[vk::binding(25,0)]] RWStructuredBuffer<float> expansionRate;

// Evaluate the same realization in either world frame, then rotate the
// resulting vector back. The engine's Y/Z conversion preserves world X.
float3 eddy(float3 p,float3 up) {
    float3 side=cross(up,float3(1,0,0));
    float3 w=smoke_curl_noise3(float3(p.x,dot(p,side),dot(p,up)));
    return float3(w.x,0,0)+side*w.y+up*w.z;
}

[shader("compute")]
[numthreads(64,1,1)]
void smoke_shape(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    float4 q=scalars[i];
    float3 dv=impulse[i].xyz;
    float activity=impulse[i].w;
    float gate=saturate(max(q.x,q.z/900.));
    bool applyFields=c.fieldCount>0 && max(q.x,transportFuel(c,q))>=1.1920928955078125e-7;
    int3 x=key(keys,i/512)+local(i);
    float3 up=float3(c.upX,c.upY,c.upZ);
    float3 p=float3(x)*c.h;
    if(applyFields)
        dv+=evaluateFields(c.fieldCount,p,centred(incoming,i,x),0,0,0,0,c.dt);
    if(c.flameLow>0) {
        enthalpy[i]=q.z;
        shaped[i]=float4(dv,q.x);
        return;
    }
    if(gate<=0 && c.burn==0) {
        shaped[i]=float4(dv,q.x);
        return;
    }
    float size=max(c.swirlSize,4.*c.h);
    float3 g=float3(c.gravityX,c.gravityY,c.gravityZ);
    float gravity=length(g);
    float3 lift=-g/max(1e-9,gravity);
    float turnover=max(c.turbulence/size,sqrt(gravity/size));
    float3 drift=float3(c.driftX,c.driftY,c.driftZ);
    float3 pos=(p-c.time*drift)/size;
    float3 a=0;
    if(c.turbulence>0 && gate>0) {
        // Kolmogorov velocity scaling. Fade out wavelengths approaching
        // four cells and preserve RMS velocity as resolution changes.
        float3 curl=eddy(pos,up);
        float energy=1., weight=1.;
        for(int octave=1;octave<5;++octave) {
            float freq=float(1<<octave);
            float resolved=saturate(size/(4.*freq*c.h)-1.);
            if(resolved<=0) break;
            weight*=.7937005;
            float w=weight*resolved;
            curl+=w*eddy(freq*pos,up);
            energy+=w*w;
        }
        a+=c.turbulence*turnover*gate*curl*rsqrt(energy);
    }

    float sharp=c.sharpening*(1-saturate(q.z/600.));
    if(c.burn>0 || sharp>0 || c.disturbance>0 || c.shredding*activity>0) {
        float3 gd=0, gt=0;
        // Anti-diffusion is an equal and opposite exchange across a face.
        // Limit it to the monotone slope on both sides. Even six outgoing
        // exchanges together cannot push the donor below its local minimum.
        float exchange=0;
        float heat=c.burn>0 ? q.z/(293.+q.z) : 0;
        float conduction=0;
        for(uint axis=0;axis<3;++axis)
            for(uint side=0;side<2;++side) {
                int3 e=axisVector(axis)*(side==0 ? -1 : 1);
                uint j=locate(x+e);
                float4 n=j==none ? float4(0.) : scalars[j];
                // Closed area has zero normal gradient, even when a hot
                // parcel touches the opposite side of a thin baffle.
                float open=aperture[faceAt(i,j,axis,side!=0)];
                if(c.burn>0 && j!=none && q.z!=n.z && insideBox(c,x+e) && insideBox(c,x)) {
                    // At constant pressure rho cp T is constant. Fourier heat
                    // per volume divided by that constant gives d(log T),
                    // also d(log V). Limit symmetrically using the hotter
                    // gas so six open faces cannot overshoot either extreme.
                    float hot=293.+max(q.z,n.z);
                    // Air conductivity rises from 0.026 W/(m K) at 300 K
                    // to 0.0675 at 1000 K. Evaluate at the face midpoint.
                    float k=0.02624*pow((586.+(q.z+n.z))/600.,.78);
                    float rate=min(k*c.dt/(1200.*293.*c.h*c.h),1./(6.*hot));
                    conduction+=open*rate*(n.z-q.z);
                }
                gd+=float3(e)*(open*(n.x-q.x));
                gt+=float3(e)*(open*(n.z-q.z));
                if(j==none || sharp<=0 || n.x<=0 || n.x==q.x) continue;
                uint left=locate(x-e), right=locate(x+2*e);
                if(aperture[faceAt(i,left,axis,side==0)]<=0 ||
                   aperture[faceAt(j,right,axis,side!=0)]<=0) continue;
                float l=left==none ? 0 : scalars[left].x;
                float r=right==none ? 0 : scalars[right].x;
                float dir=sign(q.x-n.x);
                float slope=min(abs(q.x-n.x),min(dir*(l-q.x),dir*(n.x-r)));
                float rate=c.sharpening*(1-saturate(max(q.z,n.z)/600.));
                exchange+=dir*max(0.,slope)*open*(1-exp(-rate*c.dt))/6.;
            }
        if(c.burn>0) {
            // Carry the conducted temperature as 1-Ta/T. The projection
            // transports the corresponding volume in this same substep.
            enthalpy[i]=heat+(1.-heat)*(1.-exp(-conduction));
            if(conduction!=0) expansionRate[i]+=conduction/c.dt;
        }
        q.x+=exchange;
        // Use the thermal front as well as extinction. A clean flame can
        // have a strong temperature gradient before it accumulates soot.
        float edge=saturate(max(length(gd),activity*length(gt)/500.))*gate;
        if(c.disturbance*edge>0)
            a+=c.disturbance*edge*eddy(pos*(size/(4.*c.h)),up);
        // Baroclinic roll about gravity, confined to active flame fronts.
        a+=c.shredding*activity*cross(gt,lift)/max(500.,length(gt));
    }
    // Limit only procedural displacement, never source momentum or buoyancy.
    float3 kick=a*c.dt;
    shaped[i]=float4(dv+kick*min(1.,.25*c.h/max(1e-9,length(kick)*c.dt)),q.x);
}
