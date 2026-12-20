// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
#include "heat.slang"
[[vk::binding(4,0)]] ScalarField corrected;
[[vk::binding(8,0)]] FaceField faceVelocity;
[[vk::binding(11,0)]] FaceField openFace;
[[vk::binding(14,0)]] StructuredBuffer<float> source;
[[vk::binding(15,0)]] WritableScalars scalars;
[[vk::binding(19,0)]] WritableScalars deltaV;
[[vk::binding(23,0)]] RWStructuredBuffer<float> expansionRate;
[[vk::binding(24,0)]] StructuredBuffer<uint> bins;
uint2 sourceRuns(int3 tile) {
    uint l=0, r=bins[0];
    while(l<r) {
        uint m=l+(r-l)/2, base=1+5*m;
        int3 k=asint(uint3(bins[base],bins[base+1],bins[base+2]));
        if(all(k==tile)) return uint2(bins[base+3],bins[base+4]);
        if(k.x!=tile.x ? k.x<tile.x : k.y!=tile.y ? k.y<tile.y : k.z<tile.z) l=m+1;
        else r=m;
    }
    return uint2(0);
}
#include "outlet.slang"
[[vk::binding(25,0)]] RWStructuredBuffer<float> mixed;
[[vk::binding(26,0)]] StructuredBuffer<float> heating;
[[vk::binding(27,0)]] RWStructuredBuffer<float> color;
[[vk::binding(28,0)]] StructuredBuffer<float> inletColor;
[[vk::binding(29,0)]] StructuredBuffer<float> sink;
#ifndef PHYSIKA_CPP
#include "combustion.slang"
#endif
[shader("compute")]
[numthreads(64,1,1)]
void smoke_emit(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    int3 x=key(keys,i/512)+local(i);
    // Evaluate the union of outflows after all inlets. A later source
    // must not turn a sink cell into a donor, even for one sweep.
    if(!insideBox(c,x) || (c.sinks!=0 && sink[i]>0)) {
        if(c.premixed>0) mixed[i]=0;
        scalars[i]=0;
        deltaV[i]=0;
        expansionRate[i]=0;
        return;
    }
    float3 up=float3(c.upX,c.upY,c.upZ);
    float3 p=float3(x)*c.h;
    float3 initial=centred(faceVelocity,i,x);
    float3 v=initial;
    float4 q=corrected[i];
    float d=c.flameLow>0 ? q.x : max(0.,q.x*exp(-c.dt*c.decay)-c.dt*c.fade);
    float2 gas=q.yz;
    float rise=c.burn>0 ? heating[i] : 0;
    float before=c.burn>0 ? expansionRate[i] : 0;
    float aperture=openArea(i,x);
    float ready=c.premixed>0 ? (c.flameLow>0 ? mixed[i] : min(gas.x,mixed[i])) : 0;
    float4 supply=c.burn>0 && aperture>0 ? deltaV[i] : float4(0.);
    float injected=supply.w;
    if(injected>0) {
        d+=supply.x;
        if(c.colored!=0 && supply.x>0)
            for(uint k=0;k<3;++k)
                color[3*i+k]=lerp(color[3*i+k],inletColor[3*i+k],supply.x/d);
        gas.x+=supply.y;
        if(c.flameLow==0) ready+=supply.y*c.premixed;
        // Mix the supplied gas at constant pressure. Carrier mass is
        // proportional to V/T. The delivered volume already includes
        // its sensible heat: subtract any inlet expansion react() will
        // count for that mixing, retaining the reservoir's own heating.
        float t=293.+gas.y;
        float combined=t*(1+injected)/(1+t*supply.z);
        // combust() skips cold parcels entirely. A warm parcel
        // expands from its actual starting temperature, even below 293 K.
        float prior=max(1.,293.+before);
        float reservoir=t>293. ? max(prior,t) : prior;
        float mixture=combined>293. ? max(prior,combined) : prior;
        injected+=log(reservoir/mixture);
        gas.y=combined-293.;
    }
    // The pressure credit above uses the mixture before dissolution.
    // Fade can reach ambient without reversing that credit.
    bool coldMix=supply.w>0 && gas.y<=0;
    // Imported density and thermal contrast dissolve together. One
    // Blender smoke temperature unit is 100 K of excess in the preset.
    if(c.flameLow==0 && (c.fade>0 || c.heatDecay>0)) {
        float magnitude=max(0.,abs(gas.y)*exp(-c.dt*c.heatDecay)-100*c.fade*c.dt);
        gas.y=sign(gas.y)*magnitude;
    }
    float afterFade=gas.y;
    // Do not seed trapped dust inside closed solids. A covered donor
    // would otherwise paint a stationary trail behind a moving fracture.
    uint2 runs=0;
    if(c.sources>0 && aperture>0) runs=sourceRuns(key(keys,i/512));
    for(uint run=runs.x;run<runs.y;run+=2) {
      uint first=max(c.first_source,bins[run]);
      uint last=min(c.first_source+c.sources,bins[run+1]);
      for(uint j=first;j<last;++j) {
        uint u=j*14;

        float3 origin=float3(source[u],source[u+1],source[u+2]);
        float3 delta=p-origin;
        float3 incident=float3(source[u+10],source[u+11],source[u+12]);
        if(!incidentSide(x,incident,origin,c.h)) continue;
        float fraction=1;
        float3 wind=float3(source[u+4],source[u+5],source[u+6]);
        if(source[u+9]>0) {
            float begin=source[u+7], end=source[u+9];
            float l=max(c.begin,begin), r=min(c.end,end);
            if(r<=l) continue;
            delta-=wind*((.5*(l+r)-begin)/(end-begin));
            fraction=(r-l)/(end-begin);
            wind*=(c.end-c.begin)/((end-begin)*c.dt);
        } else if(source[u+7]<c.begin) continue;
        float r2=dot(delta,delta)/(c.h*c.h);
        float sigma=c.burn>0 ? c.outletSigma : 1.;
        if(r2>(c.burn>0 ? max(16.,36*sigma*sigma) : 16.)) continue;
        if((c.burn==0 || c.obstacles>0) && occluded(x,-delta/c.h,any(incident!=0))) continue;
        // A point inlet prescribes flow. Open area determines the face
        // speed through projection, not a second reduction in fuel supply.
        // Fully sealed voxels are already excluded by the aperture test.
        float loading=fraction*source[u+13]*admission(c,aperture)*source[u+3]*outletWeight(r2,sigma)/(15.74961*c.h*c.h*c.h*sigma*sigma*sigma);
        float3 radial=delta*rsqrt(dot(delta,delta)+.25*c.h*c.h);
        float3 jet=wind+source[u+8]*(radial-.55*up*dot(radial,up));
        if(c.burn>0) {
            // Point profiles specify fuel flow at unit concentration.
            // The air/fuel ratio controls reaction capacity downstream,
            // not the quantity supplied through this outlet.
            if(r2<=16 && (c.heatRate>0 || c.heatRateKs>0)) {
                float seconds=c.dt*fraction*(source[u+9]-source[u+7])/(c.end-c.begin);
                float weight=saturate(aperture/4)*exp(-.5*r2/(.65*.65));
                rise+=sourceRise(c.heatRate,c.heatRateKs,weight*seconds,293.+before);
            }
            const float inletKgPerM3=1.;
            // Fuel flux is unchanged. A premixed inlet also displaces
            // the air delivered with that fuel, at ambient density.
            float volume=loading*(1+c.premixed*inletKgPerM3/c.premix);
            gas.x+=loading*inletKgPerM3;
            ready+=loading*inletKgPerM3*c.premixed;
            float mix=1-exp(-volume);
            // The pilot is local to the point. A wider fuel distribution
            // must not ignite remote fuel before heat reaches it.
            float pilot=r2<=16 ? fraction*source[u+3]*exp(-.5*r2/(.65*.65))/
                (15.74961*c.h*c.h*c.h*.65*.65*.65) : 0;
            gas.y=lerp(gas.y,max(gas.y,900.),1-exp(-pilot/.01));
            // Hot volatiles displace their local volume at constant pressure.
            // The premixed charge arrives with its air at ambient density.
            // Thermal divergence handles subsequent heating of the parcel.
            float hotVolume=(1-c.premixed)*((293.+gas.y)/293.);
            float ambientVolume=c.premixed*(1+inletKgPerM3/c.premix);
            injected+=loading*(hotVolume+ambientVolume);
            v=lerp(v,jet+float3(c.windX,c.windY,c.windZ),mix);
        } else {
            float mass=loading;
            v=lerp(v,jet,mass/max(1e-6,d+mass));
            d+=mass;
        }
      }
    }
    // In a supplied mixture, include any pilot warming along with
    // prescribed heating. Either can reopen the warm gate in combust().
    float startHeat=supply.w>0 ? afterFade : gas.y;
    float added=(gas.y-startHeat)+rise;
    if(added>0) {
        // react() already expands warm fuel from min(before,gas.y+rise).
        // Count only the missing interval. When mixing cooled a parcel
        // below ambient, subtract any interval now counted a second time.
        float missing=added;
        if(gas.x>0 && gas.y+rise>0) {
            missing=min(before-startHeat,added);
            if(!coldMix) missing=max(0.,missing);
        }
        injected+=log(1+missing/(293.+startHeat));
        gas.y+=rise;
    }
    float deposited=0;
    for(uint a=0;a<3;++a) {
        uint f=faceAt(i,locate(x+axisVector(a)),a,up[a]<0);
        deposited+=abs(up[a])*(1-openFace[f])*c.settling*c.dt/c.h;
    }
    float4 parcel=float4(d*saturate(1-deposited),gas,q.w);
    float4 impulse=float4(v-initial,injected);
#ifndef PHYSIKA_CPP
    if(c.burn>0) {
        float added=combust(c,i,parcel,impulse,ready);
        if(c.colored!=0) {
            if(added>0)
                for(uint k=0;k<3;++k)
                    color[3*i+k]=lerp(color[3*i+k],c.sootColor[k],added/(parcel.x+added));
        }
        return;
    }
#endif
    if(c.premixed>0) mixed[i]=ready;
    scalars[i]=parcel;
    deltaV[i]=impulse;
}
