// SPDX-License-Identifier: MIT OR Apache-2.0
#ifdef PHYSIKA_CPP
#include "params.slang"
#include "heat.slang"
[[vk::binding(1,0)]] WritableScalars scalars;
[[vk::binding(5,0)]] WritableScalars deltaV;
[[vk::binding(9,0)]] RWStructuredBuffer<float> expansionRate;

[[vk::binding(10,0)]] RWStructuredBuffer<float> mixed;
#endif

// Lagrangian parcel. x extinction, y fuel concentration, z excess K, w flame.
// At constant pressure V/T is fixed. Integrate d(log V) for projection
// only. The next conservative MAC sweep transports and dilutes both masses.
float4 react(Params c, float4 q, float before, inout float ready, out float divergence, out float activity) {
    float initial=293.+q.z;
    // One cubic metre of premix per mixing time. Express both heat and
    // extinction yields per charge, then return fuel mass concentration.
    // Exponential depletion gives the dilute limit without negative fuel.
    float active=saturate((initial-c.ignition)/150.);
    // Only fuel without entrained
    // oxidizer must wait for local air. Scale both by the same heat budget.
    // burn measures ambient charges per second. A hot parcel contains
    // 293/T of an ambient charge, so its fractional turnover is faster.
    float turnover=active*c.burn*c.dt*(initial/293.);
    float progress=1-exp(-turnover);
    float mixedShare=q.y>0 ? ready/q.y : 0;
    float kinetic=ready/c.premix*progress;
    float capacity=active*(c.burn+c.mixingRate)*c.dt;
    // Mixing exchanges a fraction of the local vapour per turnover.
    // Heating lowers the carrier heat capacity, but does not speed up
    // entrainment a second time. The air supply caps rich mixtures.
    float unmixedProgress=1-exp(-capacity);
    float demand=kinetic+min((q.y-ready)/c.premix*unmixedProgress,capacity);
    float burned=demand;
    burned=min(burned,c.burnLimit*c.dt/c.premix);
    // Limit reaction progress before consuming fuel. A parcel at the
    // flame temperature must mix or cool before it can accept more heat.
    // At constant pressure a hot cell contains 293/T as much carrier
    // mass as an ambient one. The same J/m³ heats it by T/293 more.
    float rise=temperatureRise(max(0.,c.heat-293.)*ambientCapacity,initial);
    // A replenished inlet sets a temperature floor. Chemical heat can
    // replace the inlet heat above ignition, including the losses since
    // the previous step. Never count heat already present in the parcel.
    float ceiling=max(initial,c.heat);
    float base=min(initial,max(c.ignition,293.+before));
    burned=min(burned,rise>0 ? (ceiling-base)/rise : 0.);
    float hot=min(ceiling,initial+rise*burned);

    // Factor T^4-Ta^4 before integrating the excess. Freeze the radiative
    // coefficient over the step so even very hot cells cannot undershoot.
    // Grey gas, effective emitting area 1/m and ambient capacity 1200 J/m³/K.
    float radiation=(5.6703744e-8/ambientCapacity)*(hot/293.)*(hot+293.)*(hot*hot+293.*293.);
    q.z=(hot-293.)*exp(-c.dt*(1./c.cooling+radiation));
    // Include heating supplied by fresh fuel in the same pressure
    // interval, without expanding the already hot fraction again.
    float start=q.y>0 ? min(initial,max(1.,293.+before)) : initial;
    float ratio=(293.+q.z)/start;
    divergence=log(ratio)/c.dt;
    q.y=max(0.,q.y-c.premix*burned);
    if(demand>0) ready=clamp(ready-c.premix*burned*(kinetic/demand),0.,q.y);
    float oxidation=3.*saturate((hot-950.)/900.);
    q.x=(q.x+c.soot*burned)*exp(-oxidation*c.dt);
    // Fraction of the mixing capacity consumed over the tick.
    activity=burned/((c.burn+(1-mixedShare)*c.mixingRate)*c.dt);
    q.w=saturate(q.w+(c.end-c.begin)*activity);
    return q;
}

// Return newly produced smoke before clamping and dissolution so the
// color blend uses the same yield as the density equation.
float combust(Params c,uint i,float4 q,float4 dv,float ready) {
    float div=0, activity=0, added=0;
    float before=expansionRate[i];
    if(c.flameLow>0) {
        // Blender's reaction curve prescribes heat directly. Its carrier
        // is incompressible and retains heat and smoke until dissolution.
        // Blender runs processBurn (including its density clamp) only
        // in fuel domains. Noise scales smoke-only inlets above one.
        // A direct mesh record can supply fuel without a reaction grid.
        if(c.premixed>0 || q.y>0) {
            float charge=q.y/c.premix;
            float consumed=min(q.y,c.burnLimit*c.dt);
            float remaining=q.y-consumed;
            q.w=q.y>0 ? ready*(remaining/q.y) : 0;
            q.y=remaining;
            if(q.w>0) q.z=lerp(c.flameLow,c.heat-293.,sqrt(q.w));
            float yieldPerCharge=.05*(2.-saturate(charge))*c.soot;
            added=yieldPerCharge*(consumed/c.premix);
            q.x=saturate(q.x+added);
        }
        float keep=saturate(1.-c.dt*c.decay);
        q.x=max(0.,q.x*keep-c.dt*c.fade);
        q.z=sign(q.z)*max(0.,abs(q.z)*keep-100.*c.dt*c.fade);
    } else {
        if(q.z>0) {
            float share=q.y>0 ? ready/q.y : 0;
            q=react(c,q,before,ready,div,activity);
            added=c.soot*activity*(c.burn+(1-share)*c.mixingRate)*c.dt;
        }
        // Only extinguished fuel dissipates without releasing heat. A hot
        // fuel-rich parcel waiting for entrained air retains its chemical
        // energy. Apply the same retention to both populations.
        float retention=293.+q.z>c.ignition ? 1. : exp(-c.dt/c.lifetime);
        q.y*=retention;
        ready*=retention;
        // Park the Eulerian flame integral for the duration of transport.
        // Advect the two nonnegative fuel concentrations independently.
        if(c.premixed>0) {
            mixed[i]=q.w;
            q.w=ready;
            q.y=max(0.,q.y-ready);
        }
    }
    // An open inlet displaces gas even after reaching thermal
    // equilibrium. Include its volume in the same projection interval.
    div+=dv.w/c.dt;
    float3 g=float3(c.gravityX,c.gravityY,c.gravityZ);
    // Hydrostatic pressure balances ambient weight. Divide the residual
    // force by local inertia: rhoAmbient/rho - 1 = excess K / 293 K.
    dv.xyz-=g*c.dt*(c.heatLift*q.z/293.+c.buoyancy*q.x);
    deltaV[i]=float4(dv.xyz,activity);
    scalars[i]=q;
    expansionRate[i]=div;
    return added;
}

#ifdef PHYSIKA_CPP
// Parcel tests exercise the same reaction in isolation.
[shader("compute")]
[numthreads(64,1,1)]
void smoke_combustion(uint3 tid:SV_DispatchThreadID) {
    Params c=parameters[0];
    if(tid.x>=c.items) return;
    uint i=tid.x+c.base;
    combust(c,i,scalars[i],deltaV[i],c.premixed>0 ? mixed[i] : 0);
}
#endif
