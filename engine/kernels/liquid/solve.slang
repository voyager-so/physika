// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"

struct Config {
    uint op, count, mask, cells;
    float h, dt, diffusion, density;
    float gx, gy, gz, duration;
    float contactDt;
    uint fieldCount, apic;
    uint types;
    float airMin, airMax, crestMin, crestMax, energyMin, energyMax;
    float airRate, crestRate, buoyancy, drag, lifeMin, lifeMax;
    uint sources, boxes; float elapsed;
};

[[vk::binding(0,0)]] StructuredBuffer<Config> config;
[[vk::binding(1,0)]] StructuredBuffer<int> keys;
[[vk::binding(2,0)]] StructuredBuffer<uint2> lookup;
[[vk::binding(3,0)]] RWStructuredBuffer<float> positions;
[[vk::binding(4,0)]] RWStructuredBuffer<float4> particles;
[[vk::binding(5,0)]] RWStructuredBuffer<uint> whole;
[[vk::binding(6,0)]] RWStructuredBuffer<float4> initial;
[[vk::binding(7,0)]] RWStructuredBuffer<float4> forced;
[[vk::binding(8,0)]] RWStructuredBuffer<float4> projected;
[[vk::binding(9,0)]] RWStructuredBuffer<float> rhs;
[[vk::binding(10,0)]] RWStructuredBuffer<float> pressure;
[[vk::binding(11,0)]] RWStructuredBuffer<float> expansion;
static const uint none=0xffffffffu;
uint locate(int3 x) {
    uint r=tile_row(tile_origin(x),keys,lookup,config[0].mask);
    return r==none ? none : r*512+cell(x);
}
[[vk::binding(12,0)]] StructuredBuffer<float> distanceField;
[[vk::binding(13,0)]] StructuredBuffer<float> normals;
[[vk::binding(14,0)]] StructuredBuffer<float> speeds;
float3 speedAt(uint i) { return float3(speeds[3*i],speeds[3*i+1],speeds[3*i+2]); }
// Accumulate positive and negative momentum separately so overflow rejection
// is independent of atomic order. Also store three weights and centre mass.
[[vk::binding(15,0)]] RWStructuredBuffer<uint> failed;
[[vk::binding(16,0)]] StructuredBuffer<float> coverage;
[[vk::binding(17,0)]] StructuredBuffer<float> wallSpeed;
[[vk::binding(18,0)]] RWStructuredBuffer<float> apertureField;
[[vk::binding(19,0)]] RWStructuredBuffer<float> mac;
[[vk::binding(20,0)]] RWStructuredBuffer<float> wall;
[[vk::binding(21,0)]] RWStructuredBuffer<float> volume;
[[vk::binding(22,0)]] RWStructuredBuffer<float> drift;
[[vk::binding(23,0)]] StructuredBuffer<uint> records;
[[vk::binding(24,0)]] StructuredBuffer<uint> payload;
[[vk::binding(25,0)]] RWStructuredBuffer<float> affine;
[[vk::binding(26,0)]] StructuredBuffer<uint> blocked;
// Each word plane fits a 128 MiB Vulkan storage binding at full capacity.
[[vk::binding(27,0)]] RWStructuredBuffer<uint> fractionBits;
struct FlowBox {
    float cx,cy,cz,weight;
    float sx,sy,sz;
    uint first,nx,ny,nz,axis;
};
[[vk::binding(28,0)]] StructuredBuffer<FlowBox> flows;
[[vk::binding(29,0)]] RWStructuredBuffer<uint> filled;
#include "field_eval.slang"
uint faceIndex(uint i, uint a) { return i/512*face_slots+negative_face(a,i%512); }
// Each nonnegative channel has 12+32 fractional bits in marker units.
// The low-word carry is independent of atomic arrival order. Keep the
// original signed high-word bound for overflow diagnostics.
void deposit(uint slot, float value) {
    if (!(value>=0 && value<2147483648.)) {
        InterlockedOr(failed[0],1u);
        return;
    }
    uint low=uint(round(frac(value)*4294967296.)), old;
    if(low!=0) InterlockedAdd(fractionBits[slot],low,old);
    else old=0;
    uint high=uint(value)+uint(old+low<old);
    if(high!=0) {
        InterlockedAdd(whole[slot],high,old);
        // Contained volume only needs the half-cell comparison. Its
        // single owner can receive more than any smoothed channel.
        // Every wrap restores the threshold, including concurrent wraps.
        if(slot%11==10) {
            if(old+high<old) InterlockedMax(whole[slot],16384u);
        } else if(old>=2147483648u-high) InterlockedOr(failed[0],1u);
    }
}
float amount(uint slot) {
    return float(whole[slot])+float(fractionBits[slot])/4294967296.;
}
float potential(float value, float lo, float hi) {
    return saturate((value-lo)/max(1.e-6,hi-lo));
}
// Accumulate the actual water volume in each source-local stratum.
// The two integer words preserve deterministic sums across GPU schedules.
void account(Config c,uint i) {
    float4 particle=particles[2*i];
    if(particle.w<=0 || particles[2*i+1].w>0) return;
    for(uint j=0;j<c.sources;++j) {
        FlowBox f=flows[j];
        if(f.axis==4) {
            if(any(particle.xyz<float3(f.cx,f.cy,f.cz)) || any(particle.xyz>float3(f.sx,f.sy,f.sz)))
                j=f.first-1;
            continue;
        }
        float3 t=(particle.xyz-float3(f.cx,f.cy,f.cz))/float3(f.sx,f.sy,f.sz)+.5;
        uint3 n=uint3(f.nx,f.ny,f.nz);
        // Treat a source parcel as a finite layer in the principal flow
        // direction. Its volume, including a previous partial refill,
        // determines its axial extent. Integrate overlap at both ends.
        uint axis=f.axis==0 ? 0 : f.axis-1;
        float3 grid=t*float3(n);
        float width=f.axis==0 ? 0 : min(1.,particle.w/f.weight);
        float center=grid[axis];
        grid[axis]=clamp(center,0.,float(n[axis]));
        float3 transverse=t;
        transverse[axis]=0;
        if(any(transverse<0) || any(transverse>=1)) continue;
        if(center+.5*width<0 || center-.5*width>=float(n[axis])) continue;
        uint3 k=min(uint3(grid),n-1);
        uint first=uint(max(0.,floor(center-.5*width)));
        uint last=min(n[axis]-1,uint(max(0.,floor(center+.5*width))));
        for(uint a=first;a<=last;++a) {
            k[axis]=a;
            uint slot=2*(f.first+(k.x*n.y+k.y)*n.z+k.z);
            float overlap=max(0.,min(center+.5*width,float(a+1))-max(center-.5*width,float(a)));
            float m=width>0 ? particle.w*min(1.,overlap/width) : particle.w;
            uint low=uint(round(frac(m)*4294967296.)), old;
            InterlockedAdd(filled[slot],low,old);
            InterlockedAdd(filled[slot+1],uint(m)+uint(old+low<old));
        }
    }
}
bool crossesBox(float3 p,float3 q,float3 lo,float3 hi) {
    float enter=0, leave=1;
    for(uint a=0;a<3;++a) {
        float d=q[a]-p[a];
        if(d==0) {
            if(p[a]<lo[a] || p[a]>hi[a]) enter=2;
        } else {
            float t0=(lo[a]-p[a])/d, t1=(hi[a]-p[a])/d;
            enter=max(enter,min(t0,t1));
            leave=min(leave,max(t0,t1));
        }
    }
    return enter<=leave;
}
uint outlet(Config c,float3 p,float3 impact,float3 q) {
    for(uint j=c.sources;j<c.boxes;++j) {
        FlowBox f=flows[j];
        float3 center=float3(f.cx,f.cy,f.cz), size=float3(f.sx,f.sy,f.sz);
        if(f.axis!=0) return any(q<center) || any(q>size) ? 2:0;
        float3 lo=center-.5*size, hi=center+.5*size;
        if(crossesBox(p,impact,lo,hi) || crossesBox(impact,q,lo,hi)) return 1;
    }
    return 0;
}
// Integrate the dominant axis of a separable linear hat analytically.
// Quadrature on the two transverse marginals keeps oblique cuts
// symmetric, including a half-space through the centre.
float accessible(float d,float3 normal) {
    float3 n=abs(normal);
    if(n.y>n.x) n=n.yxz;
    if(n.z>n.x) n=n.zyx;
    float sum=0;
    for(int j=-1;j<=1;j++) for(int k=-1;k<=1;k++) {
        float t=clamp((d+.70710678*(j*n.y+k*n.z))/max(1.e-6,n.x),-1.,1.);
        float cap=.5*(1.-abs(t))*(1.-abs(t));
        sum+=(j==0 ? 4.:1.)*(k==0 ? 4.:1.)*(t<0 ? cap:1.-cap);
    }
    return sum/36.;
}
// Euclidean projection onto both contact half-spaces. Check the
// single active sets first. If both are required, invert the Gram
// matrix of the unit normals. Closing parallel walls have no feasible
// normal speed, so follow their mid-plane until the edge is clear.
float3 constrainedVelocity(float3 v,float3 n,float3 u,float3 m,float3 w) {
    float a=dot(n,u-v), b=dot(m,w-v);
    float t=clamp(dot(n,m),-1.,1.);
    if(t*max(0.,a)>=b) return v+n*max(0.,a);
    if(t*max(0.,b)>=a) return v+m*max(0.,b);
    float det=1.-t*t;
    if(det<=1.e-6) return v+n*(t<0 ? .5*(a-b) : max(a,b));
    return v+((a-t*b)*n+(b-t*a)*m)/det;
}
// Point-query coordinates are dead once the wall field has been
// sampled. Use two entries per cell for the outgoing and incoming
// rates until the next particle gather.
float transferRate(uint i,uint j) {
    float d=forced[i].w-forced[j].w;
    return d*(d>0 ? min(positions[3*i],positions[3*j+1])
                  : min(positions[3*i+1],positions[3*j]));
}
// A saturated cell can pass flow to atmosphere without accumulating
// water. Follow each axial column to the next compression, deficit or
// boundary. Only the nearest donor can spend a given outlet's capacity.
// A column admits at most its narrowest open area times one cell depth.
// Four unit markers occupy half a control volume.
bool occupied(uint i) { return whole[11*i+10]>=16384; }

float exchangeFlux(uint i,uint j,int3 y,uint a,int side,float open,bool wet,float dt) {
    if(open<=0) return 0;
    float request=positions[3*i]*forced[i].w;
    float local=wet ? transferRate(i,j) : 0.;
    if(request<=local || request<=0 || (wet && forced[j].w!=0)) return open*local;
    float throat=open;
    while(wet) {
        uint prev=j;
        y[a]+=side;
        j=locate(y);
        if(j==none || initial[j].w<0) return open*local;
        throat=min(throat,1-coverage[faceIndex(side>0 ? j:prev,a)]);
        if(throat<=0) return open*local;
        wet=occupied(j);
        if(wet && forced[j].w!=0) return open*local;
    }
    return open*local+throat*max(0.,min(1./dt,request)-local);
}
// Dimensionless conductance of the wall part of one diffusion link.
float wallLink(uint i,float open,float h) {
    return (1.-open)/max(.5,distanceField[i]/h);
}
[shader("compute")]
[numthreads(128,1,1)]
void liquid_step(uint3 tid:SV_DispatchThreadID) {
    Config c=config[0];
    uint i=tid.x;
    if(i>=c.count) return;
    if(c.op==14) { filled[2*i]=filled[2*i+1]=0; return; }
    if(c.op==15) { account(c,i); return; }
    if(c.op==0) {
        for(uint a=0;a<11;a++) {
            whole[11*i+a]=0;
            fractionBits[11*i+a]=0;
        }
        return;
    }
    if(c.op==1 || c.op==6) {
        float3 p=particles[2*i].xyz, v=particles[2*i+1].xyz;
        float3 transport=0;
        float mixing=0;
        float mass=particles[2*i].w;
        if(mass==0) {
            if(c.op==6) for(uint axis=0;axis<3;++axis) positions[3*i+axis]=p[axis];
            return;
        }
        // Air carries area, spray carries water. Neither deposits into FLIP.
        float age=particles[2*i+1].w;
        bool air=mass<0;
        if(c.op==1 && (air || age>0)) return;
        float3 incidentVelocity=0, preProjection=0;
        float approach=0;
        // A negative face is half a cell below its owning centre.
        for(uint a=0;a<4;a++) {
            if(a==3 && c.op==6) break;
            float3 x=p/c.h;
            if(a<3) x[a]+=.5;
            int3 lo=int3(floor(x));
            float3 t=x-float3(lo);
            float total=0, pic=0, delta=0, buried=0;
            uint mask=(blocked[i]>>(8*a))&255u;
            bool visible=false, deposited=false;
            // Differentiate the normalized visible interpolant. The centre
            // density uses its physical kernel volume (accounted for in op 2).
            float support=1;
            float3 gradient=0;
            // Clipping moves the weighted centroid. Centre the affine
            // prediction there so its contribution sums to zero.
            float3 centroid=t;
            if(mask!=0 && a<3) {
                support=0;
                centroid=0;
                for(uint k=0;k<8;++k) {
                    if((mask&(1u<<k))!=0) continue;
                    float3 b=float3(k&1,(k>>1)&1,k>>2);
                    float3 w=lerp(1-t,t,b);
                    support+=w.x*w.y*w.z;
                    centroid+=b*(w.x*w.y*w.z);
                    gradient+=(2*b-1)*w.yzx*w.zxy;
                }
                if(support>0) centroid/=support;
            }
            float3 slope=0;
            uint owner=none;
            float nearest=0;
            uint row=9*i+3*a;
            if(c.apic!=0 && c.op==1 && a<3)
                slope=float3(affine[row],affine[row+1],affine[row+2]);
            for(uint k=0;k<8;k++) {
                int3 b=int3(k&1,(k>>1)&1,k>>2);
                uint j=locate(lo+b);
                if(j==none) continue;
                float3 w=lerp(1-t,t,float3(b));
                float weight=w.x*w.y*w.z;
                total+=weight;
                if((mask&(1u<<k))!=0 || support==0) continue;
                weight/=support;
                if(c.op==1) {
                    if(a==3 && weight>nearest) {
                        nearest=weight;
                        owner=j;
                    }
                    // Rejoined spray may weigh only a few fixed-point units.
                    // Momentum must use exactly the mass that reaches the face.
                    float units=round(weight*mass*17592186044416.)/4294967296.;
                    visible=visible || weight>0;
                    deposited=deposited || units>0;
                    deposit(11*j+3+a,units);
                    if(a<3) {
                        float face=v[a];
                        if(c.apic!=0) face+=dot(slope,float3(b)-centroid);
                        deposit(11*j+a+(face<0 ? 7:0),abs(face)*units);
                    }
                } else {
                    float3 derivative=((2*float3(b)-1)*w.yzx*w.zxy-weight*gradient)/support;
                    if((mass>0 && age==0 && amount(11*j+3+a)==0) ||
                       (uint(projected[j].w)&(1u<<a))!=0) {
                        // APIC differentiates the same extension as PIC,
                        // including stencil corners with zero weight.
                        if(c.apic!=0) {
                            float incident=v[a]+float3(c.gx,c.gy,c.gz)[a]*c.dt;
                            slope+=incident*derivative;
                        }
                        buried+=weight;
                        continue;
                    }
                    // Staggered form of the approaching-neighbour sum:
                    // retain converging differences and suppress expansion.
                    float dv=v[a]-initial[j][a];
                    if(c.types!=0 && !air && age==0) {
                        // APIC deposits the affine prediction, FLIP the
                        // centre velocity. Their residuals against the
                        // incident face mean give the mixing work.
                        float residual=dv;
                        if(c.apic!=0)
                            residual+=dot(float3(affine[row],affine[row+1],affine[row+2]),float3(b)-centroid);
                        mixing+=.5*weight*residual*residual;
                    }
                    if(amount(11*j+3+a)>0)
                        approach+=weight*(abs(dv)+dv*(2.*float(b[a])-1.));
                    incidentVelocity[a]+=weight*initial[j][a];
                    preProjection[a]+=weight*forced[j][a];
                    // Gradient of the same trilinear face interpolant as PIC.
                    if(c.apic!=0)
                        slope+=projected[j][a]*derivative;
                    pic+=weight*projected[j][a];
                    delta+=weight*mac[faceIndex(j,a)];
                }
            }
            // The largest visible hat weight selects the closest
            // accessible centre even when a wall masks the nearest
            // lattice point. Threshold only after summing all parcels.
            if(owner!=none) deposit(11*owner+10,4096.*mass);
            if(visible && !deposited) InterlockedOr(failed[0],4u);
            if(total<.999) InterlockedOr(failed[0],2u);
            if(c.op==6) {
                // A buried stencil can see both sides of a thin sheet.
                // The parcel itself supplies the incident extension on
                // its side. No pressure impulse acts inside the solid.
                if(support==0) buried=1;
                if(buried>0) {
                    incidentVelocity[a]+=buried*v[a];
                    float g=float3(c.gx,c.gy,c.gz)[a]*c.dt;
                    preProjection[a]+=buried*(v[a]+g);
                    pic+=buried*(v[a]+g);
                    delta+=buried*g;
                }
                transport[a]=pic;
                if(c.apic!=0) {
                    v[a]=pic;
                    for(uint axis=0;axis<3;++axis) affine[row+axis]=slope[axis];
                } else {
                    v[a]+=delta;
                }
            }
        }
        if(c.op==1) return;
        // Transfer unresolved momentum at the gravity-capillary
        // critical damping rate of the shortest grid wave. Its wave
        // vector reaches the Nyquist limit on all three axes. One rate
        // keeps the FLIP residual from driving centre-of-mass motion.
        float kWave=sqrt(3.)*3.14159265/c.h;
        float omega=sqrt(kWave*(length(float3(c.gx,c.gy,c.gz))+.072*kWave*kWave/c.density));
        float retention=exp(-2.*c.dt*omega-9.8696044*c.diffusion);
        if(c.apic==0 && !air && age==0)
            // Use the deposited mean. The wall extension in the
            // pressure increment is a boundary impulse, not mixing.
            v-=(1.-retention)*(particles[2*i+1].xyz-incidentVelocity);
        // One-ring free-surface stencil. Reflect fill at solids so a
        // submerged wall is not an air interface.
        int3 center=int3(round(p/c.h));
        uint row=locate(center);
        if(row==none) { InterlockedOr(failed[0],2u); return; }
        float fill=saturate(initial[row].w/32768.);
        float3 grad=0, g=float3(c.gx,c.gy,c.gz);
        float neighbours=0, connected=0, compression=0;
        float3 shearRate=0;
        float3 convexity=0;
        for(uint k=0;k<6;k++) {
            uint axis=k/2;
            int3 y=center;
            float sign=(k&1)!=0 ? 1. : -1.;
            y[axis]+=int(sign);
            uint j=locate(y);
            float other=fill;
            if(j!=none && initial[j].w>=0) {
                float open=1-coverage[faceIndex(sign>0 ? j : row,axis)];
                other=lerp(fill,saturate(initial[j].w/32768.),open);
                if(initial[j].w>=16384) {
                    connected+=open;
                    // Use the opposing MAC faces in the same wet cell.
                    // Count each compressive axis once.
                    if(sign>0 && fill>=.5) {
                        float closing=max(0.,initial[row][axis]-initial[j][axis]);
                        compression+=open*closing*closing;
                        // Transverse velocity jumps also stretch entrained
                        // air. Count each link once and remove the axial
                        // term that was already tested for compression.
                        float3 jump=open*(initial[row].xyz-initial[j].xyz);
                        if(axis==0) shearRate.yz+=jump.zy;
                        if(axis==1) shearRate.xz+=jump.zx;
                        if(axis==2) shearRate.xy+=jump.yx;
                    }
                }
            }
            grad[axis]+=.5*sign*(fill-other);
            neighbours+=other;
            convexity[axis]+=fill-other;
        }
        float slope=length(grad);
        float3 normal=grad/max(.001,slope);
        float smoothFill=.5*fill+neighbours/12.-dot(grad,p/c.h-float3(center));
        float3 carried=particles[2*i+1].xyz;
        float3 relative=carried-incidentVelocity;
        // Integrate pressure and body acceleration together. In a
        // hydrostatic column these kicks cancel, including in the drift.
        // Backward Euler has already integrated viscous displacement.
        if(!air && age==0) transport-=.5*(transport-preProjection+g*c.dt);
        float outward=dot(relative,normal);
        float emission=0;
        float3 kick=0;
        float breakup=0;
        if(air) {
            // A dry sample without support has vented. Otherwise project
            // foam to the half-fill contour along the outward gradient.
            bool bubble=smoothFill>.57 || (slope<.06 && fill>.5);
            age=(abs(age)+c.dt)*(bubble ? -1. : 1.);
            if(bubble) {
                // Drag relaxes the parcel toward PIC. Exponential integration
                // keeps the same response as pressure subdivisions change.
                float follow=1.-exp(-24.*c.drag*c.dt);
                transport=lerp(carried,transport,follow)-c.buoyancy*g*c.dt;
                v=transport;
            } else if(slope>.06 && smoothFill>.04) {
                // Projection is a geometric correction, not momentum to
                // carry back into the water on re-submergence.
                v=transport;
                transport+=normal*clamp((smoothFill-.47)/slope,-.35,.35)*c.h/c.dt;
            } else mass=-1.e-20;
            mass*=exp2(-c.dt/.65);
        } else if(age>0) {
            // Quadratic sphere drag against still air. The semi-implicit
            // denominator cannot reverse even a very small drop.
            float radius=c.h*pow(.02984155*mass,1./3.);
            float3 freeV=carried+g*c.dt;
            v=freeV/(1.+c.dt*.375*.47*1.225*length(freeV)/(radius*c.density));
            transport=.5*(carried+v);
            // An inward drop can land on a thin sheet whose peak fill
            // never reaches the upper edge of the launch band.
            age=smoothFill>.48 && (outward<=0 || smoothFill>.8) ? 0. : age+c.dt;
        } else if(c.types!=0 && connected>=1) {
            // Measure kinetic head in cell heights. Capillary waves give a
            // velocity scale even in zero gravity. The tangential trace of
            // -H(fill)/|grad(fill)| estimates convex curvature in grid units.
            float scale2=length(g)*c.h+.072/(c.density*c.h);
            float ke=potential(.5*dot(carried,carried)/scale2,c.energyMin,c.energyMax);
            bool surface=slope>.06 && smoothFill<1.;
            float curvature=surface ? dot(convexity,1.-normal*normal)/slope : 0.;
            // In the interior a breaking wave can fragment trapped air
            // even where the fill gradient vanishes. Use the compressive
            // speed across a cell, excluding uniform translation.
            // Symmetrize transverse differences to exclude rigid spin
            // in the interior. Use only the normal terms at interfaces.
            if(connected>=6) compression+=.25*dot(shearRate,shearRate);
            float strain=connected>=4 ? sqrt(compression) : 0.;
            // A centred band extends a cell on each side of the
            // marker. Reconstruct its end-to-end closing speed.
            approach=max(approach,2.*strain);
            float crest=surface ? potential(8.*curvature,c.crestMin,c.crestMax) : 0.;
            float trapped=potential(16.*approach/sqrt(scale2),c.airMin,c.airMax);
            float activity=ke*(c.airRate*trapped+c.crestRate*crest);
            float energy=.5*dot(relative,relative);
            float dissipation=mixing*(c.apic!=0 ? 1. : 1.-retention*retention);
            float outwardWork=min(dissipation,.5*pow(max(0.,outward),2.)*
                                  (c.apic!=0 ? 1. : 1.-retention*retention));
            // Reserve the outward share for spray.
            // For child fraction f, equal/opposite recoil costs
            // .5*f/(1-f)*kick^2 per unit donor mass.
            float fraction=1./64.;
            float drop=c.h*pow(.02984155*mass*fraction,1./3.);
            float available=outwardWork/fraction;
            // Eight equal fragments maximize surface area for this
            // packet. Reserve that worst case before sampling sizes.
            float separation=2.*3.*.072/(drop*c.density)+length(g)*drop;
            // A coherent stretching inlet also has relative motion.
            // Require dynamic pressure above Laplace pressure at the
            // prospective drop scale before concentrating that energy.
            float weber=c.density*outward*outward*drop/.072;
            bool unstable=weber>4.;
            if((c.types&1)!=0 && surface && unstable && mass>.25 && activity>0 && outward>0 &&
               smoothFill<.72 && available>separation) {
                // Weber excess gives the fraction of dynamic pressure left
                // after capillarity. Tangential slip broadens a sheared rim.
                float shear=saturate(1.-outward*outward/(2.*energy));
                breakup=(1.-4./weber)*(.5+.5*shear)*saturate(activity/40.);
                // Check the sampled neck before ranking impulses. A larger
                // kick with less shear may fail to form a viable droplet.
                float released=sqrt(breakup)*drift[8*c.count+i];
                float critical=4./weber;
                if(released>critical*critical*critical)
                    // Limit the launch speed to the local separating flow.
                    kick=normal*min(outward,sqrt(2.*(1.-fraction)*(available-separation)));
            }
            // A stretching jet must overcome surface tension to draw air.
            float radius=c.h*pow(.02984155*mass,1./3.);
            float work=3.*.072/(radius*c.density)+length(g)*radius;
            // Retain the interface side of this individual event.
            bool entrain=surface && max(energy,.125*approach*approach)>work;
            if((c.types&6)!=0 && activity>0 && (entrain || strain*strain>scale2/64.)) {
                // Swept volume divided by cell width gives the entrained
                // patch. The nominal sampling rates refer to a fully active
                // collapse (40) or a breaking crest (200). Only tangential
                // and inward relaxation losses can fund new air area.
                float volumeWater=mass*.125*c.h*c.h*c.h;
                float dissipated=(dissipation-outwardWork)*c.density*volumeWater;
                // Fragmentation saturates once the inflow sweeps a
                // marker radius in a capillary-gravity response time.
                float inward=min(sqrt(work),max(-outward,0.)+.5*approach);
                float flux=volumeWater*inward*c.dt/(c.h*c.h);
                emission=min(dissipated/(4.*.072),flux*saturate(activity/80.));
            }
        }
        if(c.types!=0) {
            uint slot=3*c.count+5*i;
            drift[slot]=emission*(smoothFill>.57 ? -1. : 1.);
            for(uint a=0;a<3;a++) drift[slot+1+a]=kick[a];
            drift[slot+4]=any(kick!=0) ? breakup : 0;
        }
        // Collision projection can expose any of the incoming, advective
        // or updated velocities. Bound all three at this interval.
        InterlockedMax(failed[3],asuint(max(length(carried),max(length(transport),length(v)))));
        // Carry FLIP momentum but advect along the projected grid field.
        for(uint a=0;a<3;a++) drift[3*i+a]=transport[a];
        for(uint a=0;a<3;a++) positions[3*i+a]=p[a];
        particles[2*i]=float4(p,mass);
        particles[2*i+1]=float4(v,age);
        return;
    }
    if(c.op==9 || c.op==10) {
        if(particles[2*i].w==0) return;
        float3 start=float3(positions[3*i],positions[3*i+1],positions[3*i+2]);
        float3 contact=start;
        float3 transport=float3(drift[3*i],drift[3*i+1],drift[3*i+2]);
        // Sweep only between accepted contact poses. An intermediate
        // trajectory endpoint can cross a closed domain face before
        // projection returns it to the fluid side.
        float3 previous=particles[2*i].xyz+max(0.,c.elapsed-c.contactDt)*transport;
        float3 impact=start;
        float3 offset=float3(distanceField[3*i],distanceField[3*i+1],distanceField[3*i+2]);
        float3 n=float3(normals[3*i],normals[3*i+1],normals[3*i+2]);
        // Do not create water inside a solid by projecting a buried
        // source to its outside. Only the clearance shell can slide.
        if(c.fieldCount!=0 && distanceField[10*c.count+i]<0) {
            particles[2*i]=float4(0,0,0,0);
            return;
        }
        if(any(n!=0) || any(offset!=0)) {
            contact+=offset;
            uint j=3*(c.count+i), k=j+3*c.count;
            float3 m=float3(distanceField[j],distanceField[j+1],distanceField[j+2]);
            float3 w=float3(distanceField[k],distanceField[k+1],distanceField[k+2]);
            float3 u=speedAt(i);
            // A chord to the projected endpoint cuts the corner before
            // impact. Split the sweep where relative motion first meets
            // the moving clearance plane, then follow the wall.
            float after=distanceField[9*c.count+i];
            impact-=transport*clamp(after,0.,min(c.elapsed,c.contactDt));
            particles[2*i+1].xyz=constrainedVelocity(particles[2*i+1].xyz,n,u,m,w);
            transport=constrainedVelocity(transport,n,u,m,w);
            // Rebase the trajectory only at an impact. Subdivision must
            // not accumulate position rounding on a free flight.
            particles[2*i].xyz=contact-c.elapsed*transport;
        }
        uint exitKind=outlet(c,previous,impact,contact);
        if(exitKind!=0) {
            // Inactive slots retain their exit classification and water
            // weight for deterministic host reduction before compaction.
            particles[2*i]=float4(float(exitKind),max(0.,particles[2*i].w),0,0);
            return;
        }
        if(c.op==10) {
            float3 target=particles[2*i].xyz+min(c.dt,c.elapsed+c.contactDt)*transport;
            for(uint a=0;a<3;a++) {
                drift[3*i+a]=transport[a];
                positions[3*i+a]=target[a];
            }
        } else particles[2*i].xyz=contact;
        return;
    }
    uint r=3*(i/512);
    int3 x=int3(keys[r],keys[r+1],keys[r+2])+int3(i&7,(i>>3)&7,(i>>6)&7);
    if(c.op==8) {
        for(uint a=0;a<3;a++) positions[3*i+a]=float(x[a])*c.h;
        return;
    }
    if(c.op==2) {
        float4 field=float4(0,0,0,amount(11*i+6));
        for(uint a=0;a<3;a++) {
            float mass=amount(11*i+3+a);
            field[a]=mass>0 ? (amount(11*i+a)-amount(11*i+7+a))/mass : 0;
        }
        // Integrate the separable hat over the accessible marker
        // region. A corner clips two or three independent axes. Each
        // sign-changing edge locates its own solid intersection.
        float distance=distanceField[i];
        if(distance<=0) field.w=-1;
        else if(field.w>0 && field.w<32768. && distance<1.22*c.h) {
            float3 nearest=float3(normals[3*i],normals[3*i+1],normals[3*i+2]);
            float fraction=1.;
            bool cut=false;
            for(uint a=0;a<3;a++) {
                float axis=1.;
                for(int side=-1;side<=1;side+=2) {
                    int3 y=x; y[a]+=side;
                    uint j=locate(y);
                    if(j==none || distanceField[j]>0) continue;
                    float3 n=float3(normals[3*j],normals[3*j+1],normals[3*j+2]);
                    // Each plane belongs to its dominant axis, with
                    // deterministic ties. Extrapolate from the buried
                    // neighbour since a different wall may be nearer here.
                    float3 w=abs(n);
                    uint major=w.x>=max(w.y,w.z) ? 0 : (w.y>=w.z ? 1:2);
                    if(a!=major || side*n[a]>=0) continue;
                    float depth=distanceField[j]/c.h-side*n[a];
                    axis-=1.-accessible(max(depth,distance/c.h)-.22,n);
                    cut=true;
                }
                fraction*=max(0.,axis);
            }
            if(!cut) fraction=accessible(distance/c.h-.22,nearest);
            field.w=fraction>0 ? min(32768.,field.w/fraction) : 32768.;
        }
        initial[i]=field;
        forced[i]=field;
        return;
    }
    float4 u=initial[i];
    if(c.op==20) {
        // Gather the transpose of the wall terms in the implicit solve.
        // A covered face participates in two staggered links per tangent,
        // each with fluid on either side. Store sum(K*u), sum(K) per
        // covered sample so the collider can evaluate K*(u-v_wall)
        // with the individual hit velocity, arm and receiver.
        for(uint axis=0;axis<3;axis++) {
            uint f=faceIndex(i,axis);
            float b=coverage[f];
            if(b<=0) continue;
            for(uint t=1;t<=2;t++) {
                uint a=(axis+t)%3;
                float2 pair=0;
                for(int side=0;side<=1;side++) {
                    int3 right=x,other=x;
                    right[a]+=side;
                    other[a]+=2*side-1;
                    int3 left=right;
                    left[axis]--;
                    uint r=locate(right), l=locate(left), adj=locate(other);
                    if(r==none || l==none || adj==none) continue;
                    float d=coverage[faceIndex(adj,axis)];
                    for(uint k=0;k<2;k++) {
                        uint m=k==0 ? r:l, n=k==0 ? l:r;
                        if(initial[m].w<0 || coverage[faceIndex(m,a)]>=1) continue;
                        float open=initial[n].w<0 ? 0. : 1.-max(b,d);
                        float mass=amount(11*m+3+a)*c.density*c.h*c.h*c.h/32768.;
                        float coefficient=mass*c.diffusion*wallLink(m,open,c.h)/(16.*(b+d));
                        pair+=coefficient*float2(forced[m][a],1.);
                    }
                }
                uint slot=4*f+2*(t-1);
                positions[slot]=pair.x;
                positions[slot+1]=pair.y;
            }
        }
        return;
    }
    if(c.op==17 || c.op==18) {
        // Backward Euler on each MAC component. Every link joins opposite
        // colours, so a pass can update its own faces in place. Weight the
        // conductance by shared liquid mass: a nearly empty face cannot
        // exert a full-cell impulse on the bulk.
        if(u.w<0 || uint((x.x^x.y^x.z)&1)!=c.op-17) return;
        float3 sum=0, degree=0;
        for(uint k=0;k<6;k++) {
            uint axis=k/2;
            int3 y=x; y[axis]+=(k&1)!=0 ? 1:-1;
            uint j=locate(y);
            if(j==none) continue;
            uint owner=(k&1)!=0 ? j:i;
            float link=1-coverage[faceIndex(owner,axis)];
            for(uint a=0;a<3;a++) {
                float mass=amount(11*i+3+a);
                if(mass<=0 || coverage[faceIndex(i,a)]>=1) continue;
                // A thin sheet can cover the shared edge without
                // burying either centre. Split shear between the wall
                // and the connected liquid. Air contributes no shear.
                float open=initial[j].w<0 ? 0. : link;
                if(a!=axis) {
                    int3 other=(k&1)!=0 ? y:x;
                    other[a]-=1;
                    uint side=locate(other);
                    if(side==none) continue;
                    uint patch=faceIndex(owner,axis), adjacent=faceIndex(side,axis);
                    float b=coverage[patch], d=coverage[adjacent];
                    open=min(open,1-d);
                    if(b+d>0) {
                        float wallWeight=wallLink(i,open,c.h);
                        degree[a]+=wallWeight;
                        // Each covered sample on either side of this MAC
                        // location contributes equally to the wall target.
                        uint offset=((a+3-axis)%3)*(c.cells/512)*face_slots;
                        float flux=(b>0 ? b*wallSpeed[patch+offset] : 0.)
                                  +(d>0 ? d*wallSpeed[adjacent+offset] : 0.);
                        float target=flux/(b+d);
                        sum[a]+=wallWeight*target;
                    }
                }
                float aperture=min(open,1-max(coverage[faceIndex(i,a)],coverage[faceIndex(j,a)]));
                float w=aperture*min(1.,amount(11*j+3+a)/mass);
                degree[a]+=w;
                sum[a]+=w*forced[j][a];
            }
        }
        float3 next=(u.xyz+c.diffusion*sum)/(1.+c.diffusion*degree);
        // Optimal red-black SOR for the full six-link spectral bound.
        float r=6.*c.diffusion/(1.+6.*c.diffusion);
        float omega=2./(1.+sqrt(1.-r*r));
        forced[i].xyz=lerp(forced[i].xyz,next,omega);
        return;
    }
    if(c.op==3) {
        float3 velocity=forced[i].xyz+float3(c.gx,c.gy,c.gz)*c.dt;
        if(c.fieldCount>0 && u.w>=0)
            velocity+=evaluateFields(c.fieldCount,float3(x)*c.h,u.xyz,0,0,0,0,c.dt);
        // Air can occupy the missing fraction of a surface cell. Treat
        // that deficit as air, not a request to draw water into the cell.
        float excess=u.w/32768.-1.;
        if(excess<0 && u.w>=0 && occupied(i)) {
            for(int k=0;k<6;k++) {
                int3 y=x; y[k/2]+=(k&1)!=0 ? 1:-1;
                uint j=locate(y);
                if(j!=none && initial[j].w>=0 && !occupied(j) &&
                   coverage[faceIndex((k&1)!=0 ? j:i,k/2)]<1) excess=0;
            }
        }
        forced[i]=float4(velocity,excess);
        return;
    }
    // One full cell carries eight unit markers deposited at scale 4096.
    bool wet=u.w>=0 && occupied(i);
    if(c.op==16) {
        // Limit the diffusive correction to the range of connected cells.
        // Sum incoming and outgoing separately so a neighbour reducing
        // its flux cannot create a new extremum. Dry cells accept
        // excess at zero compression.
        positions[3*i]=positions[3*i+1]=0;
        if(!wet) return;
        float2 span=0, total=0;
        for(uint k=0;k<6;++k) {
            int3 y=x; y[k/2]+=(k&1)!=0 ? 1:-1;
            uint j=locate(y);
            if(j==none || initial[j].w<0) continue;
            float open=1-coverage[faceIndex((k&1)!=0 ? j:i,k/2)];
            if(open<=0) continue;
            float other=(occupied(j)) ? forced[j].w : 0.;
            float d=forced[i].w-other;
            float2 amount=max(0.,float2(d,-d));
            span=max(span,amount);
            total+=open*amount;
        }
        float rate=.5*sqrt((length(float3(c.gx,c.gy,c.gz))+.072/(c.density*c.h*c.h))/c.h);
        // A full cell has no space to take its neighbour's excess.
        // Limit each direction by its own available volume before
        // sharing the smaller admissible rate across each face.
        float fill=saturate(u.w/32768.);
        span=min(span,float2(fill,1.-fill));
        if(total.x>0) positions[3*i]=min(rate,span.x/(c.dt*total.x));
        if(total.y>0) positions[3*i+1]=min(rate,span.y/(c.dt*total.y));
        return;
    }
    // Unilateral projection: diverging parcels may separate at zero
    // pressure. Starting from the unconstrained multigrid solution, solve
    // each coordinate with its lower bound, propagating changed pressures
    // through the same stencil. Neighbours have opposite checkerboard parity.
    if(c.op==19) {
        // Save this once. Applying a trial pressure replaces projected.w
        // with ghost bits, while the compatible RHS survives every trial.
        wall[faceIndex(i,0)]=rhs[i]-c.h*projected[i].w;
        return;
    }
    if(c.op==13) {
        if(!wet) return;
        // Measure actual, aperture-weighted flux after projection. Positive
        // divergence at zero pressure is separation, not compression.
        float div=0;
        for(uint a=0;a<3;++a) {
            int3 y=x;
            y[a]+=1;
            uint j=locate(y);
            if(j==none) return;
            div+=volume[faceIndex(j,a)]-volume[faceIndex(i,a)];
        }
        float discarded=wall[faceIndex(i,0)];
        float error=(div-discarded)/c.h-expansion[i];
        InterlockedMax(failed[1],asuint(pressure[i]>0 ? abs(error) : max(0.,-error)));
        InterlockedMax(failed[2],asuint(abs(discarded)/c.h));
        return;
    }
    if(c.op>=11) {
        if(!wet || uint((x.x^x.y^x.z)&1)!=c.op-11) return;
        float source=rhs[i]/c.h;
        float residual=source*c.density*c.h*c.h/c.dt;
        float diagonal=0;
        for(uint k=0;k<6;++k) {
            int3 y=x;
            y[k/2]+=(k&1)!=0 ? 1:-1;
            uint j=locate(y);
            if(j==none) continue;
            float w=apertureField[faceIndex((k&1)!=0 ? j:i,k/2)];
            diagonal+=abs(w);
            if(w>0) residual+=w*pressure[j];
        }
        pressure[i]=diagonal>0 ? max(0.,residual/diagonal) : 0;
        return;
    }
    if(c.op==5) {
        // The rigid boundary receives the full interval impulse.
        // Use the same duration for its work budget. The incident
        // finite-volume column has mass rho*A*h.
        expansion[i]+=pressure[i]*c.duration/(c.density*c.h*c.h);
        return;
    }
    if(c.op==7) {
        float3 v=forced[i].xyz;
        float3 before=u.xyz;
        uint ghosts=0;
        for(uint a=0;a<3;a++) {
            int3 y=x; y[a]-=1;
            uint j=locate(y);
            uint f=faceIndex(i,a);
            // A face buried in a wall has no pressure degree of freedom.
            // Preserve its deposited tangential velocity, without extending
            // the pressure impulse into the solid or scaling up open faces.
            if(coverage[f]>=1) v[a]=wallSpeed[f];
            else if(u.w<0) v[a]=speedAt(i)[a];
            else if(j!=none && initial[j].w<0) v[a]=speedAt(j)[a];
            else {
                float dp=pressure[i]-(j==none ? 0 : pressure[j]);
                dp*=abs(apertureField[f])/(1-coverage[f]);
                v[a]-=dp*c.dt/(c.density*c.h);
                // The column samples whole-face flux. Markers sample the
                // open part and extend the exterior flow into the blocked part.
                volume[f]=lerp(v[a],wallSpeed[f],coverage[f]);
                if(coverage[f]>0 && j!=none) {
                    uint near=distanceField[i]<distanceField[j] ? i : j;
                    float3 n=float3(normals[3*near],normals[3*near+1],normals[3*near+2]);
                    uint outer=locate(x+int3(round(n)));
                    // Extend both time levels. Otherwise FLIP adds the
                    // exterior shear as a fresh impulse every substep.
                    if(outer==none || amount(11*outer+3+a)<=0) outer=i;
                    before[a]=lerp(before[a],initial[outer][a],coverage[f]);
                    float outside=forced[outer][a];
                    v[a]=lerp(v[a],outside,coverage[f]);
                }
                continue;
            }
            // The closing-work limiter samples the column after recoil.
            volume[f]=v[a];
            if(u.w<0 && j!=none && initial[j].w<0) ghosts|=1u<<a;
            else if(u.w<0 || (j!=none && initial[j].w<0)) {
                uint solid=u.w<0 ? i : j;
                float3 n=float3(normals[3*solid],normals[3*solid+1],normals[3*solid+2]);
                float3 slip=forced[i].xyz-speedAt(solid);
                v[a]=forced[i][a]-n[a]*dot(n,slip);
            }
        }
        // The pressure solve has finished with its MAC scratch.
        for(uint a=0;a<3;a++) mac[faceIndex(i,a)]=v[a]-before[a];
        projected[i]=float4(v,float(ghosts));
        return;
    }
    // A wet-air face terminates at atmospheric pressure. The graph
    // represents a Dirichlet face with negative signed opening.
    float div=0;
    float redistribution=0;
    for(uint a=0;a<3;a++) {
        int3 y=x; y[a]-=1;
        uint j=locate(y);
        uint f=faceIndex(i,a);
        float mass=j==none ? 0 : initial[j].w;
        bool solid=u.w<0 || mass<0;
        float w=solid ? 0 : 1-coverage[f];
        bool otherWet=mass>=0 && j!=none && occupied(j);
        // The two deposits straddling an interface share a linear
        // hat. Their sum measures column length from half a cell behind
        // the wet centre. Use a connected full sample to cancel the
        // transverse wall footprint. For an isolated layer use the
        // accessible fraction reconstructed at the two centres.
        float distance=1.;
        if(w>0 && wet!=otherWet) {
            float column=(u.w+mass)/32768.;
            int3 back=x;
            back[a]+=wet ? 1 : -2;
            uint deeper=locate(back);
            if(deeper!=none && initial[deeper].w>16384 &&
               coverage[faceIndex(wet ? deeper:j,a)]<1) {
                float normalization=amount(11*deeper+6);
                column=(amount(11*i+6)+amount(11*j+6))/normalization;
            }
            // The wet pressure sample owns the half-cell up to the
            // shared MAC face. Only extend its dual volume into air
            // when the reconstructed surface actually passes that face.
            distance=clamp(column,.5,1.);
        }
        // A compressing column carries more than one water volume
        // per cell. Average its excess on the two halves of the dual
        // volume before dividing the pressure impulse by that inertia.
        distance+=.5*(max(0.,u.w/32768.-1.)+max(0.,mass/32768.-1.));
        apertureField[f]=wet!=otherWet ? -w/distance : (wet ? w/distance : 0.);
        mac[f]=wall[f]=0;
        if((x[a]&7)==7) {
            uint high=i/512*face_slots+high_face(a,x[(a==0?1:0)]&7,x[(a==2?1:2)]&7);
            apertureField[high]=0;
            mac[high]=wall[high]=volume[high]=0;
        }
        if(!wet) continue;
        // A fully blocked link can have air beyond a sub-cell slab.
        if(w>0) redistribution+=exchangeFlux(i,j,y,a,-1,w,otherWet,c.dt);
        div-=solid && coverage[f]<1 ? speedAt(j)[a] :
             lerp(wallSpeed[f],forced[i][a],w);
        y[a]+=2;
        j=locate(y);
        if(j==none) { InterlockedOr(failed[0],2u); continue; }
        f=faceIndex(j,a);
        otherWet=occupied(j);
        if(initial[j].w>=0) redistribution+=exchangeFlux(i,j,y,a,1,1-coverage[f],otherWet,c.dt);
        div+=initial[j].w<0 && coverage[f]<1 ? speedAt(j)[a] :
             lerp(forced[j][a],wallSpeed[f],coverage[f]);
    }
    // Exchange excess with neighbours across shared open faces.
    // Opposite contributions cancel exactly in a closed pool. An open
    // column may displace air. Equal volumes split a pair's
    // imbalance equally. Limit explicit diffusion to a convex update.
    expansion[i]=wet ? redistribution : 0;
    rhs[i]=wet ? expansion[i]-div/c.h : 0;
    projected[i].w=rhs[i];
}
