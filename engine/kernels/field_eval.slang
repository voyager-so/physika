// SPDX-License-Identifier: MIT OR Apache-2.0
// Shared analytic evaluator. Only particle receivers use host callbacks and owner IDs.
float3 triple(uint i) { return asfloat(uint3(records[i],records[i+1],records[i+2])); }
float3 vertex(uint i) { return asfloat(uint3(payload[i],payload[i+1],payload[i+2])); }
float3 unit(float3 v) { float l = length(v); return l > 0 ? v/l : float3(0); }
float attenuation(float3 r, float x) {
    if (r.y >= 0 && x > r.y) return 0;
    return pow(1 + max(0., x-r.x), -r.z);
}
// 48-bit Blender LCG, in three limbs to avoid requiring shaderInt64.
uint draw(inout uint3 s) {
    uint a = s.x*0xe66du + 11;
    uint b = s.y*0xe66du + s.x*0xdeecu + (a>>16);
    uint carry = (b < s.y*0xe66du ? 65536u : 0u) + (b>>16);
    uint c = s.z*0xe66du + s.y*0xdeecu + s.x*5 + carry;
    s = uint3(a,b,c) & 65535u;
    return (s.z<<15) | (s.y>>1);
}
float jitter(inout uint3 s, float amplitude) {
    int r = int((draw(s)+1)%128);
    float divisor = 1 + float(draw(s))/2147483648.;
    return float(r>64 ? r : -r)/divisor*amplitude/128;
}
float perlin(uint permutation, float3 p) {
    if (!isfinite(dot(p,p))) return asfloat(0x7fc00000u);
    float3 base = floor(p), d = p-base;
    float sum = 0;
    for (int i=0; i<8; ++i) {
        int h = 0;
        float w = 1;
        float3 q;
        for (int j=0; j<3; ++j) {
            int bit = (i>>j)&1;
            uint index = uint(h + int(fmod(base[j],256.)) + bit)&255;
            h = int((payload[permutation+index/4] >> (8*(index%4)))&255);
            q[j] = d[j]-bit;
            float x = d[j], t = x*x*x*(10+x*(6*x-15));
            w *= bit!=0 ? t : 1-t;
        }
        h &= 15;
        float u = h<8 ? q.x : q.y, v = h<4 ? q.y : (h==12 || h==14 ? q.x : q.z);
        sum += w*(((h&1)!=0 ? -u : u) + ((h&2)!=0 ? -v : v));
    }
    return sum;
}
float octaves(uint perm, float3 p) {
    return (4*perlin(perm,p)+2*perlin(perm,p*2)+perlin(perm,p*4))/7;
}
float3 segment(float3 a, float3 b) {
    float3 ab = b-a;
    float s = dot(ab,ab);
    return s>0 ? a+ab*saturate(-dot(a,ab)/s) : a;
}
float3 closer(float3 a,float3 b) { return dot(a,a)<=dot(b,b) ? a : b; }
float3 triangle(float3 a,float3 b,float3 c) {
    float3 ab=b-a, ac=c-a, n=cross(ab,ac);
    float nn=dot(n,n);
    if (nn>0 && dot(cross(ab,-a),n)>=0 && dot(cross(c-b,-b),n)>=0 && dot(cross(-ac,-c),n)>=0)
        return n*(dot(n,a)/nn);
    return closer(segment(a,b),closer(segment(b,c),segment(c,a)));
}
float3 evaluateFields(uint fieldCount,float3 p,float3 v,float3 total,
                      uint mode,uint i,uint count,float dt) {
#ifndef PARTICLE_RECEIVERS
    float3 guided=0;
    float coupling=0;
    float guideWeight=0, coverage=0;
    float3 velocity=v;
    float flowDamping=0;
    p+=vertex(0);
    v*=asfloat(payload[3]);
#endif
    for (uint field=0;field<fieldCount;++field) {
        uint r=field*32;
        uint type=records[r], shape=records[r+1], falloff=records[r+2];
#ifdef PARTICLE_RECEIVERS
        uint lo=records[r+3], hi=records[r+4];
        if ((lo|hi)!=0 && ids[2*i]==lo && ids[2*i+1]==hi) { total=0; break; }
#endif
        if (type==0) continue;
        int side=asint(records[r+5]);
        uint flags=records[r+6], seed=records[r+7];
        uint3 rng=uint3(0x330e,seed&65535,seed>>16);
        float fps=asfloat(records[r+8]), weight=asfloat(records[r+9]);
        float flow=asfloat(records[r+12]), size=asfloat(records[r+13]), noise=asfloat(records[r+14]);
        float3 origin=triple(r+15), axis=triple(r+18);
        uint perm=records[r+27], geo=records[r+28], vertices=records[r+29];
#ifndef PARTICLE_RECEIVERS
        if (type==10 && shape==7) {
            // Surface guide. Triangle positions alternate with vertex velocities.
            float best=3.402823466e38;
            float3 target=0;
            for(uint h=0;h<vertices;h+=6) {
                uint k=geo+3*h;
                float3 a=vertex(k)-p,b=vertex(k+3)-p,c=vertex(k+6)-p;
                float3 d=triangle(a,b,c);
                float distance2=dot(d,d);
                if(distance2>=best) continue;
                float3 n=cross(b-a,c-a);
                float nn=dot(n,n);
                if(nn<=0) continue;
                best=distance2;
                float u=dot(cross(b-d,c-d),n)/nn;
                float t=dot(cross(c-d,a-d),n)/nn;
                target=u*vertex(k+9)+t*vertex(k+12)+(1-u-t)*vertex(k+15);
            }
            if(best<size*size) {
                float influence=1-smoothstep(asfloat(records[r+10]),size,sqrt(best));
                float blend=1-exp(-weight*influence*dt);
                float modeValue=asfloat(records[r+11]);
                if(influence<=0) continue;
                if(modeValue==0) {
                    guideWeight+=influence;
                    guided=lerp(guided,target,influence/guideWeight);
                } else {
                    // Select only in the overlap. Preserve each guide on the
                    // rest of its band so a faint edge cannot take over.
                    float3 selected=target;
                    if(modeValue==2) selected=select(abs(guided)<abs(target),guided,target);
                    if(modeValue==3) selected=select(abs(guided)>abs(target),guided,target);
                    float overlap=coverage*influence;
                    guideWeight=coverage+influence-overlap;
                    guided=(guided*(coverage-overlap)+target*(influence-overlap)+selected*overlap)/guideWeight;
                }
                coverage=max(coverage,influence);
                coupling=max(coupling,blend);
            }
            continue;
        }
#endif
        if (type==13) {
            uint3 dims=uint3(vertex(geo));
            float3 x=(p-origin)/size;
#ifndef PARTICLE_RECEIVERS
            // Parent values live at cell centres. Extend the edge samples
            // through the remaining half cell, up to the actual cage.
            if (any(x<-.5) || any(x>float3(dims)-.5)) continue;
            x=clamp(x,0.,float3(dims-1));
#endif
            if (all(x>=0) && all(x<=float3(dims-1))) {
                uint3 base=uint3(floor(x));
                float3 f=x-float3(base);
                float3 force=0;
                for (uint corner=0;corner<8;++corner) {
                    uint3 bit=uint3(corner,corner>>1,corner>>2)&1u;
                    uint3 cell=min(base+bit,dims-1);
                    float3 w=lerp(1-f,f,float3(bit));
                    uint index=cell.x+dims.x*(cell.y+dims.y*cell.z);
                    force+=vertex(geo+3+3*index)*(w.x*w.y*w.z);
                }
#ifdef PARTICLE_RECEIVERS
                total+=force*(weight*asfloat(records[r+10]));
#else
                guided=force;
                coupling=1-exp(-weight*dt);
#endif
            }
            continue;
        }
        bool points=shape>=3 && shape<=6, curve=shape==8 || shape==10;
        bool pointForce=shape==0 || shape==4;
        uint sources=points ? vertices/2 : 1;
        if (shape==3 && type==5) sources=min(sources,1u);
        for (uint j=0;j<sources;++j) {
            float3 n=axis, delta=p-origin;
            if (points) {
                delta=p-vertex(geo+6*j);
                n=vertex(geo+6*j+3);
            } else if (shape>=7) {
                float best=3.402823466e38;
                bool edge=shape>=9;
                for (uint h=0;h<vertices;h+=edge ? 2 : 3) {
                    uint a0=geo+3*h;
                    float3 a=vertex(a0)-p,b=vertex(a0+3)-p,c=edge ? a : vertex(a0+6)-p;
                    float3 d=edge ? -segment(a-v,b-v) : -triangle(a-v,b-v,c-v);
                    if (dot(d,d)<best) {
                        best=dot(d,d);
                        delta=d-v;
                        n=unit(edge ? a-b : cross(b-a,c-a));
                    }
                }
            } else if (shape==1 || (shape==2 && type==3)) delta-=n*dot(n,delta);
            else if (shape==2) delta=n*dot(n,delta);
            float3 offset=curve ? delta : p-origin;
            float z=dot(n,offset), dist=length(delta);
            if (z*side<0) continue;
            float w=weight*attenuation(triple(r+21),falloff==0 ? dist : abs(z));
            if (falloff==1) w*=attenuation(triple(r+24),length(offset-n*z));
            if (falloff==2) w*=attenuation(triple(r+24),acos(clamp(dot(n,unit(offset)),-1.,1.))*57.29578);
            if (!(w>0)) continue;
#ifdef PARTICLE_RECEIVERS
            if (mode==1) {
                float3 query=(flags&4)!=0 ? p-n*dot(n,p) : p;
                uint a=4*(i*sources+j);
                result[a]=query.x; result[a+1]=query.y; result[a+2]=query.z; result[a+3]=1;
                continue;
            }
#endif
            float strength=asfloat(records[r+10]), damping=asfloat(records[r+11]);
            if (noise>0) {
                strength+=jitter(rng,noise);
                if (type==5 || type==9) damping+=jitter(rng,noise);
            }
            float k=strength*w/fps;
            float3 force=0;
#ifdef PARTICLE_RECEIVERS
            if (type==11 || type==12) {
                uint s=4*(mode==2 ? i*sources+j : field*count+i);
                force=float3(samples[s],samples[s+1],samples[s+2]);
                if (type==12) force=(force/fps-v*flow)*samples[s+3];
                else if ((flags&2)!=0) force-=n*dot(n,force);
                total+=force*(w*strength);
                continue;
            }
#endif
            if (type==10) force=delta/fps;
            if (type==2) force=n*k;
            if (type==1 && dist>0) {
                if ((flags&1)!=0) k=dist<1.192093e-7 ? 0 : k/(dist*dist);
                force=delta*(k/dist);
            }
            if (type==3) {
                if (pointForce) force=unit(cross(n,delta))*(k*dist);
                else {
                    float3 a=curve ? n : axis, tangent=cross(a,offset)*k;
                    force=tangent+cross(a,tangent)*(strength*w)-v;
                }
            }
            if (type==4) force=cross(v,unit(pointForce || shape==1 || shape==5 ? cross(n,delta) : n))*(strength*w);
            if (type==5) {
                total+=(unit(delta)*size-delta)*k-v*(2*damping*sqrt(abs(strength)));
                continue;
            }
            if (type==9) {
                total-=v*(w*(min(strength,2.)*length(v)*fps+min(damping,2.)));
                continue;
            }
            if (type==8) {
                float3 a=(flags&2)!=0 ? p : offset+(curve ? n : axis);
                if (size!=0) a/=size;
                force=float3(octaves(perm,a),octaves(perm,a.yzx),octaves(perm,a.zxy))*k;
            }
#ifdef PARTICLE_RECEIVERS
            total+=force-v*(w*flow);
#else
            total+=force;
            flowDamping+=w*flow;
#endif
        }
    }
#ifdef PARTICLE_RECEIVERS
    return total;
#else
    // Blender limits the sum to one world unit per frame on each axis.
    // Distribute that impulse over the solver's subdivisions.
    float fps=asfloat(payload[4]);
    // Limit the step to the local Flow relaxation time. Scale the whole
    // residual so a cell at terminal speed stays in equilibrium.
    float relaxation=.2*fps*fps*dt*asfloat(payload[3])*flowDamping;
    total=(total-v*flowDamping)/max(1.,relaxation);
    float3 kick=clamp(.2*total,-1.,1.)*(fps*fps*dt);
    return lerp(kick,guided-velocity,coupling);
#endif
}
