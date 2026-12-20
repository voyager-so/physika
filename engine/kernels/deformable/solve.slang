// SPDX-License-Identifier: MIT OR Apache-2.0
struct Params {
    uint passId, start, count, leaves;
    float dt, shell, begin, frac;
    uint wallCount;
    uint vertices, solids;
    uint roundIndex, rounds, nodeLimit, fields;
    uint stride, first;
    float elapsed;
    uint laneWidth;
    float ox,oy,oz;
};
struct Edge { uint a,b; float rest, compliance, initial, duration; uint tensionOnly,c,d; float fraction,projection,limit,maxForce; };
[[vk::binding(0,0)]] StructuredBuffer<Params> args;
[[vk::binding(1,0)]] RWStructuredBuffer<float> pos;
[[vk::binding(2,0)]] RWStructuredBuffer<float> old;
[[vk::binding(3,0)]] RWStructuredBuffer<float> vel;
[[vk::binding(4,0)]] StructuredBuffer<float> weight;
[[vk::binding(5,0)]] StructuredBuffer<Edge> edges;
[[vk::binding(6,0)]] StructuredBuffer<uint> faces;
[[vk::binding(7,0)]] StructuredBuffer<uint> offsets;
[[vk::binding(8,0)]] StructuredBuffer<uint> incident;
struct Bounds { float lx,ly,lz,hx,hy,hz; };
[[vk::binding(9,0)]] StructuredBuffer<uint> order;
[[vk::binding(10,0)]] RWStructuredBuffer<Bounds> tree;
[[vk::binding(11,0)]] RWStructuredBuffer<float> correction;
[[vk::binding(12,0)]] StructuredBuffer<float> dist;
[[vk::binding(13,0)]] StructuredBuffer<float> normal;
[[vk::binding(14,0)]] StructuredBuffer<float> wall;
[[vk::binding(15,0)]] StructuredBuffer<float> pinStart;
[[vk::binding(16,0)]] StructuredBuffer<float> pinEnd;
struct Node {
    float x,y,z,goal,h2;
    float farPin,farSpan,closure; uint partners;
    float anchor,span,compliance; uint chamber,first,end,patchRoot;
};
[[vk::binding(17,0)]] StructuredBuffer<Node> rest;
struct Fabric { float density, stretch, bend, friction, shell, wx, wy, wz;
    float selfGap, selfFriction, entrainment, pressure, ax, ay, az, diffusion; uint backfaceCull; float drag; };
[[vk::binding(18,0)]] StructuredBuffer<Fabric> materials;
[[vk::binding(19,0)]] StructuredBuffer<uint> owner;
float3 restAt(uint i) { return float3(rest[i].x,rest[i].y,rest[i].z); }
float3 pointAt(uint i) { return float3(pos[3*i],pos[3*i+1],pos[3*i+2]); }
float3 previousAt(uint i) { return float3(old[3*i],old[3*i+1],old[3*i+2]); }
// Accumulate projected displacement before rounding it into position.
// The two ends of a balanced impulse can have very different spacings.
void shift(uint i,float3 x,float3 delta) {
    for(uint k=0;k<3;k++) {
        correction[3*i+k]+=delta[k];
        pos[3*i+k]=x[k]+delta[k];
    }
}
void put(uint i,float3 x) { for(uint k=0;k<3;k++) pos[3*i+k]=x[k]; }
float3 lower(Bounds b) { return float3(b.lx,b.ly,b.lz); }
float3 upper(Bounds b) { return float3(b.hx,b.hy,b.hz); }
Bounds boundsOf(float3 l,float3 h) {
    Bounds b={l.x,l.y,l.z,h.x,h.y,h.z};
    return b;
}
// Stackless traversal in a one-based binary heap. Ascend past completed
// right children and visit the next sibling, or return zero at the root.
bool nextLeaf(inout uint node,inout uint work,Params p,float3 lo,float3 hi,float pad,out uint face,out Bounds box) {
    face=0; box=boundsOf(0,0);
    while(node!=0) {
        if(work==p.nodeLimit) return false;
        ++work;
        uint leaves=p.leaves;
        uint i=node;
        Bounds b=tree[i];
        bool3 outside=(lo>upper(b)+pad) | (lower(b)>hi+pad);
        bool overlap=!(outside.x | outside.y | outside.z);
        if(overlap && i<leaves) { node=i*2; continue; }
        node=(i+1)>>firstbitlow(i+1);
        // i+1 has a single set bit when i was on the rightmost path.
        if(node==1) node=0;
        if(overlap) { face=order[i-leaves]; box=b; return true; }
    }
    return false;
}
[ForceInline]
float3 segment(float3 x,float3 a,float3 b) {
    float3 d=b-a;
    float h=dot(d,d);
    float u=dot(x-a,d)/(h>1e-20?h:1e-20);
    return a+d*(u>0?(u<1?u:1.):0.);
}
float3 closest(float3 x,float3 a,float3 b,float3 c) {
    float3 n=cross(b-a,c-a);
    if(dot(n,n)>1e-20 && dot(cross(b-a,x-a),n)>=0 &&
       dot(cross(c-b,x-b),n)>=0 && dot(cross(a-c,x-c),n)>=0)
        return x-n*dot(n,x-a)/dot(n,n);
    float3 u=segment(x,a,b),v=segment(x,b,c),w=segment(x,c,a);
    if(distance(x,v)<distance(x,u)) u=v;
    return distance(x,w)<distance(x,u)?w:u;
}
// The two triples are endpoints of linear vertex trajectories over one step.
struct SweepTri { float3 a,b,c,x,y,z; };
struct WallFace { float ax,ay,az,bx,by,bz,cx,cy,cz; uint body,escape; float radius; };
struct Pose { float x,y,z,qx,qy,qz,qw; };
[[vk::binding(20,0)]] StructuredBuffer<WallFace> boundary;
[[vk::binding(21,0)]] StructuredBuffer<Pose> poses;
[[vk::binding(22,0)]] RWStructuredBuffer<SweepTri> sweptWalls;
[[vk::binding(23,0)]] RWStructuredBuffer<float4> contact;
// One cursor per lane, reused across slices. Only the final round can
// request replay. Never use atomic arrival order to choose a contact.
[[vk::binding(24,0)]] StructuredBuffer<float> loads;
struct FaceBlock { uint root, first, count, points, size; };
struct Chamber {
    uint root, first, count, size;
    float target, orientation, scale, density, freeFraction;
};
[[vk::binding(25,0)]] StructuredBuffer<FaceBlock> faceBlocks;
[[vk::binding(26,0)]] StructuredBuffer<Chamber> chambers;
[[vk::binding(27,0)]] RWStructuredBuffer<float4> partials;
[[vk::binding(28,0)]] RWStructuredBuffer<float4> gas;
[[vk::binding(29,0)]] RWStructuredBuffer<uint> visits;
bool suspendWalk(Params p,uint lane,uint node) {
    if(p.roundIndex+1<p.rounds) {
        visits[lane]=node;
    } else if(node!=0) {
        // CPU dispatches cover the whole tree. Only longer GPU walks
        // can need a continuation and the shared overflow reduction.
#ifndef PHYSIKA_CPP
        uint unused;
        InterlockedOr(visits[0],1u,unused);
#endif
    }
    return node!=0;
}
float3 transform(Pose a,Pose b,float t,float3 x) {
    float4 q=float4(a.qx,a.qy,a.qz,a.qw),r=float4(b.qx,b.qy,b.qz,b.qw);
    if(dot(q,r)<0) r=-r;
    float angle=acos(clamp(dot(q,r),0.,1.));
    q=normalize(angle<.001?lerp(q,r,t):sin((1-t)*angle)*q+sin(t*angle)*r);
    return lerp(float3(a.x,a.y,a.z),float3(b.x,b.y,b.z),t)
        +x+2*cross(q.xyz,cross(q.xyz,x)+q.w*x);
}
SweepTri clothFace(uint t) {
    uint a=faces[3*t],b=faces[3*t+1],c=faces[3*t+2];
    SweepTri f={previousAt(a),previousAt(b),previousAt(c),pointAt(a),pointAt(b),pointAt(c)};
    return f;
}
// Translation of the incident face over the step, including prescribed pins.
float3 travel(SweepTri f) { return ((f.x-f.a)+(f.y-f.b)+(f.z-f.c))/3; }
float3 smaller(float3 a,float3 b) { return float3(a.x<b.x?a.x:b.x,a.y<b.y?a.y:b.y,a.z<b.z?a.z:b.z); }
float3 larger(float3 a,float3 b) { return float3(a.x>b.x?a.x:b.x,a.y>b.y?a.y:b.y,a.z>b.z?a.z:b.z); }
float3 low(SweepTri f) { return smaller(smaller(f.a,f.x),smaller(smaller(f.b,f.y),smaller(f.c,f.z))); }
float3 high(SweepTri f) { return larger(larger(f.a,f.x),larger(larger(f.b,f.y),larger(f.c,f.z))); }
void nearer(inout float3 d,inout float3 witness,float3 candidate,float3 point) {
    if(dot(candidate,candidate)<dot(d,d)) { d=candidate; witness=point; }
}
// Endpoint minima are already included by the six point/triangle queries.
// Only an interior minimum on both segments can improve their distance.
void edgePair(inout float3 d,inout float3 witness,float3 a,float3 b,float3 c,float3 e) {
    float3 u=b-a,v=e-c,n=cross(u,v);
    float h=dot(n,n);
    float s=dot(cross(c-a,v),n);
    if(!(h>1e-24 && s>0 && s<h)) return;
    float t=dot(cross(c-a,u),n);
    if(t>0 && t<h)
        nearer(d,witness,n*(dot(a-c,n)/h),a+u*(s/h));
}
void againstEdges(inout float3 d,inout float3 witness,float3 a,float3 b,float3 x,float3 y,float3 z) {
    edgePair(d,witness,a,b,x,y);
    edgePair(d,witness,a,b,y,z);
    edgePair(d,witness,a,b,z,x);
}
float3 separation(SweepTri f,SweepTri g,float t,out float3 witness) {
    float3 a=lerp(f.a,f.x,t),b=lerp(f.b,f.y,t),c=lerp(f.c,f.z,t);
    float3 x=lerp(g.a,g.x,t),y=lerp(g.b,g.y,t),z=lerp(g.c,g.z,t);
    float3 d=a-closest(a,x,y,z);
    witness=a;
    nearer(d,witness,b-closest(b,x,y,z),b);
    nearer(d,witness,c-closest(c,x,y,z),c);
    float3 px=closest(x,a,b,c),py=closest(y,a,b,c),pz=closest(z,a,b,c);
    nearer(d,witness,px-x,px);
    nearer(d,witness,py-y,py);
    nearer(d,witness,pz-z,pz);
    againstEdges(d,witness,a,b,x,y,z);
    againstEdges(d,witness,b,c,x,y,z);
    againstEdges(d,witness,c,a,x,y,z);
    return d;
}
static const float skin=.0001;
// At closure the tip occupies its partner's position. A shell wider
// than the local triangles must also fit between that position and the
// next face. Keep the swept barrier even for a directly joined face.
float stitchClearance(uint i,uint3 other,float gap) {
    uint start=rest[i].partners;
    if(start==0) return gap;
    uint count=incident[start];
    for(uint k=1;k<=count;k++) {
        uint partner=incident[start+k];
        if(rest[partner].patchRoot!=rest[other.x].patchRoot) continue;
        if(any(other==partner)) return min(gap,skin);
        float3 p=restAt(partner);
        float3 a=restAt(other.x),b=restAt(other.y),c=restAt(other.z);
        gap=min(gap,max(skin,distance(p,closest(p,a,b,c))));
    }
    return gap;
}
// A shell must not push apart layers authored inside it. Local folds
// retain the normal component of their spacing, leaving tangential
// separation free to shorten under in-plane compression.
float restClearance(uint3 id,uint3 other,float gap,bool sameSheet) {
    if(sameSheet) {
        for(uint k=0;k<3;k++) {
            gap=stitchClearance(id[k],other,gap);
            gap=stitchClearance(other[k],id,gap);
        }
    }
    float3 a=restAt(id.x),b=restAt(id.y),c=restAt(id.z);
    float3 x=restAt(other.x),y=restAt(other.y),z=restAt(other.z);
    if(any(smaller(a,smaller(b,c))>larger(x,larger(y,z))+gap) ||
       any(smaller(x,smaller(y,z))>larger(a,larger(b,c))+gap)) return gap;
    SweepTri f={a,b,c,a,b,c},g={x,y,z,x,y,z};
    float3 witness;
    float3 delta=separation(f,g,0,witness);
    float d=length(delta);
    // Coincident rest layers need a positive barrier once they separate.
    if(d<1e-8) return min(gap,skin);
    if(!sameSheet || d>=gap) return min(d,gap);
    float3 u=cross(b-a,c-a),v=cross(y-x,z-x);
    float normal=max(abs(dot(delta,u))/max(length(u),1e-20),
                     abs(dot(delta,v))/max(length(v),1e-20));
    return min(d,max(skin,normal));
}
// Interpolate displacement at the actual contact on a rotating face.
float3 coordinates(SweepTri g,float4 witness) {
    float3 a=lerp(g.a,g.x,witness.w);
    float3 u=lerp(g.b,g.y,witness.w)-a,v=lerp(g.c,g.z,witness.w)-a;
    float3 n=cross(u,v),r=witness.xyz-a;
    float h=dot(n,n);
    if(h<1e-20) return float3(1,1,1)/3;
    float s=dot(cross(r,v),n)/h,t=dot(cross(u,r),n)/h;
    return float3(1-s-t,s,t);
}
float3 surfaceTravel(SweepTri g,float4 witness) {
    float3 w=coordinates(g,witness);
    return w.x*(g.x-g.a)+w.y*(g.y-g.b)+w.z*(g.z-g.c);
}
float support(float3 n,float3 a,float3 b,float3 c) {
    float x=dot(n,a),y=dot(n,b),z=dot(n,c);
    float best=x>y?x:y;
    return best>z?best:z;
}
// Nonincident triangles of a flat triangulation often have overlapping
// boxes. Try the centroid axis before computing nearest features. All
// corner projections vary linearly, so separation at both ends along
// this same axis proves separation throughout the sweep.
bool separated(SweepTri f,SweepTri g,float gap,float3 n) {
    float magnitude=length(n);
    if(!(magnitude>0)) return false;
    float threshold=(gap+skin)*magnitude;
    return -support(-n,f.a-g.a,f.b-g.a,f.c-g.a)-support(n,0,g.b-g.a,g.c-g.a)>threshold &&
           -support(-n,f.x-g.x,f.y-g.x,f.z-g.x)-support(n,0,g.y-g.x,g.z-g.x)>threshold;
}
// At each iterate the nearest features define a separating plane. Advance
// only to the first possible closure of its projected interval. The end
// correction preserves the last separating plane even for a through-hit.
float4 impact(SweepTri f,SweepTri g,float gap,float radius,out float4 witness) {
    witness=0;
    const float tolerance=1e-5;
    float t=0;
    for(uint k=0;k<12;k++) {
        float3 d,point=0;
        if(radius>0) {
            float3 center=lerp(g.a,g.x,t);
            d=closest(center,lerp(f.a,f.x,t),lerp(f.b,f.y,t),lerp(f.c,f.z,t))-center;
        } else d=separation(f,g,t,point);
        float l=length(d);
        if(l<1e-8) return 0;
        float3 n=d/l;
        l-=radius;
        // Never expand the numerical barrier beyond the opening
        // already achieved by a pair with coincident rest faces.
        if(k==0 && gap<=skin && radius==0)
            gap=min(gap,l);
        float end=-support(-n,f.x,f.y,f.z)-support(n,g.x,g.y,g.z)-radius;
        if(end>=gap) return 0;

        float speed=support(-n,f.x-f.a,f.y-f.b,f.z-f.c)+support(n,g.x-g.a,g.y-g.b,g.z-g.c);
        // A contact that started inside the shell must also recover
        // existing compression, including a stationary edge contact.
        float compression=max(0.,gap-l);
        if(speed<=0 && compression==0) return 0;
        // Floating point noise in a grazing normal can make a long wall's
        // remote corners project past the contact. Only the remaining travel
        // of the active features can contribute to penetration.
        if(l<=gap+tolerance || k==11) {
            witness=float4(point-d,t);
            return float4(n,min(gap-end,compression+speed*(1-t)));
        }
        // A through-hit at zero gap has no normal at exact
        // contact. Stop inside the convergence tolerance while the
        // witness is still separated. Keep the physical gap unchanged.
        t+=(l-max(gap,.5*tolerance))/speed;
        if(t>1) return 0;
    }
    return 0;
}
// A sweep plane can require motion at a hard attachment even when
// the attachment is clear of the finite target. Rotate the separator
// toward the closest axis between the prescribed edge (or point) and
// the target. Each pinned endpoint must clear all three target corners.
// Convex combinations of unit normals have length <= 1, so enforcing
// the gap before normalization preserves at least that clearance.
float4 attachedPlane(float4 hit,SweepTri f,SweepTri g,uint3 id,float gap) {
    bool3 held=bool3(weight[id.x]==0,weight[id.y]==0,weight[id.z]==0);
    if(!any(held) || all(held)) return hit;
    float3 a=held.x?f.x:(held.y?f.y:f.z);
    float3 b=held.z?f.z:(held.y?f.y:a);
    float3 n=hit.xyz;
    if(min(dot(n,a),dot(n,b))-support(n,g.x,g.y,g.z)>=gap) return hit;
    float3 axis=a-closest(a,g.x,g.y,g.z),point=a;
    nearer(axis,point,b-closest(b,g.x,g.y,g.z),b);
    float3 edge=b-a;
    float scale=max(dot(edge,edge),1e-30);
    for(uint k=0;k<3;k++) {
        float3 v=k==0?g.x:(k==1?g.y:g.z);
        float3 u=a+edge*saturate(dot(v-a,edge)/scale);
        nearer(axis,point,u-v,u);
    }
    againstEdges(axis,point,a,b,g.x,g.y,g.z);
    float l=length(axis);
    if(l<=gap) return hit;
    axis/=l;
    float turn=0;
    for(uint k=0;k<6;k++) {
        float3 d=(k<3?a:b)-(k%3==0?g.x:(k%3==1?g.y:g.z));
        float deficit=gap-dot(n,d);
        if(deficit>0) turn=max(turn,deficit/max(deficit,dot(axis-n,d)));
    }
    float3 tilted=lerp(n,axis,turn);
    if(dot(tilted,n)<=0) return hit;
    n=normalize(tilted);
    return float4(n,gap+support(n,g.x,g.y,g.z)+support(-n,f.x,f.y,f.z));
}
// A prescribed mesh supplies the entire reaction. Limit tangential
// displacement by the Coulomb cone over the same interval as the slip.
float3 meshFriction(float mu,float3 n,float depth,float3 slip) {
    float3 tangent=slip-n*dot(slip,n);
    return tangent*saturate(mu*depth/max(length(tangent),1e-12));
}
// Keep the blocking half-spaces of each corner separately. A query
// can stop at a traversal boundary, so the entire manifold is resumable.
struct Corner {
    float4 plane, surface, second;
    float time, opening, secondSpeed, prescribed;
};
void gather(inout Corner c,float4 h,float4 surface,float time,float opening) {
    if(h.w<=0) return;
    bool fixedWall=surface.w>0;
    bool fixedBefore=c.surface.w>0;
    bool take=c.plane.w==0 || (fixedWall && !fixedBefore) || (fixedWall==fixedBefore && (time<c.time ||
        (time==c.time && (h.w>c.plane.w || (h.w==c.plane.w &&
         (opening<c.opening || (opening==c.opening && surface.w<c.surface.w)))))));
    if(take) {
        float4 oldPlane=c.plane;
        c.plane=h;
        float4 previous=c.surface;
        c.surface=surface;
        surface=previous;
        c.time=time;
        c.opening=opening;
        h=oldPlane;
        if(dot(c.second.xyz,c.plane.xyz)<0) {
            c.second=0;
            c.secondSpeed=0;
        }
    }
    // Parallel constraints are redundant. Keep the largest unserved
    // normal displacement when the corner is against a second surface.
    float3 dx=c.plane.xyz*c.plane.w;
    if(fixedWall && fixedBefore && h.w>0 && dot(h.xyz,c.plane.xyz)>=0 &&
       h.w-dot(dx,h.xyz)>max(0.,c.second.w-dot(dx,c.second.xyz))) {
        c.second=h;
        c.secondSpeed=dot(surface.xyz,h.xyz);
        c.prescribed=1;
        if(surface.w>=2.) {
            uint t=3*uint(surface.w-2.);
            if(weight[faces[t]]+weight[faces[t+1]]+weight[faces[t+2]]>0)
                c.prescribed=0;
        }
    }
}
uint cornerIndex(uint t,uint i) {
    return 4*(3*t+(faces[3*t]==i?0:(faces[3*t+1]==i?1:2)));
}
float3 pinAt(uint i,float t) {
    float3 x;
    for(uint k=0;k<3;k++) {
        uint j=3*i+k;
        x[k]=t==1?pinEnd[j]:lerp(pinStart[j],pinEnd[j],t);
    }
    return x;
}
// A host invocation streams an independent range. Only contact walks
// use multiple ranges, so workers can share unevenly distributed folds.
[shader("compute")]
#ifdef PHYSIKA_CPP
[numthreads(1,1,1)]
#else
[numthreads(64,1,1)]
#endif
void cloth_solve(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
#ifdef PHYSIKA_CPP
    uint begin=p.start+tid.x*p.laneWidth,end=min(begin+p.laneWidth,p.start+p.count);
#else
    if(tid.x>=p.count) return;
    uint begin=p.start+tid.x,end=begin+1;
#endif
    float dt=p.dt;
    // Fixed face order within blocks, then fixed block order per shell.
    // All moments are relative to a moving vertex to avoid world-origin loss.
    if(p.passId==14) for(uint i=begin;i<end;i++) {
        FaceBlock block=faceBlocks[i];
        float3 origin=pointAt(block.root),moment=0,speed=0;
        float volume=0,area=0;
        float4 mx=0,my=0,mz=0;
        float density=chambers[rest[block.root].chamber-1].density;
        // A corner of a quad (x,b,c,d) receives half of each of the
        // three incident triangles over both diagonals. Factor their
        // area vectors into one cross product. Setting d=c gives a
        // triangle. Reuse the gradient in prediction and sum x·grad V
        // in fixed order (Euler's identity gives 3V for a cubic).
        if(density==0) {
            for(uint j=0;j<block.size;j++) {
                uint u=incident[block.points+j];
                float3 x=pointAt(u),n=0;
                for(uint t=rest[u].first;t<rest[u].end;t+=3) {
                    float3 b=pointAt(incident[t]),c=pointAt(incident[t+1]),d=pointAt(incident[t+2]);
                    n+=cross(b-d,(c-x)+(d-x));
                }
                n*=.5;
                volume+=dot(x-origin,n);
                for(uint k=0;k<3;k++) correction[3*u+k]=n[k];
            }
            volume/=3.;
        }
        for(uint j=0;j<block.count;j++) {
            uint t=block.first+4*j;
            float3 a=pointAt(incident[t])-origin;
            float3 b=pointAt(incident[t+1])-origin;
            float3 c=pointAt(incident[t+2])-origin;
            float3 n=cross(b-a,c-a)*(.5*incident[t+3]);
            volume+=dot(a,n);
            if(density!=0) {
                float da=length(n);
                moment+=da*(a+b+c);
                area+=da;
                if(density>0) {
                    // Derivative of mean shell acceleration w.r.t. the
                    // pressure gradient. Use the same corner quadrature
                    // as prediction, including zero mobility at pins.
                    float wa=weight[incident[t]],wb=weight[incident[t+1]],wc=weight[incident[t+2]];
                    float w=wa+wb+wc;
                    float4 row=float4(w*(a+b+c)+wa*a+wb*b+wc*c,4.*w);
                    mx+=n.x*row;
                    my+=n.y*row;
                    mz+=n.z*row;
                }
            }
        }
        for(uint j=0;j<block.size && density>0;j++) {
            uint u=3*incident[block.points+j];
            speed+=float3(vel[u],vel[u+1],vel[u+2]);
        }
        partials[5*i]=float4(moment,area);
        partials[5*i+1]=float4(speed,volume);
        if(density>0) {
            partials[5*i+2]=mx;
            partials[5*i+3]=my;
            partials[5*i+4]=mz;
        }
    } else if(p.passId==15 || p.passId==16) for(uint i=begin;i<end;i++) {
        Chamber ch=chambers[i];
        float4 surface=0,motion=0,mx=0,my=0,mz=0;
        for(uint j=ch.first;j<ch.first+ch.count;j++) {
            surface+=partials[5*j];
            motion+=partials[5*j+1];
            if(ch.density>0) {
                mx+=partials[5*j+2];
                my+=partials[5*j+3];
                mz+=partials[5*j+4];
            }
        }
        Fabric mat=materials[owner[ch.root]];
        float volume=ch.orientation*motion.w/6.;
        // A negative signed volume means a failed sweep. Do not turn
        // an inversion into an unbounded density or publish the step.
        if(!(volume>0.) || !isfinite(volume)) {
#ifdef PHYSIKA_CPP
            visits[0]|=2u;
#else
            uint unused;
            InterlockedOr(visits[0],2u,unused);
#endif
            gas[3*i]=0;
            continue;
        }
        if(p.passId==16) continue;
        float ratio=ch.target>1e-6?ch.target/volume:1.;
        float pressure=ch.scale*(mat.pressure+min(ratio-1.,abs(mat.pressure)+200.));
        if(ch.density==0) {
            gas[3*i]=float4(0,0,0,ch.orientation*pressure);
            continue;
        }
        float3 g=float3(mat.ax,mat.ay,mat.az);
        float3 center=surface.xyz/max(3.*surface.w,1e-20);
        float3 speed=motion.xyz/ch.size;
        float4 history=gas[3*i+1];
        // In a freely falling chamber gravity also accelerates the
        // contents. A stationary start must not kick the shell.
        float3 accel=g*ch.freeFraction;
        if(ch.density>0 && history.w>0) {
            float3 change=(speed-gas[3*i+2].xyz)/history.w;
            // Bound the feedback by the largest absolute row sum.
            // For equal free masses this is exactly fluid/shell mass.
            float3 ones=float3(1,1,1);
            float response=max(dot(abs(mx.xyz-center*mx.w),ones),
                           max(dot(abs(my.xyz-center*my.w),ones),
                               dot(abs(mz.xyz-center*mz.w),ones)));
            // Relax by the inverse of the shell plus entrained mass
            // in shell-mass units. Vanishing density needs no history.
            float gain=1./(1.+ch.density*ratio*response/(24.*ch.size));
            accel=lerp(history.xyz,change,gain);
        }
        float3 gradient=ch.density*(ch.density>0?ratio*(g-accel):g);
        pressure-=dot(gradient,center);
        gas[3*i]=ch.orientation*float4(gradient,pressure);
        gas[3*i+1]=float4(accel,dt);
        gas[3*i+2]=float4(speed,volume);
    } else if(p.passId==17) for(uint i=begin;i<end;i++) {
        float3 world=pointAt(i)+float3(p.ox,p.oy,p.oz);
        for(uint k=0;k<3;k++) correction[3*i+k]=world[k];
    } else if(p.passId==0) for(uint i=begin;i<end;i++) {
        float3 x=pointAt(i),v=0,n=0;
        if(p.begin==0) {
            correction[3*p.vertices+i]=0;
            // Never predict a new prescribed segment from the last
            // one's speed. Reacquire moving surfaces on the first sweep.
            uint base=12*p.leaves;
            uint key=uint(contact[base+p.vertices+i].w);
            if(key==1) contact[base+p.vertices+i]=0;
            if(key>=2) {
                uint t=3*(key-2);
                bool fixedFace=true, moved=any(contact[base+i].xyz!=0.);
                for(uint k=0;k<3;k++) {
                    uint u=faces[t+k];
                    if(weight[u]!=0) fixedFace=false;
                    for(uint j=3*u;j<3*u+3;j++) moved=moved || pinStart[j]!=pinEnd[j];
                }
                if(fixedFace && moved) contact[base+p.vertices+i]=0;
            }
        }
        // Keep the start of the swept interval as well as the most
        // recent elastic step. They coincide for a single-rate solve.
        for(uint k=0;k<3;k++) {
            if(p.first!=0) old[3*i+k]=x[k];
            if(p.stride>1) old[3*(p.vertices+i)+k]=x[k];
            v[k]=vel[3*i+k];
        }
        if(weight[i]==0) continue;
        Fabric mat=materials[owner[i]];
        uint id=rest[i].chamber;
        float3 flow=float3(mat.wx,mat.wy,mat.wz);
        if(mat.entrainment!=0 || (id==0 && mat.pressure!=0) || any(flow!=0.)) {
            // Lump each triangle's pressure at its three corners. Project
            // before summing so incident faces at a crease cannot cancel.
            // The normal reaction has both lift and streamwise drag.
            float3 relative=flow-mat.entrainment*v;
            float q=.61*length(relative),rate=0.;
            float3 load=0.,area=0.;
            for(uint j=offsets[i];j<offsets[i+1];j++) {
                uint t=incident[j]*3;
                float3 a=pointAt(faces[t]);
                float3 face=cross(pointAt(faces[t+1])-a,pointAt(faces[t+2])-a);
                float twiceArea=length(face);
                area+=face;
                load+=face*(dot(relative,face)/max(twiceArea,1e-18));
                rate+=twiceArea;
            }
            // Bound the explicit impulse by the normal relaxation time.
            // A flat patch cannot accelerate through the incident flow.
            float scale=weight[i]*dt/6.;
            v+=load*min(scale*q,1./max(rate*max(1.,mat.entrainment),1e-18));
            if(id==0) v+=area*(scale*mat.pressure);
        }
        float3 force=0;
        if(id!=0) {
            float4 load=gas[3*(id-1)];
            if(chambers[id-1].density==0) {
                n=float3(correction[3*i],correction[3*i+1],correction[3*i+2]);
            } else {
                float3 origin=pointAt(chambers[id-1].root);
                for(uint j=rest[i].first;j<rest[i].end;j++) {
                    uint t=incident[j];
                    float3 a=pointAt(incident[t]),b=pointAt(incident[t+1]),c=pointAt(incident[t+2]);
                    float3 face=cross(b-a,c-a)*(.5*incident[t+3]);
                    n+=face;
                    // Integrate the linear pressure field against this
                    // corner's barycentric shape function (weights 2:1:1).
                    force+=face*dot(load.xyz,(a-origin)+(b-origin)+(c-origin)+(x-origin))/24.;
                }
            }
            force+=load.w*(n/6.);
        }
        v+=dt*(float3(mat.ax,mat.ay,mat.az)+weight[i]*force);
        if(p.fields!=0)
            v+=dt*weight[i]*float3(loads[3*i],loads[3*i+1],loads[3*i+2]);
        // Implicit isotropic air resistance, independent of incident wind.
        v/=1+dt*mat.drag;
        // Diffuse unresolved high-frequency bending motion across the one-ring.
        // Read a frozen velocity field. Uniform translation is unchanged.
        float3 sum=0;
        float h2=rest[i].h2;
        uint first=offsets[p.vertices+1+i], end=offsets[p.vertices+2+i];
        uint count=end-first;
        for(uint j=first;j<end;j++) {
            uint u=incident[j];
            sum+=float3(vel[3*u],vel[3*u+1],vel[3*u+2]);
        }
        float3 initial=float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
        if(count>0) {
            // Resolve at most the same fraction of an edge as a moving
            // pin in one step. Damp only the unresolved relative mode.
            float3 relative=sum/count-initial;
            float travel=dt*length(relative);
            float damping=max(min(.25,mat.diffusion*dt),1-.15*sqrt(h2)/max(travel,1e-20));
            v+=damping*relative;
        }
        for(uint k=0;k<3;k++) correction[3*i+k]=v[k];
    } else if(p.passId==1) for(uint i=begin;i<end;i++) {
        // Implicit spring to the interpolated goal. Hard pins have zero mobility.
        float ratio=rest[i].goal*weight[i]*dt*dt;
        for(uint k=3*i;k<3*i+3;k++) {
            // Preserve the authored endpoint even after a long translation.
            float target=p.frac==1?pinEnd[k]:lerp(pinStart[k],pinEnd[k],p.frac);
            // Keep the integrated velocity. Only constraint displacement
            // from the rounded predictor should change it. Differencing
            // successive positions quantizes acceleration in units of ULP/dt².
            if(weight[i]>0) {
                vel[k]=correction[k];
                float predicted=pos[k]+dt*vel[k];
                correction[k]=(target-predicted)*(ratio/(1+ratio));
                pos[k]=predicted+correction[k];
            } else {
                correction[k]=0;
                pos[k]=target;
            }
        }
        // Apply the previous normal reaction to the free predictor.
        // Otherwise two resting layers accelerate together, so the
        // upper one sees no closure until the lower one is resolved.
        if(weight[i]>0 && p.first!=0) {
            uint base=12*p.leaves;
            float4 support=contact[base+p.vertices+i];
            if(support.w>0) {
                float3 relative=pointAt(i)-previousAt(i)-dt*contact[base+i].xyz;
                float depth=max(0.,-dot(relative,support.xyz));
                float3 drag=meshFriction(contact[base+i].w,support.xyz,depth,relative);
                shift(i,pointAt(i),support.xyz*depth-drag);
            }
        }
        // Unilateral distance to the closest pin along the surface.
        // Read its authored segment, independent of dispatch order.
        if(weight[i]>0 && rest[i].anchor>=0) {
            float3 anchor=pinAt(uint(rest[i].anchor),p.frac);
            float3 d=pointAt(i)-anchor;
            float l=length(d),span=rest[i].span;
            if(l>span) {
                // Multiple attachments overlap on long paths. Distribute the
                // stiffness of each shared segment over its incident load.
                float alpha=rest[i].compliance*max(1.,span/sqrt(rest[i].h2))/(dt*dt);
                // The cached reaction has already moved the predictor.
                // Tension cannot pull it back through its support.
                float4 wall=contact[12*p.leaves+p.vertices+i];
                if(wall.w>0) d-=wall.xyz*max(0.,dot(wall.xyz,d));
                shift(i,pointAt(i),-d*((l-span)/l)*(weight[i]/(weight[i]+alpha)));
            }
        }
    } else if(p.passId==13) for(uint i=begin;i<end;i++) {
        if(weight[i]>0 && rest[i].farPin>=0) {
            float3 anchor=pinAt(uint(rest[i].farPin),p.frac);
            // The path runs from the near pin through the stitch
            // to the far pin. Bound the axial coordinate from both
            // ends. When taut, share the required strain uniformly.
            float3 near=pinAt(uint(rest[i].anchor),p.frac);
            float3 dir=anchor-near;
            float d=length(dir);
            if(d<=0) continue;
            dir/=d;
            float closure=rest[i].closure,gap=0.;
            float left=rest[i].span,right=max(0.,rest[i].farSpan);
            float duration=sqrt(6.*closure/9.81);
            if(p.elapsed<duration) gap+=closure*(1.-smoothstep(0.,duration,p.elapsed));
            float scale=max(1.,(d-gap)/(left+right));
            float3 diff=pointAt(i)-near;
            float l=length(diff);
            if(l>scale*left) shift(i,pointAt(i),diff*(scale*left/l-1));
            float along=dot(pointAt(i)-near,dir);
            float target=clamp(along,d-gap-scale*right,scale*left);
            shift(i,pointAt(i),dir*(target-along));
        }
    } else if(p.passId==2) for(uint i=begin;i<end;i++) {
        Edge e=edges[i];
        float3 x=pointAt(e.a),y=pointAt(e.b),d=x-y;
        float target=e.rest;
        if(p.elapsed<e.duration) target=lerp(e.initial,target,smoothstep(0.,e.duration,p.elapsed));
        if(e.c!=0xffffffffu) {
            // The four gradients sum to zero. Evaluate relative to u
            // to avoid subtracting far-away world-space midpoints.
            float3 u=pointAt(e.c),v=pointAt(e.d);
            float a=1.-e.fraction,b=e.fraction,c=e.projection-1.,h=-e.projection;
            float3 r=(x-u)+b*(y-x)+h*(v-u);
            // Project on the bisector of unit face normals. Use
            // the equivalent radial bisector for acute interior
            // angles so the normals cannot cancel at closure.
            float3 axis=v-u;
            float3 left=cross(axis,x-u),right=cross(axis,y-u);
            left/=max(length(left),1e-18);
            right/=max(length(right),1e-18);
            float3 normal=dot(left,right)>0 ? cross(left+right,axis) : left-right;
            normal/=max(length(normal),1e-18);
            float radial=dot(r,normal);
            float l=abs(radial);
            float denom=a*a*weight[e.a]+b*b*weight[e.b]+c*c*weight[e.c]+h*h*weight[e.d];
            // Limit bending moment as a fold sharpens.
            float alpha=e.compliance*max(1.,abs(l-target)/e.limit)/(dt*dt);
            float3 impulse=normal*(sign(radial)*(l-target)/(denom+alpha));
            shift(e.a,x,-a*weight[e.a]*impulse);
            shift(e.b,y,-b*weight[e.b]*impulse);
            shift(e.c,u,-c*weight[e.c]*impulse);
            shift(e.d,v,-h*weight[e.d]*impulse);
            continue;
        }
        float l=length(d);
        if(e.tensionOnly!=0 && l<=target) continue;
        float3 dx=d*((l-target)/(l>1e-12?l:1e-12))/(weight[e.a]+weight[e.b]+e.compliance/(dt*dt));
        // One projection per elastic substep. The XPBD multiplier
        // is force times dt², before applying either inverse mass.
        if(e.maxForce>0) {
            float cap=e.maxForce*dt*dt;
            float magnitude=length(dx);
            if(magnitude>cap) dx*=cap/magnitude;
        }
        float excess=l-target*(1.+e.limit);
        float w=weight[e.a]+weight[e.b];
        if(e.limit>0 && excess>0 && w>0 && excess*l>dot(d,dx)*w)
            dx=d*(excess/(l*w));
        if(e.tensionOnly!=0) {
            // A taut two-link path can cross a collider corner. Use the
            // mobile components of both endpoint gradients in its solve.
            uint base=12*p.leaves+p.vertices;
            float4 A=contact[base+e.a],B=contact[base+e.b];
            if(A.w>0 || B.w>0) {
                float3 a=d,b=d;
                if(A.w>0) a-=A.xyz*max(0.,dot(A.xyz,d));
                if(B.w>0) b-=B.xyz*min(0.,dot(B.xyz,d));
                float den=weight[e.a]*dot(a,a)+weight[e.b]*dot(b,b);
                float scale=(l-target)*l/(den+l*l*e.compliance/(dt*dt));
                // Stop at the closest reachable point on this search
                // line. Nearly blocked gradients otherwise overshoot when
                // the support makes the prescribed span infeasible.
                float3 change=weight[e.a]*a+weight[e.b]*b;
                scale=min(scale,den/max(dot(change,change),1e-30));
                shift(e.a,x,-weight[e.a]*a*scale);
                shift(e.b,y,weight[e.b]*b*scale);
                continue;
            }
        }
        shift(e.a,x,-weight[e.a]*dx);
        shift(e.b,y,weight[e.b]*dx);
    } else if(p.passId==12) for(uint i=begin;i<end;i++) {
        if(weight[i]==0) continue;
        uint j=p.stride>1?i+p.vertices:i;
        // Elastic steps between searches should not repeatedly fall
        // through a supporting plane and then correct the accumulated
        // compression in one step. Retain it only while closing.
        uint sweep=uint(correction[3*p.vertices+i]);
        if(sweep>0 && contact[12*p.leaves+p.vertices+i].w>0) {
            float3 n=contact[4*(sweep-1)].xyz;
            float3 start=float3(old[3*j],old[3*j+1],old[3*j+2]);
            float4 surface=contact[12*p.leaves+i];
            float3 slip=pointAt(i)-start-surface.xyz*dt;
            float depth=-dot(n,slip);
            if(depth>0)
                shift(i,pointAt(i),n*depth-meshFriction(surface.w,n,depth,slip));
            else if(depth<0) {
                // Release the gradient constraint together with the plane.
                correction[3*p.vertices+i]=0;
                contact[12*p.leaves+p.vertices+i]=0;
            }
        }
        for(uint k=3*i;k<3*i+3;k++) vel[k]+=correction[k]/dt;
    } else if(p.passId==3) for(uint j=end;j>begin;) {
        uint i=--j;
        Bounds a=tree[2*i],b=tree[2*i+1];
        tree[i]=boundsOf(smaller(lower(a),lower(b)),larger(upper(a),upper(b)));
    } else if(p.passId==4) for(uint i=begin;i<end;i++) {
        SweepTri f=clothFace(order[i]);
        tree[p.leaves+i]=boundsOf(low(f),high(f));
    } else if(p.passId==9) for(uint i=begin;i<end;i++) {
        WallFace w=boundary[i];
        Pose a=poses[2*w.body],b=poses[2*w.body+1];
        float3 x=float3(w.ax,w.ay,w.az),y=float3(w.bx,w.by,w.bz),z=float3(w.cx,w.cy,w.cz);
        SweepTri s={transform(a,b,p.begin,x),transform(a,b,p.begin,y),transform(a,b,p.begin,z),
                    transform(a,b,p.frac,x),transform(a,b,p.frac,y),transform(a,b,p.frac,z)};
        sweptWalls[i]=s;
    } else if(p.passId==10) for(uint i=begin;i<end;i++) {
        SweepTri f=clothFace(i);
        uint3 id=uint3(faces[3*i],faces[3*i+1],faces[3*i+2]);
        // A fully prescribed face remains in the tree for other queries.
        // None of its vertices consumes its own response.
        if(weight[id.x]+weight[id.y]+weight[id.z]==0) continue;
        float shell=materials[owner[id.x]].shell;
        Corner corners[3];
        uint lane=1+i-p.start;
        uint node=1,work=0,t;
        if(p.roundIndex!=0) {
            node=visits[lane];
            if(node==0) continue;
        }
        for(uint k=0;k<3;k++) {
            uint q=12*i+4*k;
            Corner c={0,0,0,0,0,0,0};
            if(p.roundIndex!=0) {
                c.plane=contact[q];
                c.surface=contact[q+1];
                c.second=contact[q+2];
                c.time=contact[q+3].x;
                c.opening=contact[q+3].y;
                c.secondSpeed=contact[q+3].z;
                c.prescribed=contact[q+3].w;
            }
            corners[k]=c;
        }
        // Corner proximity misses interior edge pairs. Sweep at the full
        // thickness for both folding cloth and prescribed collision meshes.
        float pad=max(skin,max(shell+p.shell,materials[owner[id.x]].selfGap));
        bool3 secondary=bool3(incident[offsets[id.x]]!=i,incident[offsets[id.y]]!=i,incident[offsets[id.z]]!=i);
        float3 lo=low(f),hi=high(f);
        Bounds box;
        while(nextLeaf(node,work,p,lo,hi,pad,t,box)) {
            uint a=faces[3*t],b=faces[3*t+1],c=faces[3*t+2];
            if(i==t) continue;
            float gap=owner[id.x]==owner[a]?materials[owner[a]].selfGap:shell+materials[owner[a]].shell;
            if(gap==0) continue;
            // Each corner is covered by the sweep of its first
            // incident face. If that face shares a vertex with the
            // target, sweep just its independent corners instead.
            bool3 shared=(id==a) | (id==b) | (id==c);
            SweepTri query=f;
            uint3 sample=id;
            if(any(shared)) {
                shared |= secondary;
                if(all(shared)) continue;
                uint r=!shared.x?0:(!shared.y?1:2);
                float3 start=previousAt(id[r]),finish=pointAt(id[r]);
                if(shared.x) { query.a=start; query.x=finish; sample.x=id[r]; }
                if(shared.y) { query.b=start; query.y=finish; sample.y=id[r]; }
                if(shared.z) { query.c=start; query.z=finish; sample.z=id[r]; }
            }
            // The leaf already holds the target's exact swept bounds.
            float3 qlo=lo,qhi=hi;
            if(any(shared)) { qlo=low(query); qhi=high(query); }
            if((any(shared) || gap<pad) &&
               (any(qlo>upper(box)+gap)||any(lower(box)>qhi+gap))) continue;
            SweepTri g=clothFace(t);
            float3 center=(query.a-g.a)+(query.b-g.b)+(query.c-g.c);
            if(separated(query,g,gap,center)) continue;
            float3 normal=cross(g.b-g.a,g.c-g.a);
            if(materials[owner[a]].backfaceCull!=0 &&
               support(normal,query.a-g.a,query.b-g.a,query.c-g.a)<0) continue;
            float4 witness;
            float v=weight[a]+weight[b]+weight[c];
            bool fixedSurface=v==0;
            // Nearby layers can overlap every in-plane axis. Test the
            // target normal facing the query, then the three edge axes.
            // Separation at both ends on a fixed axis covers the sweep.
            if(separated(query,g,gap,dot(center,normal)<0 ? -normal : normal) ||
               separated(query,g,gap,cross(g.b-g.a,normal)) ||
               separated(query,g,gap,cross(g.c-g.b,normal)) ||
               separated(query,g,gap,cross(g.a-g.c,normal))) continue;
            bool sameSheet=owner[id.x]==owner[a];
            float initialGap=gap;
            gap=restClearance(sample,uint3(a,b,c),gap,sameSheet);
            if(gap<initialGap && (any(qlo>upper(box)+gap)||any(lower(box)>qhi+gap))) continue;
            float4 h=impact(query,g,gap,0,witness);
            if(h.w>0) {
                if(fixedSurface) h=attachedPlane(h,query,g,sample,gap);
                float time=witness.w;
                float3 ga=lerp(g.a,g.x,time),gb=lerp(g.b,g.y,time),gc=lerp(g.c,g.z,time);
                for(uint k=0;k<3;k++) {
                    if(shared[k]) continue;
                    float3 x=pointAt(id[k]);
                    float depth=h.w-support(h.xyz,x-query.x,x-query.y,x-query.z);
                    if(depth<=0) continue;
                    float3 atHit=lerp(previousAt(id[k]),x,time);
                    float3 local=closest(atHit,ga,gb,gc);
                    float4 feature=float4(local,time);
                    float3 w=saturate(coordinates(g,feature));
                    w/=max(1e-20,w.x+w.y+w.z);
                    float3 other=w.x*(g.x-g.a)+w.y*(g.y-g.b)+w.z*(g.z-g.c);
                    float mobility=dot(w,float3(weight[a],weight[b],weight[c]));
                    // A supported partner cannot yield into its support.
                    // Propagate the anchored normal motion through layers.
                    uint base=12*p.leaves+p.vertices;
                    float4 supportA=contact[base+a],supportB=contact[base+b],supportC=contact[base+c];
                    float4 held=w.x*supportA+w.y*supportB+w.z*supportC;
                    float aligned=saturate(dot(h.xyz,held.xyz));
                    float3 own=x-previousAt(id[k]);
                    if(aligned>0) {
                        float3 reference=dt*p.stride*(w.x*contact[base-p.vertices+a].xyz+
                            w.y*contact[base-p.vertices+b].xyz+w.z*contact[base-p.vertices+c].xyz);
                        float stop=max(0.,dot(reference-other,h.xyz))*aligned;
                        other+=stop*h.xyz;
                        depth+=stop;
                        mobility*=1.-aligned;
                    }
                    float share=weight[id[k]]/max(1e-20,weight[id[k]]+mobility);
                    float3 motion=lerp(own,other,share);
                    bool anchored=fixedSurface || aligned>0;
                    float4 surface=float4(motion/(dt*p.stride),anchored?2.+float(t):-1.-float(t));
                    depth*=share;
                    gather(corners[k],float4(h.xyz,depth),surface,time,distance(atHit,local));
                }
            }
        }
        bool paused=suspendWalk(p,lane,node);
        for(uint j=0;!paused && j<p.wallCount;) {
            uint skip=boundary[j].escape;
            float radius=boundary[j].radius;
            SweepTri g=sweptWalls[j];
            float width=radius+shell;
            if(any(lo>high(g)+width)||any(low(g)>hi+width)) {
                j=skip!=0?skip:j+1;
            } else if(skip!=0) {
                ++j;
            } else {
                float4 witness;
                float4 h=impact(f,g,shell,radius,witness);
                if(h.w>0) {
                    float3 delta=radius>0?travel(g):surfaceTravel(g,witness);
                    // Bound the support plane by the actual moving
                    // feature, not the fastest corner of a rotating wall.
                    if(radius==0) {
                        float3 end=witness.xyz+(1-witness.w)*delta;
                        h.w=min(h.w,shell+dot(h.xyz,end)+support(-h.xyz,f.x,f.y,f.z));
                    }
                    for(uint k=0;k<3;k++) {
                        float3 x=pointAt(id[k]);
                        float depth=h.w-support(h.xyz,x-f.x,x-f.y,x-f.z);
                        gather(corners[k],float4(h.xyz,depth),float4(delta/(dt*p.stride),1.),
                               witness.w,dot(h.xyz,previousAt(id[k])-g.a));
                    }
                }
                j++;
            }
        }
        for(uint k=0;k<3;k++) {
            uint q=12*i+4*k;
            Corner c=corners[k];
            contact[q]=c.plane;
            // Empty corners have no manifold to resume or consume.
            if(c.plane.w<=0 && !paused) continue;
            contact[q+1]=c.surface;
            contact[q+2]=c.second;
            contact[q+3]=float4(c.time,c.opening,c.secondSpeed,c.prescribed);
        }
    } else if(p.passId==5) for(uint i=begin;i<end;i++) {
        uint base=12*p.leaves;
        contact[base+p.vertices+i]=0;
        contact[base+i]=0;
        if(weight[i]==0) continue;
        uint selected=0;
        Corner c={0,0,0,0,0,0,0};
        for(uint j=offsets[i];j<offsets[i+1];j++) {
            uint q=cornerIndex(incident[j],i);
            float4 h=contact[q];
            if(h.w<=0) continue;
            float4 info=contact[q+3];
            float4 surface=contact[q+1];
            gather(c,h,surface,info.x,info.y);
            if(all(c.plane==h) && all(c.surface==surface)) selected=q+1;
        }
        correction[3*p.vertices+i]=float((selected+3)/4);
        for(uint k=3*i;k<3*i+3;k++) vel[k]+=correction[k]/dt;
        if(selected==0) continue;
        float3 slip=pointAt(i)-previousAt(i)-dt*p.stride*c.surface.xyz;
        float friction=materials[owner[i]].friction;
        if(c.surface.w!=1) {
            uint t=c.surface.w<0?uint(-1.-c.surface.w):uint(c.surface.w-2.);
            uint material=owner[faces[3*t]];
            friction=material==owner[i]?materials[material].selfFriction:materials[material].friction;
        }
        contact[base+i]=float4(c.surface.xyz,friction);
        if(c.surface.w>0) contact[base+p.vertices+i]=float4(c.plane.xyz,c.surface.w);
        float3 drag=meshFriction(friction,c.plane.xyz,min(c.plane.w,max(0.,-dot(slip,c.plane.xyz))),slip);
        float3 dx=c.plane.xyz*c.plane.w-drag;
        float4 other=contact[selected+1];
        dx+=other.xyz*max(0.,other.w-dot(dx,other.xyz));
        dx+=c.second.xyz*max(0.,c.second.w-dot(dx,c.second.xyz));
        dx+=c.plane.xyz*max(0.,c.plane.w-dot(dx,c.plane.xyz));
        // Keep geometric depenetration out of the velocity. Remove
        // closing velocity relative to each secondary moving plane.
        float3 impulse=-drag/p.stride;
        if(other.w>0 || c.second.w>0) {
            float3 dv=dt*float3(vel[3*i],vel[3*i+1],vel[3*i+2]);
            if(contact[selected+2].w>0) impulse+=other.xyz*max(0.,dt*contact[selected+2].z-dot(dv+impulse,other.xyz));
            if(c.prescribed>0) impulse+=c.second.xyz*max(0.,dt*c.secondSpeed-dot(dv+impulse,c.second.xyz));
        }
        for(uint k=0;k<3;k++) {
            vel[3*i+k]+=impulse[k]/dt;
            pos[3*i+k]+=dx[k];
        }
    } else if(p.passId==8) for(uint i=begin;i<end;i++) {
        float3 a=pointAt(faces[3*i]),b=pointAt(faces[3*i+1]),c=pointAt(faces[3*i+2]);
        uint q=p.vertices+4*i;
        put(q,(a+b)*.5);
        put(q+1,(b+c)*.5);
        put(q+2,(c+a)*.5);
        put(q+3,(a+b+c)/3);
    } else if(p.passId==11) for(uint i=begin;i<end;i++) {
        if(weight[i]>0 && dist[i]<0) {
            float3 n=float3(normal[3*i],normal[3*i+1],normal[3*i+2]);
            put(i,pointAt(i)+n*(materials[owner[i]].shell-dist[i]));
        }
    } else for(uint i=begin;i<end;i++) {
        if(weight[i]==0) continue;
        uint hit=i;
        if(p.solids>0) {
            for(uint j=offsets[i];j<offsets[i+1];j++) {
                uint t=incident[j],q=p.vertices+4*t;
                for(uint k=0;k<4;k++) {
                    if(k<3 && faces[3*t+(k+2)%3]==i) continue;
                    if(dist[q+k]<dist[hit]) hit=q+k;
                }
            }
        }
        float3 x=pointAt(i),v,n,w;
        for(uint k=0;k<3;k++) {
            v[k]=vel[3*i+k];
            n[k]=normal[3*hit+k]; w[k]=wall[3*hit+k];
        }
        if(uint(correction[3*p.vertices+i])!=0) {
            uint q=4*(uint(correction[3*p.vertices+i])-1);
            float3 direction=contact[q].xyz;
            float3 motion=contact[q+1].xyz;
            v-=min(0.,dot(v-motion,direction))*direction;
            // A fast slide can cross a feature before the next search.
            // Do not extrapolate the plane beyond the contact footprint.
            if(contact[q+1].w>=2.) {
                float3 delta=x-previousAt(i)-motion*(dt*p.stride);
                if(length(delta-direction*dot(delta,direction))>materials[owner[i]].shell) {
                    correction[3*p.vertices+i]=0;
                    contact[12*p.leaves+p.vertices+i]=0;
                }
            }
        }
        Fabric mat=materials[owner[i]];
        if(dist[hit]<mat.shell) {
            x+=n*(mat.shell-dist[hit]);
            float vn=dot(v-w,n);
            float3 tangent=v-w-n*vn;
            v-=n*min(vn,0.0)+tangent*saturate(-mat.friction*vn/max(length(tangent),1e-8));
        }
        put(i,x);
        for(uint k=0;k<3;k++) vel[3*i+k]=v[k];
    }
}
