// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"

// Scalar-packed host records, no float3 array ABI.
struct Params {
    uint op, base, count, bodies;
    uint starts, ends, knots, samples;
    uint localCount, capacity, pairs, stride;
    float h, seconds, frac, spacing;
    uint offset, pageBase, scanIn, scanOut;
    uint leaves, emitterLo, emitterHi, corners, groupFaces;
};
struct Body {
    uint2 id;
    uint kind, axis;
    uint first, triangles, tiles, tileCount;
    float sx, sy, sz, thickness;
    float x, y, z, radius;
    float tx, ty, tz, pitch;
    float qx, qy, qz, qw;
    float margin;
    uint compound, emitter, receiver;
};
struct Frame {
    float3 p, v, w, scale, ds;
    float4 q;
    uint left, right;
    float alpha, rate;
};
struct Bounds {
    // Two explicit 16-byte rows on both Metal and Vulkan. Match SweptBounds.
    int3 lo;
    uint flags;
    int3 hi;
    uint pad;
};
struct Sample { uint2 id; float frac; uint first; };

[[vk::binding(0,0)]] StructuredBuffer<Params> args;
[[vk::binding(1,0)]] StructuredBuffer<Body> bodies;
[[vk::binding(2,0)]] StructuredBuffer<float> geometry;
[[vk::binding(3,0)]] StructuredBuffer<int> bricks;
[[vk::binding(4,0)]] RWStructuredBuffer<float> sdf;
[[vk::binding(5,0)]] RWStructuredBuffer<Frame> frames;
[[vk::binding(6,0)]] RWStructuredBuffer<Bounds> boxes;
[[vk::binding(7,0)]] RWStructuredBuffer<uint2> sums;
[[vk::binding(8,0)]] StructuredBuffer<Sample> samples;
[[vk::binding(9,0)]] StructuredBuffer<float> vertices;
[[vk::binding(10,0)]] StructuredBuffer<uint2> startID;
[[vk::binding(11,0)]] StructuredBuffer<float> startP;
[[vk::binding(12,0)]] StructuredBuffer<float4> startQ;
[[vk::binding(13,0)]] StructuredBuffer<uint2> endID;
[[vk::binding(14,0)]] StructuredBuffer<float> endP;
[[vk::binding(15,0)]] StructuredBuffer<float4> endQ;
[[vk::binding(16,0)]] StructuredBuffer<uint> jump;
[[vk::binding(17,0)]] StructuredBuffer<uint2> knotID;
[[vk::binding(18,0)]] StructuredBuffer<float> knotF;
[[vk::binding(19,0)]] StructuredBuffer<float> knotP;
[[vk::binding(20,0)]] StructuredBuffer<float4> knotQ;
[[vk::binding(21,0)]] StructuredBuffer<int> inputData;
[[vk::binding(22,0)]] StructuredBuffer<uint2> lookup;
[[vk::binding(23,0)]] StructuredBuffer<uint> queryData;
[[vk::binding(24,0)]] RWStructuredBuffer<uint> resultD;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> resultN;
[[vk::binding(26,0)]] RWStructuredBuffer<uint> resultV;
[[vk::binding(27,0)]] RWStructuredBuffer<uint> resultID;

[[vk::binding(28,0)]] StructuredBuffer<float> startScale;
[[vk::binding(29,0)]] StructuredBuffer<float> endScale;
static const uint none = 0xffffffffu;
static const float farAway = 3.402823466e+38f;
float3 read3(StructuredBuffer<float> data, uint i) {
    return float3(data[i*3],data[i*3+1],data[i*3+2]);
}
float3 scaleOf(Body b) { return float3(b.sx,b.sy,b.sz); }
float4 orientation(Body b) { return float4(b.qx,b.qy,b.qz,b.qw); }
float3 shift(Body b) { return float3(b.tx,b.ty,b.tz); }
float3 rotateQ(float4 q, float3 v) {
    return v + 2*cross(q.xyz, cross(q.xyz,v)+q.w*v);
}
float4 inverseQ(float4 q) { return float4(-q.xyz,q.w); }
float4 mulQ(float4 a, float4 b) {
    return float4(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));
}
bool lessID(uint2 a, uint2 b) {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}
uint findID(StructuredBuffer<uint2> ids, uint n, uint2 id) {
    uint lo=0;
    while(lo<n) {
        uint m=lo+(n-lo)/2;
        if(lessID(ids[m],id)) lo=m+1;
        else n=m;
    }
    return lo;
}
float3 vertex(Body b, uint first, uint i) {
    if(first==none) return read3(geometry,b.first+i);
    return read3(vertices,first+i);
}
float3 angleVector(float4 a, float4 b) {
    float4 delta=mulQ(b,inverseQ(a));
    if(delta.w<0) delta=-delta;
    float s=length(delta.xyz);
    if(s==0) return 0;
    return (2*atan2(s,delta.w)/s)*delta.xyz;
}
uint saturated(float v) {
    return v>=4294967296.0f ? none : uint(ceil(v));
}
uint product(uint a, uint b) {
    // Saturate without a variable unsigned division (NVVM 595 fails to
    // compile the nested quotient checks). Each partial product fits u32.
    uint x=min(a,b), y=max(a,b);
    if(x>65535u) return none;
    uint low=x*(y&65535u);
    uint high=x*(y>>16)+(low>>16);
    return high>65535u ? none : (high<<16)|(low&65535u);
}

// Both the swept envelope and the instantaneous pose walk the same path.
uint3 tileSpan(Bounds b) {
    return (uint3(tile_origin(b.hi))-uint3(tile_origin(b.lo)))/8+1;
}

// Rate bounds are per unit tick, even for very short interior segments.
void pose(Params c, uint i) {
    Body b=bodies[i];
    uint e=findID(endID,c.ends,b.id);
    uint s=findID(startID,c.starts,b.id);
    Frame f=(Frame)0;
    Bounds box=(Bounds)0;
    bool hasEnd=e<c.ends && all(endID[e]==b.id);
    bool hasStart=s<c.starts && all(startID[s]==b.id);
    uint first=findID(knotID,c.knots,b.id);
    // Impact paths include both interval endpoints. A new child has no
    // preceding ID and a departing parent can have no end ID.
    bool path=first<c.knots && all(knotID[first]==b.id) &&
              (!hasStart || !hasEnd || knotF[first]==0);
    bool partialPath=path && (!hasEnd || knotF[first]!=0);
    uint finish=first;
    if(path) while(finish+1<c.knots && all(knotID[finish+1]==b.id)) ++finish;
    // A shard born exactly at the endpoint has no interval to sweep.
    if(path && finish==first && hasEnd && (c.op==1 || c.frac==1)) {
        partialPath=true;
        path=false;
    }
    if(path && knotF[finish]!=1) partialPath=true;
    if((!hasEnd && !path) || (path && (finish==first ||
       (c.op==4 && (c.frac<knotF[first] || c.frac>knotF[finish] || (!hasEnd && c.frac==knotF[finish])))))) {
        frames[i]=f;
        // A point-in-time query must not erase another substep's sweep.
        if(c.op==1) {
            boxes[c.leaves+i]=box;
            sums[i]=uint2(0,1);
        }
        return;
    }
    bool reset=c.seconds==0 || (!path && (jump[e]!=0 || !hasStart));
    float3 target=path ? read3(knotP,finish) : read3(endP,e);
    float4 rotation=normalize(path ? knotQ[finish] : endQ[e]);
    float3 p=target;
    float4 q=rotation;
    if(path) { p=read3(knotP,first); q=normalize(knotQ[first]); }
    else if(!reset) { p=read3(startP,s); q=normalize(startQ[s]); }
    float3 lo=p, hi=p;
    float3 sc1=hasEnd ? read3(endScale,e) : hasStart ? read3(startScale,s) : float3(1);
    float3 sc0=sc1;
    if(!reset && hasStart) sc0=read3(startScale,s);
    if(b.compound!=0) sc0=sc1=1;
    f.scale=lerp(sc0,sc1,c.frac);
    if(!reset) f.ds=(sc1-sc0)/c.seconds;
    float3 largest=max(abs(sc0),abs(sc1));
    float scaleRate=max(abs(sc1.x-sc0.x),max(abs(sc1.y-sc0.y),abs(sc1.z-sc0.z)));
    float maxScale=max(largest.x,max(largest.y,largest.z));
    float radius=b.radius;
    float deformSpeed=0;
    f.left=f.right=none;
    uint prev=none;
    float t=0;
    uint begin=0, end=c.samples;
    while(begin<end) {
        uint m=begin+(end-begin)/2;
        if(lessID(samples[m].id,b.id)) begin=m+1;
        else end=m;
    }
    for(uint j=begin;j<c.samples;++j) {
        Sample sample=samples[j];
        if(any(sample.id!=b.id)) break;
        if(c.op==1) {
            for(uint k=0;k<3*b.triangles;++k) {
                float3 x=vertex(b,sample.first,k);
                radius=max(radius,length(x));
                if(sample.frac>t)
                    deformSpeed=max(deformSpeed,length(x-vertex(b,prev,k))/(sample.frac-t));
            }
        }
        if(reset || (c.frac>=sample.frac && sample.frac<1)) {
            f.left=f.right=sample.first;
            f.alpha=f.rate=0;
        } else if(c.frac>=t) {
            f.left=prev;
            f.right=sample.first;
            f.alpha=(c.frac-t)/(sample.frac-t);
            f.rate=1/((sample.frac-t)*c.seconds);
        }
        prev=sample.first;
        t=sample.frac;
    }
    t=path ? knotF[first] : 0;
    // A box stretching along its thin axis only sweeps the change in
    // that half-extent. Scaling its full diagonal would over-subdivide
    // motion and can overflow the tile count for a growing panel.
    bool centeredBox=b.kind==1 && all(shift(b)==0);
    float3 halfSize=abs(scaleOf(b))*float3(b.x,b.y,b.z);
    deformSpeed=centeredBox ? length((sc1-sc0)*halfSize) : deformSpeed*maxScale+scaleRate*radius;
    radius=radius*maxScale+0.5*b.thickness+b.margin;
    float speed=0;
    bool turning=false, poseChanged=false;
    uint knot=path ? first+1 : reset ? c.knots : first;
    for(;;++knot) {
        bool last=path ? knot==finish : knot>=c.knots || any(knotID[knot]!=b.id);
        float u=path ? knotF[knot] : 1;
        float3 x=target;
        float4 r=rotation;
        if(!last) { u=knotF[knot]; x=read3(knotP,knot); r=normalize(knotQ[knot]); }
        poseChanged=poseChanged || any(x!=p) || any(r!=q);
        float3 angle=angleVector(q,r);
        float a=length(angle);
        turning=turning || a>0;
        speed=max(speed,(length(x-p)+a*radius)/(u-t));
        lo=min(lo,x);
        hi=max(hi,x);
        if(c.frac>=t && (last || c.frac<u)) {
            float alpha=(c.frac-t)/(u-t);
            f.p=lerp(p,x,alpha);
            f.q=q;
            if(a>0) {
                float halfAngle=0.5*a*alpha;
                f.q=normalize(mulQ(float4(angle*(sin(halfAngle)/a),cos(halfAngle)),q));
            }
            if(!reset) {
                f.v=(x-p)/((u-t)*c.seconds);
                f.w=angle/((u-t)*c.seconds);
            }
        }
        if(last) break;
        p=x; q=r; t=u;
    }
    if(c.op==4) { frames[i]=f; return; }
    // Full-tick paths may contain identical impact samples. A partial
    // path still invalidates coverage on birth or departure at zero speed.
    bool moving=partialPath || prev!=none || poseChanged || speed!=0 || scaleRate!=0;
    uint steps=reset ? 1 : max(1u,saturated((speed+deformSpeed)/c.h));
    float3 pad=radius;
    // A stationary or translating wall should cost its oriented extent,
    // even if it spans hundreds of tiles along just one axis.
    if(b.kind==1 && !turning) {
        // Compound child offsets rotate with the parent and are constant
        // over a translation. Bound each child around its own centre.
        float3 centerOffset=rotateQ(rotation,shift(b));
        lo+=centerOffset;
        hi+=centerOffset;
        float3 extent=largest*halfSize;
        float4 rot=mulQ(rotation,orientation(b));
        pad=abs(rotateQ(rot,float3(extent.x,0,0)))+
            abs(rotateQ(rot,float3(0,extent.y,0)))+
            abs(rotateQ(rot,float3(0,0,extent.z)))+b.margin;
    }
    float3 low=floor((lo-pad)/c.h-0.5);
    float3 high=ceil((hi+pad)/c.h+0.5);
    if(any(low < -2147483648.0f) || any(high >= 2147483648.0f)) {
        sums[i]=uint2(none,none);
    } else {
        // Traverse in voxel coordinates. Rounding the tree to whole tiles
        // makes nearby rubble overlap even when the sample misses every piece.
        box.lo=int3(low);
        box.hi=int3(high);
        box.flags=moving ? 3u : 1u;
        uint3 span=tileSpan(box);
        sums[i]=uint2(product(product(span.x,span.y),span.z),steps);
    }
    boxes[c.leaves+i]=box;
}

void scan(Params c, uint i) {
    uint2 v=sums[c.scanIn+i];
    if(i>=c.stride) {
        uint2 a=sums[c.scanIn+i-c.stride];
        v=uint2(v.x+min(none-v.x,a.x),max(v.y,a.y));
    }
    sums[c.scanOut+i]=v;
    // Refit one level of a binary hierarchy over the same contiguous
    // ranges as the scan. Missing leaves are never read.
    uint width=2*c.stride;
    if(i%width!=0) return;
    uint node=(c.leaves+i)/width;
    Bounds b=boxes[2*node];
    if(i+c.stride<c.bodies) {
        Bounds a=boxes[2*node+1];
        if(b.flags==0) b=a;
        else if(a.flags!=0) {
            b.lo=min(a.lo,b.lo);
            b.hi=max(a.hi,b.hi);
            b.flags|=a.flags;
        }
    }
    boxes[node]=b;
}
void emitTiles(Params c, uint i) {
    uint2 total=uint2(0,1);
    if(c.bodies>0) total=sums[c.scanIn+c.bodies-1];
    if(i==0) {
        resultID[0]=c.localCount;
        resultID[1]=total.x;
        resultID[2]=total.x;
        resultID[3]=total.y;
        resultV[0]=min(total.x,min(c.capacity,c.pairs));
    }
    if(i>=total.x || i>=c.capacity || i>=c.pairs) return;
    uint l=0,r=c.bodies;
    while(l<r) {
        uint m=l+(r-l)/2;
        if(sums[c.scanIn+m].x<=i) l=m+1;
        else r=m;
    }
    Bounds b=boxes[c.leaves+l];
    uint j=i;
    if(l>0) j-=sums[c.scanIn+l-1].x;
    uint3 span=tileSpan(b);
    uint3 cellIndex=uint3(j%span.x,(j/span.x)%span.y,j/span.x/span.y);
    int3 key=tile_origin(b.lo)+int3(cellIndex)*8;
    resultD[3*i]=asuint(key.x);
    resultD[3*i+1]=asuint(key.y);
    resultD[3*i+2]=asuint(key.z);
    resultN[i]=l;
}

struct Hit { float d; float3 n, v; uint2 id; uint corner, owner; float3 weights; };
float3 unit(float3 d, float3 fallback) {
    if(dot(d,d)>0) return normalize(d);
    return fallback;
}
float3 basis(uint axis) { return float3(axis==0?1:0,axis==1?1:0,axis==2?1:0); }
float3 closestWeights(float3 p, float3 a, float3 b, float3 c) {
    float3 ab=b-a, ac=c-a, n=cross(ab,ac);
    float area=dot(n,n);
    float u=dot(cross(p-a,ac),n), v=dot(cross(ab,p-a),n);
    if(area>0 && u>=0 && v>=0 && u+v<=area)
        return float3(area-u-v,u,v)/area;
    float best=farAway;
    float3 weights=0;
    [unroll] for(uint i=0;i<3;++i) {
        float3 x=i==0?a:i==1?b:c;
        float3 y=i==0?b:i==1?c:a;
        float3 edge=y-x;
        float len=dot(edge,edge);
        float t=len>0 ? saturate(dot(p-x,edge)/len) : 0;
        float3 diff=p-lerp(x,y,t);
        float d=dot(diff,diff);
        if(d<best) { best=d; weights=lerp(basis(i),basis((i+1)%3),t); }
    }
    return weights;
}
// Half-open ray crossings: adjacent triangles own opposite sides of an edge.
bool above(float2 a,float2 b) {
    return (a.y>0)!=(b.y>0) && (b.y>a.y ? a.x*b.y>b.x*a.y : a.x*b.y<b.x*a.y);
}
float3 movingVertex(Body b, Frame f, uint j, out float3 vel) {
    float3 a=vertex(b,f.left,j), z=vertex(b,f.right,j);
    float3 x=lerp(a,z,f.alpha);
    vel=(z-a)*f.rate*f.scale+x*f.ds;
    return x*f.scale;
}
Hit mesh(Body b, Frame f, float3 p, float3 exclude=0, uint corner=none, float depth=0) {
    Hit h=(Hit)0;
    h.d=farAway;
    bool inside=false;
    // At a boundary edge the radial contact normal need not be the
    // supporting plane normal. Use the actual moving facet for seams.
    float3 anchor=0, plane=0;
    if(corner!=none) {
        float3 unused;
        anchor=movingVertex(b,f,corner,unused);
        float3 e=movingVertex(b,f,corner+1,unused)-anchor;
        float3 g=movingVertex(b,f,corner+2,unused)-anchor;
        plane=unit(cross(e,g),exclude);
    }
    for(uint j=0;j<3*b.triangles;j+=3) {
        float3 va,vb,vc;
        float3 a=movingVertex(b,f,j,va), z=movingVertex(b,f,j+1,vb), c=movingVertex(b,f,j+2,vc);
        float3 w=closestWeights(p,a,z,c);
        float3 diff=p-(a*w.x+z*w.y+c*w.z);
        float d=dot(diff,diff);
        float3 n=cross(z-a,c-a);
        // Only exclude the first contact from closest-point selection.
        // Ray parity still uses the complete closed surface.
        // Across a tessellation seam, the vector to the adjacent
        // triangle's edge tilts even though its plane is unchanged.
        bool duplicate=false;
        if(corner!=none) {
            float along=dot(diff,exclude);
            // Compare the plane across the full facet. A cosine close
            // to one loses the first-order tilt of a shallow crease.
            float3 heights=float3(dot(a-anchor,plane),dot(z-anchor,plane),dot(c-anchor,plane));
            bool coplanar=all(abs(heights)<=1.e-5*depth);
            // Distinct edges of a slit may be coplanar. Merge only
            // contacts indistinguishable within the radial clearance
            // tolerance when projected onto the first contact normal.
            bool sameContact=coplanar && length(diff)-along<=1.e-5*depth;
            duplicate=j==corner || (along>0 && (length(cross(diff,exclude))<=1.e-5*along || sameContact));
        }
        if(d<h.d && !duplicate) {
            h.d=d;
            h.n=unit(diff,unit(n,float3(1,0,0)));
            h.v=va*w.x+vb*w.y+vc*w.z;
            h.corner=j;
            h.weights=w;
        }
        float2 x=a.yz-p.yz, y=z.yz-p.yz, r=c.yz-p.yz;
        if(n.x!=0 && ((above(x,y)!=above(y,r))!=above(r,x)) && dot(a-p,n)/n.x>0)
            inside=!inside;
    }
    if(h.d==farAway) return h;
    h.d=sqrt(h.d);
    if(b.thickness>0) h.d-=0.5*b.thickness;
    else if(inside && h.d>0) { h.d=-h.d; h.n=-h.n; }
    return h;
}
Hit primitive(Body b, Frame f, float3 p) {
    Hit h=(Hit)0;
    float3 s=abs(f.scale);
    float3 relativeRate=f.ds/f.scale;
    if(b.kind==1) {
        float3 delta=abs(p)-float3(b.x,b.y,b.z)*s;
        float3 outer=max(delta,0);
        uint axis=delta.y>delta.x ? 1 : 0;
        if(delta.z>delta[axis]) axis=2;
        h.d=length(outer)+min(delta[axis],0);
        h.n=unit(outer,basis(axis))*select(p<0,-1.0f,1.0f);
    } else {
        uint k=b.axis;
        float3 axis=basis(k);
        uint radialAxis=s[(k+1)%3]>=s[(k+2)%3] ? (k+1)%3 : (k+2)%3;
        if(b.kind==2 && s[k]>s[radialAxis]) radialAxis=k;
        float radius=b.x*s[radialAxis];
        float axialRate=relativeRate[k];
        relativeRate=relativeRate[radialAxis];
        if(b.kind==4) relativeRate[k]=axialRate;
        float height=b.y*s[k];
        if(b.kind==4) {
            float3 radial=p-axis*p[k];
            float2 d=float2(length(radial)-radius,abs(p[k])-height);
            float2 outer=max(0,d);
            float2 weights=length(outer)>0 ? normalize(outer) : (d.x>d.y ? float2(1,0):float2(0,1));
            h.d=length(outer)+min(0,max(d.x,d.y));
            h.n=unit(radial,basis((k+1)%3))*weights.x+axis*(p[k]<0?-weights.y:weights.y);
        } else {

            float segment=max(0,height-radius);
            float3 v=p-axis*clamp(p[k],-segment,segment);
            h.d=length(v)-radius;
            h.n=unit(v,basis((k+1)%3));
            if(segment>0) h.v=axis*clamp(p[k]/segment,-1,1)*height*(axialRate-relativeRate[k]);
        }
    }
    h.v+=(p-h.n*h.d)*relativeRate;
    return h;
}

int3 keyAt(uint i) { return int3(bricks[4*i],bricks[4*i+1],bricks[4*i+2]); }
int3 unpack(uint i) { return int3(i&7,(i>>3)&7,(i>>6)&7); }
void bake(uint i) {
    uint row=i/512;
    Body b=bodies[bricks[4*row+3]];
    Frame f=(Frame)0;
    f.scale=1;
    f.left=f.right=none;
    b.thickness=0;
    sdf[i]=mesh(b,f,float3(keyAt(row)+unpack(i))*b.pitch).d;
}
// The local field supplies a Lipschitz lower bound. Refine potential
// winners on actual triangles so anisotropy and sub-voxel shells survive.
float lowerBound(Body b, Frame f, float3 p) {
    if(any(f.scale==0)) return -farAway;
    float3 x=p/f.scale;
    if(any(abs(x/b.pitch)>=2147483648.0f)) return -farAway;
    int3 v=int3(round(x/b.pitch));
    int3 key=tile_origin(v);
    uint l=b.tiles, r=l+b.tileCount;
    while(l<r) {
        uint m=l+(r-l)/2;
        int3 k=keyAt(m);
        if(all(k==key)) {
            float d=sdf[512*m+cell(v)];
            if(b.thickness>0) d=abs(d);
            d-=length(x-float3(v)*b.pitch);
            float3 s=abs(f.scale);
            return d*(d<0 ? max(s.x,max(s.y,s.z)) : min(s.x,min(s.y,s.z)))-0.5*b.thickness;
        }
        if(k.x!=key.x ? k.x<key.x : k.y!=key.y ? k.y<key.y : k.z<key.z) l=m+1;
        else r=m;
    }
    return -farAway;
}
Hit distanceAt(Body b, Frame f, float3 p, float3 exclude, uint corner, float depth) {
    Hit h;
    if(b.triangles>0) h=mesh(b,f,p,exclude,corner,depth+b.margin+.5*b.thickness);
    else h=primitive(b,f,p);
    h.d-=b.margin;
    return h;
}
// A segment meets a padded triangle at its face, an edge or a vertex.
// Test the projection through the face, the two ends and all edge pairs.
float segmentGap(float3 p, float3 u, float3 a, float3 v) {
    float uu=dot(u,u), vv=dot(v,v), uv=dot(u,v);
    float3 r=p-a;
    float ur=dot(u,r), vr=dot(v,r);
    float3 n=cross(u,v);
    float det=dot(n,n);
    float s=det>0 ? saturate((uv*vr-vv*ur)/det) : 0;
    float t=vv>0 ? saturate((uv*s+vr)/vv) : 0;
    s=saturate((uv*t-ur)/uu);
    return length(r+u*s-v*t);
}
bool triangleCrosses(float3 p, float3 edge, float3 a, float3 b, float3 c, float pad) {
    float3 n=cross(b-a,c-a);
    float slope=dot(edge,n);
    if(slope!=0) {
        float t=dot(a-p,n)/slope;
        // Allow for roundoff at segment endpoints and shared edges.
        const float eps=8*1.1920929e-7;
        if(abs(t)<=1+eps) {
            // Evaluate each shared edge from the same two endpoints.
            // Computing the third barycentric weight as 1-u-v can
            // open a crack when adjacent triangles round differently.
            float3 x=p+t*edge;
            float tolerance=-eps*dot(n,n);
            if(dot(cross(a-x,b-x),n)>=tolerance && dot(cross(b-x,c-x),n)>=tolerance &&
               dot(cross(c-x,a-x),n)>=tolerance) return true;
        }
    }
    for(int side=-1;side<=1;side+=2) {
        float3 x=p+edge*side;
        float3 w=closestWeights(x,a,b,c);
        if(length(x-(a*w.x+b*w.y+c*w.z))<=pad) return true;
    }
    return segmentGap(p-edge,2*edge,a,b-a)<=pad ||
           segmentGap(p-edge,2*edge,b,c-b)<=pad ||
           segmentGap(p-edge,2*edge,c,a-c)<=pad;
}
bool crosses(Body b, Frame f, float3 p, float3 edge, Hit center) {
    if(center.d<=0) return true;
    if(b.triangles>0) {
        for(uint j=0;j<3*b.triangles;j+=3) {
            float3 unused;
            float3 a=movingVertex(b,f,j,unused);
            float3 z=movingVertex(b,f,j+1,unused);
            float3 c=movingVertex(b,f,j+2,unused);
            if(triangleCrosses(p,edge,a,z,c,b.margin+0.5*b.thickness)) return true;
        }
        return false;
    }
    if(center.d>length(edge)) return false;
    // Primitive fields are convex outside. Bracket their minimum along
    // the edge using the normal derivative, down to float precision.
    // A supporting plane separates both endpoints from the convex body.
    if(center.d>abs(dot(center.n,edge))) return false;
    if(dot(center.n,edge)>0) edge=-edge;
    float lo=0, hi=1;
    float t=1;
    for(uint k=0;k<=24;++k) {
        Hit h=primitive(b,f,p+edge*t);
        if(h.d<=b.margin) return true;
        if(dot(h.n,edge)<0) lo=t;
        else hi=t;
        if(lo==hi) break;
        t=(lo+hi)*0.5;
    }
    return false;
}
// Manifold emits outward-wound convex hulls. In asset coordinates the
// intersection of their inward half spaces clips the dual edge exactly,
// including negative scales. Rounded margins still need edge distances.
bool hullCrosses(Body b, float3 p, float3 edge) {
    float lo=-1, hi=1;
    for(uint j=0;j<3*b.triangles;j+=3) {
        float3 a=read3(geometry,b.first+j);
        float3 n=cross(read3(geometry,b.first+j+1)-a,read3(geometry,b.first+j+2)-a);
        float d=dot(a-p,n), slope=dot(edge,n);
        if(slope>0) hi=min(hi,d/slope);
        else if(slope<0) lo=max(lo,d/slope);
        else if(d<0) return false;
        if(lo>hi) return false;
    }
    return true;
}
Hit query(Params c, float3 x, float3 face, float limitD, uint skipBody=none, float3 skipNormal=0, uint skipCorner=none, float skipDepth=0) {
    Hit best=(Hit)0;
    best.d=limitD;
    // Stackless left-first traversal. Empty suffixes of the last
    // level need no padding, the first leaf of each node is known.
    uint node=1, width=c.leaves, first=0;
    while(first<c.bodies) {
        Bounds region=boxes[node];
        float3 low=float3(region.lo)*c.h;
        float3 high=float3(region.hi)*c.h;
        // Cover rounding in division by h, conversion to lattice coordinates
        // and multiplication back to world space, even beyond 2^24 voxels.
        float3 error=4.76837158203125e-7*max(abs(low),abs(high));
        float3 delta=max(low-x,x-high)-error;
        float reach=any(face!=0) ? length(face) : max(0.0f,best.d);
        bool visit=region.flags!=0 && all(delta<=reach);
        if(visit && width>1) {
            node*=2;
            width/=2;
            continue;
        }
        uint i=first;
        first+=width;
        if(first<c.bodies) {
            while((node&1)!=0) { node/=2; width*=2; }
            node++;
        }
        if(!visit) continue;
        Body b=bodies[i];
        if(i==skipBody && b.triangles==0) continue;
        uint2 filter=uint2(c.emitterLo,c.emitterHi);
        if(any(filter!=0) ? any(b.id!=filter) : b.emitter!=0) continue;
        Frame f=frames[i];
        if(all(f.q==0)) continue;
        float3 p=rotateQ(inverseQ(f.q),x-f.p);
        p=rotateQ(inverseQ(orientation(b)),p-shift(b)*f.scale);
        float3 parentRate=f.ds;
        f.scale*=scaleOf(b);
        f.ds*=scaleOf(b);
        if(b.triangles>0 && f.left==none && f.right==none) {
            // Reject in the exact pose's local bounds before testing the
            // sparse distance band. A missing brick does not imply empty.
            float3 outside=abs(p)-abs(f.scale)*float3(b.x,b.y,b.z);
            float limit=min(best.d,any(face!=0)?reach:farAway);
            if(any(outside>max(0.,limit)+b.margin+.5*b.thickness)) continue;
            if(lowerBound(b,f,p)-b.margin>limit) continue;
        }
        bool segment=any(face!=0);
        float3 edge=0;
        bool hull=segment && b.kind==5 && b.margin==0 && all(f.scale!=0);
        if(segment) {
            edge=rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),face));
            if(hull && !hullCrosses(b,p/f.scale,edge/f.scale)) continue;
        }
        float3 exclude=i==skipBody ? rotateQ(inverseQ(orientation(b)),rotateQ(inverseQ(f.q),skipNormal)):0;
        Hit h=distanceAt(b,f,p,exclude,i==skipBody ? skipCorner:none,skipDepth);
        // The coverage centre only asks whether any solid is in reach.
        if(c.op==6 && !segment && h.d<limitD) return h;
        if(segment && !hull && !crosses(b,f,p,edge,h)) continue;
        h.n=rotateQ(f.q,rotateQ(orientation(b),h.n));
        if(h.d>best.d || (h.d==best.d && any(best.id!=0) && !lessID(b.id,best.id))) continue;
        h.id=b.id; h.owner=i;
        float3 wall=x-h.n*h.d;
        h.v=f.v+cross(f.w,wall-f.p)+rotateQ(f.q,shift(b)*parentRate+rotateQ(orientation(b),h.v));
        best=h;
    }
    return best;
}
void stencilQuery(Params c, uint i) {
    float3 p=asfloat(int3(inputData[8*i],inputData[8*i+1],inputData[8*i+2]));
    float pad=8.*1.1920929e-7*(c.spacing+max(abs(p.x),max(abs(p.y),abs(p.z))));
    float reach=1.733*c.spacing+pad;
    Hit nearest=query(c,p,0,reach);
    uint mask=0;
    if(nearest.d<reach) {
        for(uint a=0;a<4;++a) {
            float3 shift=0;
            if(a<3) shift[a]=.5;
            float3 base=floor(p/c.spacing+shift)-shift;
            for(uint k=0;k<8;++k) {
                float3 x=(base+float3(k&1,(k>>1)&1,k>>2))*c.spacing;
                float3 edge=.5*(x-p);
                if(length(x-p)+pad<nearest.d) continue;
                // Pad both endpoints by coordinate roundoff so a corner on
                // the wall stays excluded as the marker moves.
                float3 span=edge*(1+pad/max(length(edge),pad));
                if(query(c,p+edge,span,farAway).d<farAway)
                    mask|=1u<<(8*a+k);
            }
        }
    }
    resultD[i]=mask;
}
// A nearest-surface push can cross the other boundary of a closing
// gap. Resolve both constraints, including a vanishing fluid interval.
float3 clearancePoint(Params c,float3 x,Hit h,out Hit other,out Hit exitWall) {
    exitWall=(Hit)0;
    float radius=c.spacing;
    float3 q=x+(radius-h.d)*h.n;
    other=query(c,q,0,radius);
    if(other.d>=radius || dot(h.n,other.n)>=0)
        return q+(radius-other.d)*other.n;
    // Search in the tangent plane of the squeezed layer. Stay between
    // the walls while moving to the nearest available free edge. Test
    // the whole path so a third, thin wall cannot be skipped.
    float3 mid=q+.5*(radius-other.d)*other.n;
    float3 u=normalize(cross(h.n,abs(h.n.z)<.75 ? float3(0,0,1) : float3(0,1,0)));
    float3 v=cross(h.n,u);
    uint active=15;
    for(uint k=1;k<=64 && active!=0;++k) {
        for(uint dir=0;dir<4;++dir) {
            if((active&(1u<<dir))==0) continue;
            float3 ray=(dir<2 ? u:v)*((dir&1)!=0 ? -radius:radius);
            float3 at=mid+float(k)*ray;
            if(query(c,at-.5*ray,.5*ray,farAway).d<farAway) {
                active&=~(1u<<dir);
                continue;
            }
            Hit edge=query(c,at,0,radius);
            float3 next=at+edge.n*(radius-edge.d);
            Hit wall=query(c,next,0,radius*(1.+1.e-5));
            if(wall.d>=radius*(1.-1.e-5)) {
                exitWall=wall;
                return next;
            }
        }
    }
    // No resolved exit within the search budget. Keep the centre in
    // the remaining gap instead of projecting through the opposite wall.
    return mid;
}
void projectQuery(Params c,uint i) {
    float3 x=asfloat(int3(inputData[3*i],inputData[3*i+1],inputData[3*i+2]));
    Hit h=query(c,x,0,c.spacing);
    float3 delta=0;
    Hit other=(Hit)0;
    Hit exitWall=(Hit)0;
    if(h.d<c.spacing) delta=clearancePoint(c,x,h,other,exitWall)-x;
    // Split the incoming sweep before replacing the impact normals.
    // The second distance was sampled after the first push.
    float after=0;
    if(h.d<c.spacing) {
        float3 travel=asfloat(uint3(queryData[3*i],queryData[3*i+1],queryData[3*i+2]));
        float closing=dot(h.v-travel,h.n), second=dot(other.v-travel,other.n);
        float depth=c.spacing-h.d;
        if(closing>0) after=depth/closing;
        if(second>0) after=max(after,(c.spacing-other.d+depth*dot(h.n,other.n))/second);
    }
    resultD[9*c.stride+i]=asuint(after);
    resultD[10*c.stride+i]=asuint(h.d);
    if(exitWall.d>0) {
        // An exit can lie on two walls. Collect both active constraints
        // here rather than continuing to enforce the old closing gap.
        h=exitWall;
        other=(Hit)0;
        if(any(h.n!=0)) other=query(c,x+delta,0,c.spacing*(1.+1.e-5),h.owner,h.n,h.corner,h.d);
    }
    for(uint a=0;a<3;++a) {
        resultD[3*i+a]=asuint(delta[a]);
        resultD[3*(c.stride+i)+a]=asuint(other.n[a]);
        resultD[3*(2*c.stride+i)+a]=asuint(other.v[a]);
        resultN[3*i+a]=asuint(h.n[a]);
        resultV[3*i+a]=asuint(h.v[a]);
    }
}
void pointQuery(Params c, uint i) {
    uint j=i-c.pageBase;
    float3 x=asfloat(int3(inputData[3*(i-c.offset)],inputData[3*(i-c.offset)+1],inputData[3*(i-c.offset)+2]));
    Hit h=query(c,x,0,c.spacing);
    resultD[i-c.stride]=asuint(h.d);
    bool flow=(c.emitterLo|c.emitterHi)!=0;
    uint k=(flow ? 3 : 2)*(i-c.scanIn);
    resultID[k]=h.id.x;
    resultID[k+1]=h.id.y;
    if(flow) {
        float value=1;
        if(c.corners!=0 && any(h.id!=0) && h.corner+2<c.corners) {
            // Point queries do not need the face directory. Binding 23
            // carries scalar weights for the queried mesh's corners.
            value=0;
            for(uint a=0;a<3;++a) value+=h.weights[a]*asfloat(queryData[h.corner+a]);
        }
        resultID[k+2]=asuint(value);
    }
    for(uint a=0;a<3;++a) {
        resultN[3*j+a]=asuint(h.n[a]);
        resultV[3*j+a]=asuint(h.v[a]);
    }
}
float2 gasAt(int3 x, bool thermal);
bool faceCenter(Params c, uint i, out float3 p, out uint axis, out uint j) {
    uint row=c.offset+i/1728;
    uint slot=i%1728;
    j=(row-c.pageBase)*1728+slot;
    p=0; axis=0;

    if(row>=queryData[0]) return false;
    p=float3(inputData[3*row],inputData[3*row+1],inputData[3*row+2]);
    axis=slot/512;
    if(slot<1536) {
        p+=float3(unpack(slot))-0.5*basis(axis);
    } else {
        axis=(slot-1536)/64;
        int3 other=int3(p);
        if(other[axis]<2147483640) {
            other[axis]+=8;
            if(tile_row(other,inputData,lookup,queryData[1])!=none) return false;
        }
        p[axis]+=7.5;
        p[axis==0?1:0]+=slot%8;
        p[axis==2?1:2]+=(slot/8)%8;
    }
    if(c.op==7) {
        if(resultID[j]==0) return false;
        // All sixteen patches see the same pressure jump and heat.
        // Without either load, even the owning body is immaterial.
        int3 right=int3(round(p+.5*basis(axis)));
        float2 a=gasAt(right-int3(basis(axis)),c.corners!=0);
        float2 b=gasAt(right,c.corners!=0);
        if(c.scanOut!=0 && slot<1536 && (resultN[4*j+1]!=0 || resultN[4*j+3]!=0)) return true;
        return a.x!=b.x || max(a.y,b.y)>=623.;
    }
    return query(c,p*c.spacing,0,.75*c.spacing).d<.75*c.spacing;
}

// A split signed fixed-point sum (32 fractional bits). The carry counts
// wraps of the low word regardless of scheduling. No float atomics or
// 64-bit shader capability required on either backend.
void accumulateImpulse(uint slot, float x) {
    if(x==0) return;
    uint whole=uint(abs(x)), fraction=uint(round(frac(abs(x))*4294967296.));
    uint low=x<0 ? 0u-fraction : fraction;
    uint high=x<0 ? 0u-whole-uint(fraction!=0) : whole;
    uint old;
    InterlockedAdd(resultV[slot],low,old);
    InterlockedAdd(resultV[slot+1],high+uint(old+low<old));
}
// Positive work can be much smaller than a representable impulse.
// Keep another 32 fractional bits and propagate each wrap independently.
void accumulatePositive(uint slot, uint fineSlot, float x) {
    if(x<=0) return;
    float scaled=frac(x)*4294967296.;
    uint fine=uint(round(frac(scaled)*4294967296.)), old;
    InterlockedAdd(resultV[fineSlot],fine,old);
    uint low=uint(scaled)+uint(old+fine<old);
    InterlockedAdd(resultV[slot],low,old);
    InterlockedAdd(resultV[slot+1],uint(x)+uint(old+low<old));
}
// Pose has already run. Its three position slots now hold projected flux.
// Whole-face projected velocity on either side of the adjacent cell.
float incident(int3 x, uint row, uint axis, bool high) {
    if(row==none) return 0;
    uint2 slot=uint2(row,negative_face(axis,cell(x)));
    if(high) {
        int3 y=x+int3(basis(axis));
        uint next=tile_row(tile_origin(y),inputData,lookup,queryData[1]);
        slot=positive_face(row,axis,cell(x),next);
    }
    uint i=1728*slot.x+slot.y;
    const uint n=(268435456/6912)*1728;
    if(i<n) return startP[i];
    if(i<2*n) return endP[i-n];
    return knotP[i-2*n];
}
float2 gasAt(int3 x, bool thermal) {
    uint row=tile_row(tile_origin(x),inputData,lookup,queryData[1]);
    if(row==none) return 0;
    uint i=512*row+cell(x);
    return float2(asfloat(resultD[i]),thermal ? asfloat(resultN[i]) : 0.);
}
float4 faceSample(Params c, float3 center, uint axis, uint k, uint face) {
    float3 u=basis((axis+1)%3), v=basis((axis+2)%3);
    float3 x=center+u*((k%4+0.5)*0.25-0.5)+v*((k/4+0.5)*0.25-0.5);
    Hit hit=query(c,x*c.spacing,0.5*c.spacing*basis(axis),farAway);
    if(c.op==7 && hit.d<farAway) {
        // The two fluid cells exert opposite tractions on the same blocked
        // patch. Outside sparse support the gauge pressure is zero.
        int3 right=int3(round(center+.5*basis(axis)));
        float2 a=gasAt(right-int3(basis(axis)),c.corners!=0);
        float2 b=gasAt(right,c.corners!=0);
        uint base=24*bodies[hit.owner].receiver;
        float impulse=(a.x-b.x)*c.spacing*c.spacing*c.seconds/16;
        Frame frame=frames[hit.owner];
        float3 offset=asfloat(uint3(resultV[base+13],resultV[base+14],resultV[base+15]));
        float3 arm=x*c.spacing-frame.p-rotateQ(frame.q,frame.scale*offset);
        float3 load=basis(axis)*impulse;
        if(c.scanOut!=0 && face%1728<1536) {
            for(uint t=1;t<=2;t++) {
                uint dir=(axis+t)%3;
                uint slot=4*face+2*(t-1);
                float mass=asfloat(resultN[slot+1]);
                if(mass<=0) continue;
                float shear=asfloat(resultN[slot])-mass*hit.v[dir];
                load[dir]=shear;
                // Only the resultant at this surface sample drives
                // the receiver. Counterflow dissipation stays in water.
                accumulatePositive(base+16,base+20,shear*shear/mass);
                accumulatePositive(base+18,base+21,abs(shear));
            }
        }
        // query evaluates the rigid velocity at the projected wall.
        float3 torque=cross(arm,load)-cross(hit.n*hit.d,load-basis(axis)*impulse);
        if(impulse!=0) {
            bool high=abs(a.x)<abs(b.x);
            int3 near=high ? right : right-int3(basis(axis));
            // Closing speed is far-face inflow plus h times the column source.
            uint row=tile_row(tile_origin(near),inputData,lookup,queryData[1]);
            float sign=high ? -1. : 1.;
            float speed;
            if(c.scanIn!=0) {
                // Liquid supplies volume restoration and incident column recoil.
                speed=incident(near,row,axis,high)+sign*c.spacing*knotF[c.scanIn*row+cell(near)];
            } else {
                // Gas uses projected divergence so a sealed component cannot
                // spend incompatible expansion. Far-face terms cancel.
                speed=incident(near,row,axis,!high);
                for(uint t=0;t<3;++t) if(t!=axis)
                    speed+=sign*(incident(near,row,t,true)-incident(near,row,t,false));
            }
            // Pressure acts even at stagnation. Only incoming flow
            // supplies closing speed: outflow at the far face cannot
            // pull the boundary. Count every patch in the denominator.
            accumulatePositive(base+16,base+20,impulse*(speed-hit.v[axis]));
            accumulatePositive(base+18,base+21,abs(impulse));
        }
        accumulateImpulse(base+22,-dot(load,hit.v));
        for(uint j=0;j<3;++j) accumulateImpulse(base+2*j,load[j]);
        for(uint j=0;j<3;++j) accumulateImpulse(base+6+2*j,torque[j]);
        if(max(a.y,b.y)>=623.) InterlockedOr(resultV[base+12],0x80000000u);
    }
    return hit.d<farAway ? float4(1,hit.v) : float4(0);
}
// Compact the surviving faces within a workgroup. Neighbouring lanes
// trace the same face's 16 segments, then sum in original sample order.
groupshared uint faceCount;
groupshared float3 centers[64];
groupshared uint axes[64], outputs[64];
groupshared float4 hits[64];
// Swept bounds include both entering and departing solids. On later
// substeps only moving leaves can invalidate cached coverage.
bool touches(Params c, float3 lo, float3 hi) {
    uint node=1, width=c.leaves, first=0;
    while(first<c.bodies) {
        Bounds b=boxes[node];
        float3 low=float3(b.lo)*c.h, high=float3(b.hi)*c.h;
        float3 error=4.76837158203125e-7*max(abs(low),abs(high));
        if(b.flags!=0 && (c.stride==0 || (b.flags&2u)!=0) && all(low-error<=hi) && all(high+error>=lo)) {
            if(width==1) return true;
            node*=2;
            width/=2;
            continue;
        }
        first+=width;
        if(first<c.bodies) {
            while((node&1)!=0) { node/=2; width*=2; }
            node++;
        }
    }
    return false;
}
void faceQuery(Params c, uint index, uint lane) {
    index=(index/64)*c.groupFaces+lane;
    bool valid=lane<c.groupFaces && index<c.count;
    uint row=c.offset+(c.base+index-lane)/1728;
    bool active=false;
    if(row<queryData[0]) {
        float3 origin=float3(inputData[3*row],inputData[3*row+1],inputData[3*row+2]);
        active=touches(c,(origin-1.25)*c.spacing,(origin+8.25)*c.spacing);
    }
    if(!active) {
        if(c.op==6 && c.stride==0 && valid) {
            uint j=(c.offset-c.pageBase)*1728+c.base+index;
            resultD[j]=resultN[j]=0;
        }
        return;
    }
    if(lane==0) faceCount=0;
    GroupMemoryBarrierWithGroupSync();
    if(valid) {
        float3 p;
        uint axis, j;
        if(faceCenter(c,c.base+index,p,axis,j)) {
            // Even a mixed tile can have stationary faces. Include the
            // centre test and all patch queries (3/8 offset + 1/2 reach).
            float3 x=p*c.spacing;
            if(c.op!=6 || c.stride==0 || touches(c,x-c.spacing,x+c.spacing)) {
                uint slot;
                InterlockedAdd(faceCount,1,slot);
                centers[slot]=p;
                axes[slot]=axis;
                outputs[slot]=j;
            }
        } else if(c.op==6) resultD[j]=resultN[j]=0;
    }
    GroupMemoryBarrierWithGroupSync();
    for(uint first=0;first<faceCount;first+=4) {
        uint slot=first+lane/16, k=lane%16;
        if(slot<faceCount) {
            uint axis=axes[slot];
            hits[lane]=faceSample(c,centers[slot],axis,k,outputs[slot]);
        }
        GroupMemoryBarrierWithGroupSync();
        if(c.op==6 && lane<4 && first+lane<faceCount) {
            float covered=0;
            float3 velocity=0;
            for(uint sample=0;sample<16;++sample) {
                float4 h=hits[16*lane+sample];
                if(h.x>0) { covered+=1; velocity+=h.yzw; }
            }
            uint j=outputs[first+lane];
            resultD[j]=asuint(covered/16);
            uint a=axes[first+lane];
            resultN[j]=covered>0 ? asuint(velocity[a]/covered) : 0;
            // Only covered faces supply tangential shear. Keep both
            // components from the very same samples as the normal flux.
            if(c.scanOut!=0 && covered>0) {
                resultN[j+c.scanOut]=asuint(velocity[(a+1)%3]/covered);
                resultN[j+2*c.scanOut]=asuint(velocity[(a+2)%3]/covered);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}


[shader("compute")]
[numthreads(64,1,1)]
void collider_faces(uint3 tid : SV_DispatchThreadID) {
    faceQuery(args[0],tid.x,tid.x%64);
}

[shader("compute")]
[numthreads(64,1,1)]
void collider_service(uint3 tid : SV_DispatchThreadID) {
    Params c=args[0];
    if(tid.x>=c.count) return;
    uint i=c.base+tid.x;
    switch(c.op) {
        case 0: bake(i); break;
        case 1: case 4: pose(c,i); break;
        case 2: scan(c,i); break;
        case 3: emitTiles(c,i); break;
        case 10: projectQuery(c,i); break;
        case 9: stencilQuery(c,i); break;
        case 5: pointQuery(c,i); break;
        case 8: {
            uint base=24*i;
            // The sign bit marks any hot patch during this substep.
            uint exposure=resultV[base+12];
            float hot=abs(asfloat(exposure));
            if(hot<.25) hot=(exposure>>31)!=0 ? hot+c.seconds : 0.;
            resultV[base+12]=asuint(hot);
            break;
        }

    }
}
