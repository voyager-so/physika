// SPDX-License-Identifier: MIT OR Apache-2.0
#include "common.slang"
[[vk::binding(4,0)]] WritableScalars scalars;
[[vk::binding(8,0)]] FaceField mac;
[[vk::binding(11,0)]] FaceField aperture;
[[vk::binding(14,0)]] FaceField volume;

// A 64-lane slab repeatedly samples the same tile and its halo.
// Resolve those sparse rows once per group, including missing tiles.
// Long characteristics can still leave this neighbourhood.
#ifndef PHYSIKA_CPP
groupshared uint nearby[27];
groupshared uint3 centre;
void prepareTrace(uint i) {
    uint lane=i&63;
    if(lane<27) {
        uint3 origin=uint3(key(keys,i/512));
        if(lane==0) centre=origin;
        uint3 offset=uint3(lane%3,(lane/3)%3,lane/9);
        nearby[lane]=tile_row(int3(origin+8u*offset-8u),keys,lookup,size[1]);
    }
    GroupMemoryBarrierWithGroupSync();
}
#endif
uint traceCell(int3 x) {
#ifndef PHYSIKA_CPP
    uint3 p=uint3(x)-centre+8u;
    if(all(p<24u)) {
        uint3 t=p>>3;
        uint r=nearby[t.x+3*t.y+9*t.z];
        return r==none ? none : r*512+cell(x);
    }
#endif
    return locate(x);
}

// Coordinates are relative to the destination lattice site. A MAC component
// lives half a cell below the cell lattice on its own axis.
uint faceIndex(int3 x,uint a) {
    uint j=traceCell(x);
    if(j!=none) return faceAt(j,none,a,false);
    if(x[a]==(-2147483647-1)) return none;
    uint k=traceCell(x-axisVector(a));
    return k==none ? none : faceAt(k,none,a,true);
}
float faceValue(FaceField field,int3 x,uint a) {
    uint f=faceIndex(x,a);
    return f==none ? 0 : field[f];
}
float3 carrier(int3 x,uint a) {
    float3 v;
    for(uint b=0;b<3;++b) {
        int3 e=axisVector(b), y=x-axisVector(a);
        v[b]=a==b ? faceValue(volume,x,b) :
            .25*(faceValue(volume,x,b)+faceValue(volume,x+e,b)+faceValue(volume,y,b)+faceValue(volume,y+e,b));
    }
    return v;
}
// A corner touches more than one face. Require all shortest routes
// to be open so a rotation cannot select a different route through a wall.
bool connected(int3 fromCell,int3 toCell) {
    if(traceCell(toCell)==none) return false;
    for(uint d=0;d<3;++d) {
        if(fromCell[d]==toCell[d]) continue;
        uint b=(d+1)%3, c=(d+2)%3;
        int3 face=fromCell;
        face[d]=max(fromCell[d],toCell[d]);
        uint rows=fromCell[b]==toCell[b] ? 1 : 2;
        uint cols=fromCell[c]==toCell[c] ? 1 : 2;
        for(uint j=0;j<rows;++j)
            for(uint k=0;k<cols;++k) {
                face[b]=j==0 ? fromCell[b] : toCell[b];
                face[c]=k==0 ? fromCell[c] : toCell[c];
                if(faceValue(aperture,face,d)==0) return false;
                int3 neighbour=face;
                neighbour[d]=toCell[d];
                if(traceCell(neighbour)==none) return false;
            }
    }
    return true;
}
// Scalar retries do not shorten the momentum interval. A long face
// characteristic must stay in connected air, even if its endpoint is
// another allocated island. Start on the travelling side of the MAC face.
bool crossesBarrier(int3 x,float3 delta,uint a,out int3 endCell) {
    endCell=x;
    int3 dir=int3(sign(delta));
    if(faceValue(aperture,x,a)==0) return true;
    uint3 cellKey=uint3(x)^0x80000000u;
    if(dir[a]<0) {
        if(cellKey[a]==0) return true;
        cellKey[a]--;
    }
    float3 stride=1/max(abs(delta),float3(1e-20));
    float3 next=.5*stride;
    next[a]=stride[a];
    for(;;) {
        int3 cellPos=int3(cellKey^0x80000000u);
        if(traceCell(cellPos)==none) return true;
        float t=min(next.x,min(next.y,next.z));
        if(t>=1) { endCell=cellPos; return false; }
        for(uint b=0;b<3;++b) {
            if(next[b]!=t) continue;
            uint k=cellKey[b]+uint(dir[b]);
            if((k<cellKey[b])!=(dir[b]<0)) return true;
            cellKey[b]=k;
            next[b]+=stride[b];
        }
        if(!connected(cellPos,int3(cellKey^0x80000000u))) return true;
    }
}
float sampleFace(FaceField u,
                   int3 x,float3 delta,uint a,out float low,out float high) {
    // Trace in biased unsigned coordinates so a long displacement cannot
    // overflow signed addition or wrap onto a distant sparse tile.
    low=high=0;
    if(!all(abs(delta)<4294967296.0)) return 0;
    bool extended=dot(delta,delta)>1;
    int3 endCell=x;
    if(extended && crossesBarrier(x,delta,a,endCell)) {
        low=high=faceValue(u,x,a);
        return low;
    }
    float3 offset=floor(delta);
    uint3 distance=uint3(abs(offset));
    uint3 origin=uint3(x)^0x80000000u;
    uint3 room=select(offset<0,origin,~origin);
    // A lower corner just below INT_MIN can still interpolate the first
    // valid lattice site. In that case only the upper corner is in range.
    bool3 below=(offset<0)&(distance>room);
    if(any(distance-uint3(below)>room)) return 0;
    uint3 base=select(offset<0,origin-distance,origin+distance);
    float3 t=delta-offset;
    float value=0, weight=0;
    low=3.402823e38; high=-low;
    for(uint k=0;k<8;++k) {
        int3 b=int3(k&1,(k>>1)&1,k>>2);
        uint3 corner=base+uint3(b);
        int3 y=int3(corner^0x80000000u);
        float3 w=lerp(1-t,t,float3(b));
        float fraction=w.x*w.y*w.z;
        bool outside=any((corner<base)!=below);
        if(extended) {
            // The two axial faces bound the endpoint cell. Transverse
            // corners may be across a wall even when the trace is clear.
            if(outside || fraction==0) continue;
            int3 probe=y;
            probe[a]=endCell[a];
            if(!connected(endCell,probe)) continue;
        }
        float donor=outside ? 0 : faceValue(u,y,a);
        weight+=fraction;
        low=min(low,donor); high=max(high,donor);
        value+=donor*fraction;
    }
    if(!extended) return value;
    if(weight>0) return value/weight;
    low=high=faceValue(u,x,a);
    return low;
}
// Shared by the scalar and pigment sweeps. A positive correction
// returns mass from the downwind predictor to the upwind cell.
float3 fluxCorrection(float flux,float3 upwind,float3 downwind) {
    return .5*flux*(upwind-downwind);
}

// Signed fraction of the donor volume crossing one face. Both incident
// cells use the same MAC sample and cut-cell area, including at tile seams.
float courant(Params c,uint i,uint j,uint a,uint side) {
    uint f=faceAt(i,j,a,side!=0);
    float fall=c.settling*float3(c.upX,c.upY,c.upZ)[a];
    float flux=(mac[f]-fall)*aperture[f]*(c.dt/c.h);
    return side==0 ? -flux : flux;
}

// Each channel gets separate budgets for adding and removing material.
// Six four-bit fractions fit exactly in the existing float scratch slot.
// Round down so quantization cannot enlarge a budget.
uint budget(float3 room,float3 requested) {
    uint3 levels=uint3(15*saturate(room/select(requested>0,requested,float3(1))));
    return levels.x+(levels.y<<4)+(levels.z<<8);
}
float limitFace(uint here,uint there,float delta) {
    uint gain=delta>0 ? here : there;
    uint loss=delta>0 ? there : here;
    return float(min(gain&15,(loss>>12)&15))/15;
}
