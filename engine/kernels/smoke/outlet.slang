// SPDX-License-Identifier: MIT OR Apache-2.0
// A finite outlet footprint must not seed the far side of a thin wall.
// Walk from the receiving centre toward the rupture. A source embedded
// in a solid may vent at its surface, but cannot cross a free-air gap
// behind that surface and then enter a second solid.
bool occluded(int3 x, float3 ray, bool surfaceContact) {
    int3 stepDir=int3(sign(ray));
    float3 stride=1/max(abs(ray),float3(1e-8));
    float3 next=.5*stride;
    bool blocked=false;
    for(;;) {
        float t=min(next.x,min(next.y,next.z));
        if(t>=1) break;
        // Cross tied edges together so swapping Y and Z cannot change
        // which of two adjacent faces casts a shadow.
        int3 y=x;
        bool closed=false;
        for(uint a=0;a<3;++a) {
            if(next[a]>t+1e-6) continue;
            int3 offset=stepDir[a]*axisVector(a);
            uint f=locate(stepDir[a]>0 ? x+offset : x);
            if(f==none) return false;
            closed=closed || openFace[faceAt(f,none,a,false)]==0;
            next[a]+=stride[a];
            y+=offset;
        }
        if(closed) blocked=true;
        else if(blocked) return true;
        x=y;
    }
    // A directed mesh contact is on the surface itself. Its incident
    // half-space already excludes the opposite side of the sheet.
    if(!blocked || surfaceContact) return false;
    // Only an enclosed source cell may vent through its own surface.
    // An open cell behind a sheet is separated even one face away.
    uint s=locate(x);
    if(s==none) return true;
    for(uint a=0;a<3;++a) {
        if(openFace[faceAt(s,none,a,false)]>0 ||
           openFace[faceAt(s,locate(x+axisVector(a)),a,true)]>0) return true;
    }
    return false;
}
float openArea(uint i, int3 x) {
    float area=0;
    for(uint axis=0;axis<3;++axis) {
        int3 y=x; y[axis]++;
        area+=openFace[faceAt(i,none,axis,false)]+openFace[faceAt(i,locate(y),axis,true)];
    }
    return area;
}
// Classify the incident half-space in grid coordinates. Relative
// offsets retain the same sign in both passes even if the world-space
// distance calculation contracts x*h-origin into one instruction.
bool incidentSide(int3 cell,float3 incident,float3 origin,float h) {
    float3 offset=float3(cell)-origin/h;
    return dot(offset,incident)>=0;
}
float admission(Params c,float aperture) {
    return c.burn>0 ? 1. : saturate(aperture/4);
}
float outletWeight(float r2, float sigma) {
    return exp(-.5*r2/(sigma*sigma));
}
