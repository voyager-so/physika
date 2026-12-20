// SPDX-License-Identifier: MIT OR Apache-2.0
// One emitter's collider query at the substep pose, in cell-centre order.
// Query separately from obstacles so an outlet cannot close its own faces.
struct Flow {
    uint idLo, idHi, count;
    float h, thickness, volume, inheritVelocity, normalVelocity;
};
[[vk::binding(0,0)]] StructuredBuffer<Flow> flow;
[[vk::binding(1,0)]] StructuredBuffer<float> prototype;
[[vk::binding(2,0)]] StructuredBuffer<float> positions;
[[vk::binding(3,0)]] StructuredBuffer<float> distances;
[[vk::binding(4,0)]] StructuredBuffer<float> normals;
[[vk::binding(5,0)]] StructuredBuffer<float> velocities;
[[vk::binding(6,0)]] StructuredBuffer<uint> ids;
[[vk::binding(7,0)]] StructuredBuffer<float> masks;
[[vk::binding(8,0)]] RWStructuredBuffer<float> outputSamples;
[shader("compute")]
[numthreads(64,1,1)]
void smoke_voxelize(uint3 tid:SV_DispatchThreadID) {
    Flow f=flow[0];
    uint i=tid.x+262144u*tid.y;
    if(i>=f.count) return;
    uint base=16*i;
    bool hit=ids[3*i]==f.idLo && ids[3*i+1]==f.idHi;
    float d=distances[i];
    // Integrate the signed band across one voxel along the local normal.
    float lo=d-.5*f.h, hi=d+.5*f.h;
    float band=max(0.,min(hi,f.thickness)-max(lo,-f.thickness));
    float interior=saturate(-lo/f.h);
    float surface=band/f.h*saturate(asfloat(ids[3*i+2]));
    // Outflow is a level-set boundary. Classify the cell centre,
    // independent of the length of the authored outflow interval.
    float coverage=prototype[14]==2 ? float(d<=f.thickness)
                                   : max(surface,interior*f.volume);
    if(!hit) coverage=0;
    for(uint a=0;a<3;++a) {
        outputSamples[base+a]=positions[3*i+a];
        outputSamples[base+4+a]=hit ? prototype[4+a]+velocities[3*i+a]*f.inheritVelocity
                                      +normals[3*i+a]*f.normalVelocity : 0;
    }
    // A lattice-aligned sample with radius h has unit centre weight and
    // zero contribution at every other cell centre.
    outputSamples[base+3]=f.h;
    for(uint j=7;j<=12;++j) outputSamples[base+j]=prototype[j];
    outputSamples[base+13]=coverage*saturate(masks[i])*prototype[13];
    outputSamples[base+14]=prototype[14];
    outputSamples[base+15]=1;
}
