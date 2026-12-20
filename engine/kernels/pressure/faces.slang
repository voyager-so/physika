// SPDX-License-Identifier: MIT OR Apache-2.0
#include "../smoke/flux.slang"
struct Args {
    uint fine, perPage, project, base;
    float h, scale, wx, wy, wz;
};
[[vk::binding(0,0)]] StructuredBuffer<Args> params;
[[vk::binding(1,0)]] StructuredBuffer<uint> seam;
[[vk::binding(2,0)]] StructuredBuffer<uint> shell;
[[vk::binding(3,0)]] StructuredBuffer<float> x;
[[vk::binding(4,0)]] RWStructuredBuffer<float> rhs;
[[vk::binding(5,0)]] StructuredBuffer<float> expansion;
[[vk::binding(6,0)]] RWStructuredBuffer<float> pressure;
[[vk::binding(7,0)]] StructuredBuffer<float> a0;
[[vk::binding(8,0)]] StructuredBuffer<float> a1;
[[vk::binding(9,0)]] StructuredBuffer<float> a2;
[[vk::binding(10,0)]] StructuredBuffer<float> w0;
[[vk::binding(11,0)]] StructuredBuffer<float> w1;
[[vk::binding(12,0)]] StructuredBuffer<float> w2;
[[vk::binding(13,0)]] RWStructuredBuffer<float> u0;
[[vk::binding(14,0)]] RWStructuredBuffer<float> u1;
[[vk::binding(15,0)]] RWStructuredBuffer<float> u2;

[[vk::binding(16,0)]] RWStructuredBuffer<float> v0;
[[vk::binding(17,0)]] RWStructuredBuffer<float> v1;
[[vk::binding(18,0)]] RWStructuredBuffer<float> v2;

float flux(uint f, uint axis) {
    Args p=params[0];
    uint size=p.perPage*1728, page=f/size, j=f%size;
    float a=page==0?a0[j]:page==1?a1[j]:a2[j];
    float w=page==0?w0[j]:page==1?w1[j]:w2[j];
    float u=page==0?u0[j]:page==1?u1[j]:u2[j];
    float wind=axis==0?p.wx:axis==1?p.wy:p.wz;
    return a*(u-wind)+(1-a)*(w-wind);
}
void correct(uint f, uint other, float value, bool high) {
    Args p=params[0];
    uint size=p.perPage*1728, page=f/size, j=f%size;
    float a=page==0?a0[j]:page==1?a1[j]:a2[j];
    float w=page==0?w0[j]:page==1?w1[j]:w2[j];
    float u=page==0?u0[j]:page==1?u1[j]:u2[j];
    float diff=value;
    if(other!=0xffffffffu) diff-=x[other];
    if(other>=p.fine && other!=0xffffffffu) diff*=2.f/3;
    float result=high && other<p.fine?0:a>0?u+(high?diff:-diff):w;
    if(page==0) u0[j]=result;
    else if(page==1) u1[j]=result;
    else u2[j]=result;
    // The transport carrier and open-face speed have the same owner.
    if(p.project==2 && !(high && other<p.fine)) {
        float volume=volumeFlux(w,a,result);
        if(page==0) v0[j]=volume;
        else if(page==1) v1[j]=volume;
        else v2[j]=volume;
    }
}

[shader("compute")]
[numthreads(64,1,1)]
void pressure_faces(uint3 tid:SV_DispatchThreadID) {
    Args p=params[0];
    uint i=p.base+tid.x;
    if(i>=p.fine) {
        uint s=i-p.fine;
        if(p.project!=0 || s>=p.fine/512*96) return;
        float sum=0;
        for(uint k=13*s+1;k<13*s+1+shell[13*s];++k) {
            uint slot=shell[k], f=slot&0x7fffffffu, local=f%1728;
            float v=flux(f,local<1536?local/512:(local-1536)/64);
            sum+=(slot>>31)!=0?v:-v;
        }
        rhs[i]=sum;
        return;
    }
    uint t=i/512, cell=i%512;
    float sum=0;
    if(p.project==0) sum=p.h*expansion[i];
    else pressure[i]=p.scale*x[i];
    for(uint a=0;a<3;++a) {
        uint stride=1u<<(3*a), coord=cell&(7*stride);
        uint uv=((cell>>(a==0?3:0))&7)+8*((cell>>(a==2?3:6))&7);
        uint face=t*1728+512*a+cell, high=t*1728+1536+a*64+uv;
        uint index=t*384+128*a+uv;
        uint left=coord==0?seam[index]:i-stride;
        uint right=coord==7*stride?seam[index+64]:i+stride;
        if(p.project==0) {
            uint hi=right<p.fine?(right/512)*1728+512*a+right%512:high;
            sum+=flux(face,a)-flux(hi,a);
        } else {
            correct(face,left,x[i],false);
            if(coord==7*stride) correct(high,right,x[i],true);
        }
    }
    if(p.project==0) rhs[i]=sum;
}
