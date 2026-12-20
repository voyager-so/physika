// SPDX-License-Identifier: MIT OR Apache-2.0
#include "program_ops.h"
// Immutable snapshot and validated straight-line instructions. One writer per target.
[[vk::binding(0,0)]] StructuredBuffer<uint> params;
[[vk::binding(1,0)]] StructuredBuffer<uint> code;
[[vk::binding(2,0)]] StructuredBuffer<uint> targets;
[[vk::binding(3,0)]] StructuredBuffer<float> state;
[[vk::binding(4,0)]] RWStructuredBuffer<float> loads;

[shader("compute")]
[numthreads(64,1,1)]
void force_program(uint3 tid : SV_DispatchThreadID) {
    if (tid.x>=params[0]) return;
    uint me=targets[tid.x];
    float3 v[FP_LIMIT] = {};
    for (uint i=0;i<params[1];++i) {
        uint op=code[4*i], a=code[4*i+1], b=code[4*i+2], c=code[4*i+3];
        float3 r=0;
        if (op==FP_LITERAL) r=asfloat(uint3(a,b,c));
        else if (op==FP_TIME) r=asfloat(params[2]);
        else if (op==FP_DT) r=asfloat(params[3]);
        else if (op==FP_SAME) r=float(me==a);
        else if (op<=FP_INV_MASS) {
            uint k=8*(a==0xffffffffu ? me : a);
            if (op==FP_INV_MASS) r=state[k+3];
            else {
                if (op==FP_VELOCITY) k+=4;
                r=float3(state[k],state[k+1],state[k+2]);
            }
        } else if (op==FP_COMPONENT) r=v[a][b];
        else if (op==FP_VECTOR) r=float3(v[a].x,v[b].x,v[c].x);
        else if (op==FP_NEG) r=-v[a];
        else if (op==FP_ADD) r=v[a]+v[b];
        else if (op==FP_SUB) r=v[a]-v[b];
        else if (op==FP_MUL) r=v[a]*v[b];
        else if (op==FP_DIV) r=v[a]/v[b];
        else if (op==FP_LENGTH) r=length(v[a]);
        else if (op==FP_NORMALIZE) r=normalize(v[a]);
        else if (op==FP_DOT) r=dot(v[a],v[b]);
        else if (op==FP_CROSS) r=cross(v[a],v[b]);
        else if (op==FP_MIN) r=min(v[a],v[b]);
        else if (op==FP_MAX) r=max(v[a],v[b]);
        else if (op==FP_ABS) r=abs(v[a]);
        else if (op==FP_SQRT) r=sqrt(v[a]);
        else if (op==FP_SIN) r=sin(v[a]);
        else if (op==FP_COS) r=cos(v[a]);
        else if (op==FP_SELECT) r=v[a].x!=0 ? v[b] : v[c];
        v[i]=r;
    }
    for (uint j=0;j<3;++j) {
        loads[6*me+j]+=v[params[4]][j];
        loads[6*me+3+j]+=v[params[5]][j];
    }
}
