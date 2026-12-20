// SPDX-License-Identifier: MIT OR Apache-2.0
#include "storage.slang"

[[vk::binding(23,0)]] StructuredBuffer<uint> children1;

#ifdef PHYSIKA_CPP
uint load_children(uint index) {
    uint shift=25+args[0].pageShift;
    uint local=index&((1u<<shift)-1);
    switch(index>>shift) {
    case 1: return children1[local];
    default: return children[local];
    }
}

#else
[[vk::binding(24,0)]] RWStructuredBuffer<float> rhs;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> stats;

groupshared float maxima[64];
groupshared float2 partial[64];
float2 reducePair(float2 v, uint l) {
    partial[l]=v;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=32;stride>0;stride>>=1) {
        if(l<stride) partial[l]+=partial[l+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    return partial[0];
}
#endif

Edge stencilEdge(Row row,uint e) {
#ifndef PHYSIKA_CPP
    // Regular fine rows need only the tile crossings packed by assemble.
    // Preserve the original edge order, including the 2h shell weight.
    if((row.count>>31)!=0) {
        uint i=row.begin/6,side=e-row.begin,axis=side>>1;
        uint stride=1u<<(3*axis),coord=i&(7*stride);
        uint crossing=axis==0?(row.first&0x1fffffu):axis==1?
            ((row.first>>21)|((row.count&1023)<<11)):((row.count>>10)&0x1fffffu);
        uint j=(side&1)==0?(coord==0?crossing:i-stride):(coord==7*stride?crossing:i+stride);
        Edge edge={j,j>=order[0]?2.f/3:1.f};
        return edge;
    }
#endif
    return load_edges(e);
}
float neighbours(Row row, RWStructuredBuffer<float> v) {
    float sum=0;
    for(uint e=row.begin;e<row.end;++e) {
        Edge edge=stencilEdge(row,e);
        if(edge.to!=0xffffffffu) sum+=edge.weight*v[edge.to];
    }
    return sum;
}

#ifndef PHYSIKA_CPP
// Reciprocal Chebyshev roots on [0.22, 2] of the diagonally
// scaled graph Laplacian. Mirror the factors after coarse correction.
float weight(uint stage) {
    static const float w[4]={0.5175306297,1.2996942226,0.6893754976,3.4752725454};
    return w[stage<4?stage:7-stage];
}
void levelPass(uint op,uint l,uint color,uint lane,uint count) {
    if(lane>=count) return;
    if(l>=order[4] || (op==3 && l+1>=order[4])) return;
    uint base=order[levelBase(l)], size=order[levelSize(l)];
    for(uint k=lane;k<size;k+=count) {
        uint i=base+k;
        if(op==1) {
            if((order[meta+i]>>31)!=color) continue;
            Row row=load_rows(i);
            if(row.diagonal>0) z[i]=(b[i]+neighbours(row,z))/row.diagonal;
        } else if(op==2) {
            Row row=load_rows(i);
            float sum=0;
            for(uint j=row.first;j!=none;j=children[j]) {
                Row child=load_rows(j);
                sum+=b[j]-(child.diagonal*z[j]-neighbours(child,z));
            }
            b[i]=sum; z[i]=0;
        } else {
            uint parent=load_rows(i).parent;
            if(parent!=none) z[i]+=z[parent];
        }
    }
}
// Once a level fits in a workgroup, keep the red/black iterates
// on chip. The restriction and prolongation still use the same global
// rows and child order, including on disconnected cut-cell graphs.
static const uint coarseLanes=PRESSURE_LANES;
groupshared float iterate[1024];
groupshared float defect[coarseLanes];
float stencilSum(Edge stencil[6],Row row,uint base) {
    float sum=0;
    [unroll] for(uint k=0;k<6;++k) {
        Edge edge=stencil[k];
        if(edge.to!=none) sum+=edge.weight*iterate[edge.to-base];
    }
    for(uint e=row.begin+6;e<row.end;++e) {
        Edge edge=load_edges(e);
        if(edge.to!=none) sum+=edge.weight*iterate[edge.to-base];
    }
    return sum;
}
uint sweepColor(uint pass,uint passes,bool reverse) {
    return (pass&1)^uint(reverse || (passes>6 && pass>=passes/2));
}
void smoothLevel(uint l,uint lane,uint passes,bool reverse) {
    uint base=order[levelBase(l)], size=order[levelSize(l)];
    if(size<=coarseLanes) {
        // One row per lane. Keep the stencil in registers through every
        // colour sweep. Cut cells can have more than six neighbours.
        uint i=base+lane, color=2;
        Row row={0,0,0,0,0,0};
        float source=0;
        if(lane<size) {
            row=load_rows(i);
            if(row.diagonal>0) color=order[meta+i]>>31;
            source=b[i];
            iterate[lane]=z[i];
        }
        Edge stencil[6];
        [unroll] for(uint k=0;k<6;++k) {
            Edge edge={none,0};
            if(k<row.end-row.begin) edge=load_edges(row.begin+k);
            stencil[k]=edge;
        }
        GroupMemoryBarrierWithGroupSync();
        for(uint pass=0;pass<passes;++pass) {
            if(color==sweepColor(pass,passes,reverse)) {
                float sum=stencilSum(stencil,row,base);
                iterate[lane]=(source+sum)/row.diagonal;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if(lane<size) {
            z[i]=iterate[lane];
            // Restrict after the forward sweep. Each child can form its
            // own residual while the stencil and iterates are still local.
            if(!reverse && passes==6)
                defect[lane]=source-(row.diagonal*iterate[lane]-stencilSum(stencil,row,base));
        }
        AllMemoryBarrierWithGroupSync();
        return;
    }
    if(size<=1024) {
        for(uint k=lane;k<size;k+=coarseLanes) iterate[k]=z[base+k];
        GroupMemoryBarrierWithGroupSync();
        for(uint pass=0;pass<passes;++pass) {
            uint color=sweepColor(pass,passes,reverse);
            for(uint k=lane;k<size;k+=coarseLanes) {
                uint i=base+k;
                if((order[meta+i]>>31)!=color) continue;
                Row row=load_rows(i);
                float sum=0;
                for(uint e=row.begin;e<row.end;++e) {
                    Edge edge=stencilEdge(row,e);
                    if(edge.to!=none) sum+=edge.weight*iterate[edge.to-base];
                }
                if(row.diagonal>0) iterate[k]=(b[i]+sum)/row.diagonal;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        for(uint k=lane;k<size;k+=coarseLanes) z[base+k]=iterate[k];
        AllMemoryBarrierWithGroupSync();
        return;
    }
    for(uint pass=0;pass<passes;++pass) {
        uint color=sweepColor(pass,passes,reverse);
        levelPass(1,l,color,lane,coarseLanes);
        DeviceMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(coarseLanes,1,1)]
void pressure_coarse(uint3 tid:SV_DispatchThreadID) {
    if(scalars[2]!=0) return;
    Params p=args[0];
    uint lane=tid.x;
    uint first=p.mode, levels=order[4];
    for(uint l=first;l<levels;++l) {
        if(l!=first) {
            if(order[levelSize(l-1)]<=coarseLanes) {
                uint start=order[levelBase(l-1)];
                for(uint k=lane;k<order[levelSize(l)];k+=coarseLanes) {
                    uint i=order[levelBase(l)]+k;
                    float sum=0;
                    for(uint j=load_rows(i).first;j!=none;j=children[j]) sum+=defect[j-start];
                    b[i]=sum; z[i]=0;
                }
            } else levelPass(2,l,0,lane,coarseLanes);
            DeviceMemoryBarrierWithGroupSync();
        }
        // The bottom has no intervening correction. Keep its stencil
        // live for all 6 + 20 + 6 passes, reversing halfway through.
        smoothLevel(l,lane,l+1==levels?32:6,false);
    }

    // The distributed sweeps may already cover the last level.
    if(first>=levels && levels>1) smoothLevel(levels-1,lane,20,false);
    for(uint l=levels;l>first+1;--l) {
        levelPass(3,l-2,0,lane,coarseLanes);
        DeviceMemoryBarrierWithGroupSync();
        smoothLevel(l-2,lane,6,true);
    }
}
#endif

[shader("compute")]
[numthreads(64,1,1)]
void pressure_cycle(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    uint lane=tid.x;
#ifndef PHYSIKA_CPP
    // A converged solve leaves x unchanged until the final report.
    if((p.op<=9 || p.op==11) && scalars[2]!=0) return;
    if(p.op==1 || p.op==2 || p.op==3) {
        levelPass(p.op,p.mode>>1,p.mode&1,lane,p.count);
        return;
    }
    if(p.op==19) {
        // A sealed component has no atmospheric reference. Choose its
        // minimum as gauge before enforcing unilateral pressure so a
        // constant offset cannot change a single pressure difference.
        if(lane>=p.count) return;
        uint seed=p.base+lane;
        if((order[meta+seed]&0x40000000u)==0) return;
        float low=x[seed];
        for(uint j=children1[seed];j!=none;j=children1[j]) low=min(low,x[j]);
        for(uint j=seed;j!=none;j=children1[j]) x[j]-=low;
        return;
    }
    if(p.op==9 || p.op==14) {
        if(lane>=p.count) return;
        uint seed=p.base+lane;
        if((order[meta+seed]&0x40000000u)==0) return;
        float2 sum=0,error=0;
        uint volume=0;
        for(uint j=seed;j!=none;j=children1[j]) {
            float2 term=(p.op==14?float2(rhs[j],0):float2(r[j],x[j]))-error;
            float2 next=sum+term;
            error=(next-sum)-term;
            sum=next;
            volume+=p.op==14 && j>=stats[1]?8:1;
        }
        sum/=float(volume);
        if(p.op==14) InterlockedMax(stats[0],asuint(abs(sum.x)));
        for(uint j=seed;j!=none;j=children1[j]) {
            if(p.op==14) rhs[j]-=sum.x*(j<stats[1]?1:8);
            else { r[j]-=sum.x; x[j]-=sum.y; }
        }
        return;
    }
    if(p.op==11) {
        uint l=p.mode>>4, stage=p.mode&15;
        if(l>=order[4] || lane>=p.count) return;
        uint base=order[levelBase(l)], size=order[levelSize(l)];
        for(uint k=p.base+lane;k<size;k+=p.count) {
            uint i=base+k;
            Row row=load_rows(i);
            float value=0;
            if(stage==0) {
                float sum=0;
                for(uint j=row.first;j!=none;j=children[j]) {
                    Row child=load_rows(j);
                    sum+=b[j]-(child.diagonal*z[j]-neighbours(child,z));
                }
                b[i]=sum;
                if(row.diagonal>0) value=weight(0)*(sum/row.diagonal);
            } else if(l==0 && stage==1) {
                // Reconstruct the zero-start neighbour iterates from the
                // immutable residual. Neither stage needs a global temporary.
                b[i]=r[i];
                if(row.diagonal>0) {
                    float old=weight(0)*(r[i]/row.diagonal), sum=0;
                    for(uint e=row.begin;e<row.end;++e) {
                        Edge edge=stencilEdge(row,e);
                        if(edge.to==none) continue;
                        float diag=load_rows(edge.to).diagonal;
                        if(diag>0) sum+=edge.weight*(weight(0)*(r[edge.to]/diag));
                    }
                    value=old+weight(stage)*((r[i]+sum)/row.diagonal-old);
                }
            } else if(row.diagonal>0) {
                bool alt=(stage&1)!=0;
                float old=alt?ad[k]:z[i], sum=0;
                if(stage==4 && l+1<order[4] && row.parent!=none) old+=z[row.parent];
                for(uint e=row.begin;e<row.end;++e) {
                    Edge edge=stencilEdge(row,e);
                    if(edge.to==none) continue;
                    float adjacent=alt?ad[edge.to-base]:z[edge.to];
                    if(stage==4 && l+1<order[4]) {
                        uint parent=load_rows(edge.to).parent;
                        if(parent!=none) adjacent+=z[parent];
                    }
                    sum+=edge.weight*adjacent;
                }
                value=old+weight(stage)*((b[i]+sum)/row.diagonal-old);
            }
            if((stage&1)!=0) z[i]=value;
            else ad[k]=value;
        }
        return;
    }
    if(p.op==4) {
        // One group per 1024 rows. Padding exits as a whole workgroup
        // before the reduction barriers, preserving the linear sum order.
        uint group=(lane>>6)+32768*tid.y, local=lane&63;
        if(group>=p.count) return;
        float value=0;
        for(uint j=group*1024+local;j<min(p.mode,(group+1)*1024);j+=64) {
            if(p.base==0) value+=r[j]*z[j];
            else {
                Row row=load_rows(j);
                float product=row.diagonal*d[j]-neighbours(row,d);
                ad[j]=product;
                value+=d[j]*product;
            }
        }
        float total=reducePair(float2(value,0),local).x;
        if(local==0) sums[group]=total;
        return;
    }
    if(p.op==5 || p.op==17) {
        if(p.op==17 && p.base==2 && scalars[2]!=0) return;
        if(p.op==17 && p.base==0 && order[6]!=0) return;
        uint l=lane&63;
        float2 pair=0;
        for(uint k=l;k<p.mode;k+=64) {
            if(p.op==5) pair.x+=sums[k];
            else pair+=float2(asfloat(stats[3+2*k]),asfloat(stats[4+2*k]));
        }
        pair=reducePair(pair,l);
        if(l==0) {
            if(p.op==17) {
                if(p.base==0) scalars[1]=pair.y>0?pair.x/pair.y:0;
                else {
                    // Leave margin below the projected relative L2 limit of 1e-4.
                    scalars[3]+=1;
                    scalars[4]=pair.x;
                    scalars[5]=pair.y;
                    if(pair.x<=2.5e-9*pair.y) scalars[2]=1;
                }
            } else if(p.base==0) {
                scalars[1]=scalars[0]>0?pair.x/scalars[0]:0;
                scalars[0]=pair.x;
            } else scalars[1]=pair.x>0?scalars[0]/pair.x:0;
        }
        return;
    }
    if(p.op==15 || p.op==16) {
        if(p.op==15 && order[6]!=0) return;
        if(p.op==16 && scalars[2]!=0) return;
        uint j=p.base+lane;
        float2 pair=0;
        if(lane<p.count) {
            Row row=load_rows(j);
            float ax=0;
            for(uint e=row.begin;e<row.end;++e) {
                Edge edge=stencilEdge(row,e);
                float other=0;
                if(edge.to!=0xffffffffu) other=x[edge.to];
                ax+=edge.weight*(x[j]-other);
            }
            float value=rhs[j];
            if(p.op==15) {
                ad[j]=ax;
                pair=float2(value*ax,ax*ax);
            } else {
                // Normalize before squaring. Even representable velocities
                // can have a squared norm below the FP32 range.
                float scale=asfloat(stats[2]);
                pair=float2(value-ax,value);
                if(scale>0) pair/=scale;
                pair*=pair;
            }
        }
        pair=reducePair(pair,lane&63);
        if((lane&63)==0) {
            stats[3+2*(j/64)]=asuint(pair.x);
            stats[4+2*(j/64)]=asuint(pair.y);
        }
        return;
    }
    if(p.op==13 && lane<p.count) {
        uint j=p.base+lane;
        if(load_rows(j).diagonal==0 && rhs[j]!=0) {
            InterlockedMax(stats[0],asuint(abs(rhs[j])));
            rhs[j]=0;
        }
        return;
    }
    if(p.op==10) {
        uint j=p.base+lane, local=lane&63;
        float value=0;
        if(lane<p.count) {
            value=rhs[j];
            float v=value;
            if(p.mode!=0 && order[6]==0) {
                x[j]*=scalars[1];
                v-=scalars[1]*ad[j];
            } else x[j]=0;
            d[j]=0; r[j]=v;
            if(j==0) { scalars[0]=0; scalars[2]=0; scalars[3]=0; }
        }
        maxima[local]=abs(value);
        GroupMemoryBarrierWithGroupSync();
        for(uint stride=32;stride>0;stride>>=1) {
            if(local<stride) maxima[local]=max(maxima[local],maxima[local+stride]);
            GroupMemoryBarrierWithGroupSync();
        }
        if(local==0) InterlockedMax(stats[2],asuint(maxima[0]));
        return;
    }
#endif
    if(lane>=p.count) return;
    uint i=p.base+lane;
#ifdef PHYSIKA_CPP
    if(p.op==12) {
        for(uint pass=0;pass<16;++pass) {
            for(uint k=0;k<p.mode;++k) {
                uint j=order[p.base+(pass<8?k:p.mode-1-k)];
                Row row=load_rows(j);
                if(row.diagonal>0) z[j]=(b[j]+neighbours(row,z))/row.diagonal;
            }
        }
        return;
    }

    if(p.op==11) {
        for(uint k=0;k<4;++k) {
            uint pair=p.base+lane*4+k;
            uint cell=(pair<<1)|((p.mode^(pair>>2)^(pair>>5))&1);
            Row row=load_rows(cell);
            if(row.diagonal>0) z[cell]=(b[cell]+neighbours(row,z))/row.diagonal;
        }
        return;
    }
#endif
#ifdef PHYSIKA_CPP
    if(p.op==0) { b[i]=r[i]; z[i]=0; return; }
    if(p.op==1) {
        // One colour per dispatch. No intra-group barriers on Slang C++.
        i=order[i];
        Row row=load_rows(i);
        if(row.diagonal>0) z[i]=(b[i]+neighbours(row,z))/row.diagonal;
        return;
    }
    if(p.op==2) {
        Row row=load_rows(i);
        float sum=0;
        for(uint k=0;k<row.count;++k) {
            uint j=load_children(row.first+k);
            Row child=load_rows(j);
            sum+=b[j]-(child.diagonal*z[j]-neighbours(child,z));
        }
        b[i]=sum; z[i]=0; return;
    }
    if(p.op==3) {
        uint parent=load_rows(i).parent;
        if(parent!=0xffffffffu) z[i]+=z[parent];
        return;
    }
    if(p.op==4) {
        float sum=0;
        for(uint j=lane*128;j<min((lane+1)*128,p.mode);++j)
            sum+=p.base==0?r[j]*z[j]:d[j]*ad[j];
        sums[lane]=sum; return;
    }
    if(p.op==5) {
        float sum=0;
        for(uint j=0;j<p.mode;++j) sum+=sums[j];
        if(p.base==0) {
            scalars[1]=scalars[0]>0?sum/scalars[0]:0;
            scalars[0]=sum;
        } else scalars[1]=sum>0?scalars[0]/sum:0;
        return;
    }
#endif
    if(p.op==6) { d[i]=z[i]+scalars[1]*d[i]; return; }
#ifdef PHYSIKA_CPP
    if(p.op==7) {
        Row row=load_rows(i);
        ad[i]=row.diagonal*d[i]-neighbours(row,d); return;
    }
    if(p.op==9) {
        // Each room has disjoint indices. Compensated fixed-order means
        // suppress roundoff growth in the Neumann nullspace.
        uint first=load_children(p.mode+2*i), count=load_children(p.mode+2*i+1);
        float2 sum=0, error=0;
        for(uint k=0;k<count;++k) {
            uint j=load_children(first+k);
            float2 term=float2(r[j],x[j])-error;
            float2 next=sum+term;
            error=(next-sum)-term;
            sum=next;
        }
        sum/=float(count);
        for(uint k=0;k<count;++k) {
            uint j=load_children(first+k);
            r[j]-=sum.x; x[j]-=sum.y;
        }
        return;
    }
#endif
    if(p.op==8) { x[i]+=scalars[1]*d[i]; r[i]-=scalars[1]*ad[i]; }
}
