// SPDX-License-Identifier: MIT OR Apache-2.0
#define PRESSURE_GRAPH
#include "storage.slang"
#include "../sparse/probe.slang"
[[vk::binding(23,0)]] RWStructuredBuffer<uint> room;
[[vk::binding(24,0)]] RWStructuredBuffer<uint> shell;
[[vk::binding(25,0)]] RWStructuredBuffer<uint> dirty;
void setRow(uint i, Row value) {
    uint shift=22+args[0].pageShift;
    uint j=i&((1u<<shift)-1);
    switch(i>>shift) {
    case 1: rows1[j]=value; break;
    case 2: rows2[j]=value; break;
    case 3: rows3[j]=value; break;

    default: rows[j]=value;
    }
}
void setEdge(uint i, Edge value) {
    uint shift=24+args[0].pageShift;
    uint j=i&((1u<<shift)-1);
    switch(i>>shift) {
    case 1: edges1[j]=value; break;
    case 2: edges2[j]=value; break;
    case 3: edges3[j]=value; break;
    case 4: edges4[j]=value; break;
    case 5: edges5[j]=value; break;
    case 6: edges6[j]=value; break;
    case 7: edges7[j]=value; break;

    default: edges[j]=value;
    }
}
float aperture(uint slot, uint perPage) {
    uint size=perPage*1728, page=slot/size, j=slot%size;
    return page==0?aperture0[j]:page==1?aperture1[j]:aperture2[j];
}
int3 origin(uint t) {
    return int3(keys[3*t],keys[3*t+1],keys[3*t+2]);
}
int3 offset3(uint a,int v) {
    return int3(a==0?v:0,a==1?v:0,a==2?v:0);
}
int3 planePoint(uint a,uint uv) {
    return offset3(a==0?1:0,int(uv%4))+offset3(a==2?1:2,int(uv/4));
}
// Each tile offers 16 cells on each side of its 2h shell. A concave
// corner can have three offers. The lowest active offer owns the cell.
int3 airPoint(uint s) {
    uint side=(s/16)%6, a=side/2;
    return origin(s/96)/2+planePoint(a,s%16)+offset3(a,(side&1)!=0?4:-1);
}
uint hashPoint(int3 p) {
    uint3 q=uint3(p);
    uint h=q.x*73856093u ^ q.y*19349663u ^ q.z*83492791u;
    h=(h^(h>>16))*0x7feb352du;
    h=(h^(h>>15))*0x846ca68bu;
    return h^(h>>16);
}
uint lookup(int3 p, bool air, uint insert) {
    uint tiles=info[0]/512, start=air?2*tiles:0, size=air?192*tiles:2*tiles;
    uint slot=hashPoint(air?p:p/8)%size;
    for(uint k=0;k<size;++k) {
        uint j=start+slot, id;
        if(insert!=none) InterlockedCompareExchange(directory[j],none,insert,id);
        else id=directory[j];
        if(id==none) return insert;
        int3 q=air?airPoint(id):origin(id);
        if(all(p==q)) {
            if(insert!=none) InterlockedMin(directory[j],insert);
            return id;
        }
        slot=(slot+1)%size;
    }
    return none;
}
uint adjacent(uint t,uint side) {
    uint a=side/2;
    int3 p=origin(t);
    if(p[a]==((side&1)!=0?2147483640:int(0x80000000u))) return none;
    return lookup(p+offset3(a,(side&1)!=0?8:-8),false,none);
}
uint localIndex(uint a,uint uv,uint hi) {
    return ((uv%8)<<(a==0?3:0))+((uv/8)<<(a==2?3:6))+(hi*7<<(3*a));
}
uint faceSlot(uint t,uint side,uint uv) {
    uint a=side/2;
    return t*1728+((side&1)!=0?1536+a*64+uv:a*512+localIndex(a,uv,0));
}
void offer(uint s) {
    uint t=s/96, side=(s/16)%6;
    if(adjacent(t,side)!=none) return;
    int3 q=airPoint(s);
    if(any(q < -1073741824) || any(q > 1073741823)) return;
    uint uv=2*(s%4)+16*((s/4)%4);
    for(uint k=0;k<4;++k)
        if(aperture(faceSlot(t,side,uv+(k&1)+8*(k/2)),info[1])>0) {
            lookup(q,true,s);
            break;
        }
}
void makeSeam(uint j) {
    uint t=j/384,side=(j/64)%6,uv=j%64;
    uint other=adjacent(t,side);
    uint result=none;
    if(other!=none) result=other*512+localIndex(side/2,uv,1-(side&1));
    else if(aperture(faceSlot(t,side,uv),info[1])>0) {
        uint s=j/64*16+uv%8/2+4*(uv/16);
        uint owner=lookup(airPoint(s),true,none);
        if(owner!=none) result=info[0]+owner;
    }
    seam[j]=result;
}
uint parity(int3 p) { return uint((p.x^p.y^p.z)&1); }
int3 position(uint rep,uint level) {
    uint fine=info[0];
    if(rep>=fine) return airPoint(rep-fine)>>int(max(level,1u)-1);
    int3 p=origin(rep/512)+int3(rep&7,(rep>>3)&7,(rep>>6)&7);
    return p>>int(level);
}
void emitEdge(inout Row row, uint to,float w,inout bool changed,inout bool topology) {
    if(!topology) {
        Edge old=load_edges(row.end);
        topology=old.to!=to;
        changed=changed || old.weight!=w;
    }
    if(changed || topology) {
        Edge e={to,w};
        setEdge(row.end,e);
    }
    row.diagonal+=w;
    ++row.end;
}
void assemble(uint i) {
    uint fine=info[0];
    bool cold=info[5]!=0;
    Row row={0,0,0,none,0,0};
    if(!cold) row=load_rows(i);
    uint oldEnd=row.end;
    row.begin=i<fine?6*i:6*fine+18*(i-fine);
    row.end=row.begin;
    row.diagonal=0;
    bool changed=false, topology=cold;
    if(i<fine) {
        // A fine row has no children. Cache the three possible tile
        // crossings in first/count when all six apertures are unity.
        // Include the 96 possible shell rows per tile in the index bound.
        bool regular=fine/512<=(1u<<21)/608;
        uint3 crossing=0;
        uint t=i/512, k=i%512;
        for(uint axis=0;axis<3;++axis) {
            uint stride=1u<<(axis*3), coord=k&(7*stride);
            uint uv=((k>>(axis==0?3:0))&7)+8*((k>>(axis==2?3:6))&7);
            uint plane=t*384+axis*128+uv;
            for(uint side=0;side<2;++side) {
                uint j=side==0?(coord==0?seam[plane]:i-stride):
                       (coord==7*stride?seam[plane+64]:i+stride);
                uint owner=side==0?i:j;
                uint slot=owner<fine?(owner/512)*1728+axis*512+owner%512:
                          t*1728+1536+axis*64+uv;
                float w=aperture(slot,info[1]);
                regular=regular && w==1 && j!=none;
                if((coord==0 && side==0) || (coord==7*stride && side==1)) crossing[axis]=j;
                // A negative conductance denotes a prescribed zero-pressure
                // interface. Both rows see the same boundary, never each
                // other. The dry row has zero source and stays at rest.
                if(w<0) {
                    if(row.end>=oldEnd) topology=true;
                    emitEdge(row,none,-w,changed,topology);
                } else if(w>0) {
                    if(j>=fine && j!=none) w*=2.f/3;
                    if(row.end>=oldEnd) topology=true;
                    emitEdge(row,j,w,changed,topology);
                }
            }
        }
        // Consecutive 21-bit indices, with the high bit marking this layout.
        row.first=crossing.x | (crossing.y<<21);
        row.count=regular?((crossing.y>>11) | (crossing.z<<10) | 0x80000000u):0;
    } else {
        uint s=i-fine;
        int3 q=airPoint(s);
        uint count=0;
        if(lookup(q,true,none)==s) {
            for(uint d=0;d<6;++d) {
                uint a=d/2;
                int3 p=q+offset3(a,(d&1)!=0?1:-1);
                uint air=lookup(p,true,none);
                bool outside=any(p < -1073741824)||any(p > 1073741823);
                uint t=none;
                if(!outside) t=lookup(tile_origin(2*p),false,none);
                if((air!=none || t==none) && row.end>=oldEnd) topology=true;
                if(air!=none) emitEdge(row,fine+air,2,changed,topology);
                else if(t==none) emitEdge(row,none,2,changed,topology);
                else {
                    uint side=d^1, k=cell(2*p);
                    uint uv=((k>>(a==0?3:0))&7)+8*((k>>(a==2?3:6))&7);
                    for(uint r=0;r<4;++r) {
                        uint v=uv+(r&1)+8*(r/2), slot=faceSlot(t,side,v);
                        float w=aperture(slot,info[1]);
                        if(w<=0) continue;
                        shell[13*s+1+count++]=slot|((side&1)<<31);
                        if(row.end>=oldEnd) topology=true;
                        emitEdge(row,t*512+localIndex(a,v,side&1),w*(2.f/3),changed,topology);
                    }
                }
            }
        }
        shell[13*s]=count;
    }
    topology=topology || row.end!=oldEnd;
    if(!cold && topology) InterlockedOr(info[7],1);
    if(changed || topology) setRow(i,row);
    if(cold) info[meta+i]=i|(parity(position(i,0))<<31);
    dirty[i]=topology?2:changed?1:0;
}

// An octet can lose internal faces without splitting. It can also lose
// individual crossing faces without losing a neighbour. Reuse the coarse
// graph iff the new child graph still contracts to exactly the old row.
// Test the entire octet at once so simultaneous cuts are handled together.
bool preserved(uint i) {
    Row r=load_rows(i);
    if(r.count>8 || r.end-r.begin>32) return false;
    uint seen=0, count=0;
    uint pending[8];
    pending[count++]=r.first;
    for(uint k=0;k<count;++k) {
        Row child=load_rows(pending[k]);
        for(uint e=child.begin;e<child.end;++e) {
            uint j=load_edges(e).to;
            uint parent=none;
            if(j!=none) {
                parent=load_rows(j).parent;
                if(parent==none) return false;
            }
            if(parent==i) {
                bool found=false;
                for(uint c=0;c<count;++c) if(pending[c]==j) found=true;
                if(!found) {
                    if(count==8) return false;
                    pending[count++]=j;
                }
            } else {
                uint p=r.begin;
                while(p<r.end && load_edges(p).to!=parent) ++p;
                if(p==r.end) return false;
                seen|=1u<<(p-r.begin);
            }
        }
    }
    return count==r.count && countbits(seen)==r.end-r.begin;
}

// Monotone hooking never creates cycles. If another thread has already
// hooked the larger index, the displaced link remains to be joined.
uint root(uint i) {
    while(i!=0) {
        uint next;
        InterlockedAdd(labels[i],0,next);
        if(next==i) break;
        i=next;
    }
    return i;
}
void join(uint i,uint j) {
    for(;;) {
        i=root(i);
        j=root(j);
        if(i==j) return;
        uint hi=max(i,j),lo=min(i,j),old;
        InterlockedMin(labels[hi],lo,old);
        if(old==hi) return;
        i=old; j=lo;
    }
}
uint rep(uint i) {return info[meta+i]&0x3fffffffu;}
void connect(uint i,uint level) {
    Row r=load_rows(i);
    int3 p=position(rep(i),level);
    for(uint e=r.begin;e<r.end;++e) {
        uint j=load_edges(e).to;
        if(j!=none && i<j && all(p==position(rep(j),level))) join(i+1,j+1);
    }
}
void reserveParent(uint i,uint level) {
    if(labels[i+1]!=i+1 || load_rows(i).diagonal==0) return;
    uint slot;
    InterlockedAdd(info[levelSize(level)],1,slot);
    heads[i]=info[levelBase(level)]+slot;
}
void attach(uint i,uint level) {
    Row row=load_rows(i);
    row.parent=none;
    if(row.diagonal>0) {
        uint parent=heads[root(i+1)-1], prev;
        InterlockedExchange(heads[parent],i,prev);
        links[i]=prev;
        row.parent=parent;
    }
    setRow(i,row);
}
// Sort by the lowest descendant voxel. This is independent of the
// allocation order of the rows, including disconnected sibling pieces.
void sortChildren(uint i,uint level) {
    Row r={0,0,0,none,none,0};
    uint j=heads[i], slots=0;
    while(j!=none) {
        uint next=links[j], prev=none, p=r.first;
        while(p!=none && rep(p)<rep(j)) {
            prev=p; p=links[p];
        }
        links[j]=p;
        if(prev==none) r.first=j;
        else links[prev]=j;
        ++r.count;
        Row c=load_rows(j);
        for(uint e=c.begin;e<c.end;++e) {
            uint t=load_edges(e).to;
            if(t==none || load_rows(t).parent!=i) ++slots;
        }
        j=next;
    }
    uint start;
    InterlockedAdd(info[3],slots,start);
    r.begin=start;
    r.end=start;
    setRow(i,r);
    uint id=rep(r.first);
    info[meta+i]=id|(parity(position(id,level))<<31);
}
void aggregate(uint i,uint level) {
    Row r=load_rows(i);
    bool rebuild=info[6]!=0;
    if(!rebuild) {
        bool changed=false;
        for(uint j=r.first;j!=none;j=links[j]) if(dirty[j]!=0) changed=true;
        dirty[i]=changed?1:0;
        if(!changed) return;
    }
    r.end=r.begin;
    uint fine=level==1?info[0]:none;
    for(uint j=r.first;j!=none;j=links[j]) {
        Row c=load_rows(j);
        for(uint e=c.begin;e<c.end;++e) {
            Edge edge=load_edges(e);
            uint t=edge.to;
            if(t!=none) t=load_rows(t).parent;
            if(t==i) continue;
            float scale=j>=fine?(edge.to==none||edge.to>=fine?1.f:.75f):
                        (edge.to!=none&&edge.to>=fine?.75f:.5f);
            uint dest=r.begin;
            float w=0;
            while(dest<r.end) {
                Edge found=load_edges(dest);
                if(found.to==t) { w=found.weight; break; }
                ++dest;
            }
            if(dest==r.end) ++r.end;
            Edge sum={t,w+scale*edge.weight};
            setEdge(dest,sum);
        }
    }
    r.diagonal=0;
    for(uint e=r.begin;e<r.end;++e) r.diagonal+=load_edges(e).weight;
    setRow(i,r);
}
// Only the bottom graph still needs a global connectivity pass. Each
// contraction above joined a connected set, preserving exterior reachability.
void exterior(uint i) {
    Row row=load_rows(i);
    for(uint e=row.begin;e<row.end;++e) {
        uint j=load_edges(e).to;
        if(j==none || j>i) join(i+1,j+1);
    }
}
// Only the lowest descendant can win the minimum for a contracted
// row. Stop other walks at the first shared parent. A sealed room can
// run out of edges before the bottom level, so keep its last row.
void labelRoom(uint i) {
    info[meta+i]&=0xbfffffffu;
    if(load_rows(i).diagonal==0) return;
    uint j=i;
    for(uint l=1;l<info[4];++l) {
        uint p=load_rows(j).parent;
        if(p==none) break;
        if(rep(p)!=i) return;
        j=p;
    }
    uint group=root(j+1);
    if(group!=0) InterlockedMin(heads[group-1],i);
}
void growRoom(uint i) {
    // One thread per sealed component, ordered flood for compensated sums.
    uint seed=heads[i];
    if(seed==none) return;
    InterlockedOr(info[9],1);
    info[meta+seed]|=0x40000000u;
    room[seed]=none;
    uint tail=seed;
    for(uint j=seed;j!=none;j=room[j]) {
        Row row=load_rows(j);
        for(uint e=row.begin;e<row.end;++e) {
            uint t=load_edges(e).to;
            if(t!=none && room[t]==0xfffffffeu) {
                room[tail]=t;
                room[t]=none;
                tail=t;
            }
        }
    }
}
[shader("compute")]
[numthreads(64,1,1)]
void pressure_graph(uint3 tid:SV_DispatchThreadID) {
    Params p=args[0];
    uint k=p.base+tid.x;
    if(tid.x>=p.count) return;
    uint l=p.mode, fine=info[0], n=fine+fine/512*96;
    if(p.op==0) {directory[k]=none;return;}
    if(p.op==1) {lookup(origin(k),false,k);return;}
    if(p.op==2) {offer(k);return;}
    if(p.op==3) {makeSeam(k);return;}
    if(p.op==4) {assemble(k);return;}
    if(p.op==18) {
        if(info[7]==0 || dirty[k]!=2) return;
        uint parent=load_rows(k).parent;
        if(k>=fine || info[4]<2 || parent==none || !preserved(parent))
            InterlockedOr(info[6],1);
        return;
    }
    if(p.op==5) {
        if(info[6]!=0) {
            labels[k+1]=k+1;
            heads[k]=none;
            if(k==0) {
                info[3]=6*fine+18*(n-fine);
                info[4]=1;
                info[9]=0;
                for(uint a=1;a<12;++a) info[levelSize(a)]=0;
            }
        }
        return;
    }
    if(p.op==6) {
        if(info[6]==0 || info[4]!=l || info[levelSize(l-1)]<=64) return;
        info[levelBase(l)]=info[levelBase(l-1)]+info[levelSize(l-1)];
        info[8]=l;
        return;
    }
    if(p.op==9) {
        if(info[6]==0 || info[8]!=l) return;
        uint size=info[levelSize(l)];
        if(size==0 || size==info[levelSize(l-1)] || info[levelBase(l)]+size>2*fine) {
            info[8]=0;
            info[levelSize(l)]=0;
        }
        return;
    }
    if(p.op==12) {
        if(info[6]==0 || info[8]!=l) return;
        if(info[3]>info[2]) {
            info[8]=0;
            info[levelSize(l)]=0;
        } else info[4]=l+1;
        return;
    }
    if(p.op>=14) {
        if(info[6]==0) return;
        if(p.op==14) {
            labels[k+1]=k+1;
            heads[k]=none;
            if(k<n) room[k]=0xfffffffeu;
        } else if(p.op==15) {
            uint bottom=info[4]-1;
            for(uint j=k;j<info[levelSize(bottom)];j+=p.count)
                exterior(info[levelBase(bottom)]+j);
        } else if(p.op==16) labelRoom(k);
        else growRoom(k);
        return;
    }
    if(p.op==13) {
        if(info[4]<=l) return;
    } else if(info[6]==0 || info[8]!=l) return;
    uint level=(p.op<=10?l-1:l);
    for(uint j=k;j<info[levelSize(level)];j+=p.count) {
        uint i=info[levelBase(level)]+j;
        if(p.op==7) connect(i,l);
        else if(p.op==8) reserveParent(i,l);
        else if(p.op==10) attach(i,l);
        else if(p.op==11) sortChildren(i,l);
        else aggregate(i,l);
    }
}
