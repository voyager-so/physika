// SPDX-License-Identifier: MIT OR Apache-2.0
struct Row { uint begin, end; float diagonal; uint parent, first, count; };
struct Edge { uint to; float weight; };
struct Params { uint op, base, count, mode, pageShift; };
[[vk::binding(0,0)]] StructuredBuffer<Params> args;
[[vk::binding(1,0)]] RWStructuredBuffer<Row> rows;
[[vk::binding(2,0)]] RWStructuredBuffer<Edge> edges;
#ifdef PRESSURE_GRAPH
[[vk::binding(3,0)]] RWStructuredBuffer<uint> info;
[[vk::binding(4,0)]] RWStructuredBuffer<uint> links;
[[vk::binding(5,0)]] StructuredBuffer<int> keys;
[[vk::binding(6,0)]] RWStructuredBuffer<uint> directory;
[[vk::binding(7,0)]] RWStructuredBuffer<uint> labels;
[[vk::binding(8,0)]] RWStructuredBuffer<uint> heads;
[[vk::binding(9,0)]] StructuredBuffer<float> aperture0;
[[vk::binding(10,0)]] StructuredBuffer<float> aperture1;
[[vk::binding(11,0)]] StructuredBuffer<float> aperture2;
[[vk::binding(12,0)]] RWStructuredBuffer<uint> seam;
#else
[[vk::binding(3,0)]] StructuredBuffer<uint> order;
[[vk::binding(4,0)]] StructuredBuffer<uint> children;
[[vk::binding(5,0)]] RWStructuredBuffer<float> x;
[[vk::binding(6,0)]] RWStructuredBuffer<float> r;
[[vk::binding(7,0)]] RWStructuredBuffer<float> z;
[[vk::binding(8,0)]] RWStructuredBuffer<float> b;
[[vk::binding(9,0)]] RWStructuredBuffer<float> d;
[[vk::binding(10,0)]] RWStructuredBuffer<float> ad;
[[vk::binding(11,0)]] RWStructuredBuffer<float> sums;
[[vk::binding(12,0)]] RWStructuredBuffer<float> scalars;
#endif
// Whole records per page, starting at Vulkan’s guaranteed 128 MiB.
[[vk::binding(13,0)]] RWStructuredBuffer<Row> rows1;
[[vk::binding(14,0)]] RWStructuredBuffer<Row> rows2;
[[vk::binding(15,0)]] RWStructuredBuffer<Row> rows3;
[[vk::binding(16,0)]] RWStructuredBuffer<Edge> edges1;
[[vk::binding(17,0)]] RWStructuredBuffer<Edge> edges2;
[[vk::binding(18,0)]] RWStructuredBuffer<Edge> edges3;
[[vk::binding(19,0)]] RWStructuredBuffer<Edge> edges4;
[[vk::binding(20,0)]] RWStructuredBuffer<Edge> edges5;
[[vk::binding(21,0)]] RWStructuredBuffer<Edge> edges6;
[[vk::binding(22,0)]] RWStructuredBuffer<Edge> edges7;
Row load_rows(uint index) {
    if(index<(1u<<22)) return rows[index];
    uint shift=22+args[0].pageShift;
    uint local=index&((1u<<shift)-1);
    switch(index>>shift) {
    case 1: return rows1[local];
    case 2: return rows2[local];
    case 3: return rows3[local];
    default: return rows[local];
    }
}
Edge load_edges(uint index) {
    if(index<(1u<<24)) return edges[index];
    uint shift=24+args[0].pageShift;
    uint local=index&((1u<<shift)-1);
    switch(index>>shift) {
    case 1: return edges1[local];
    case 2: return edges2[local];
    case 3: return edges3[local];
    case 4: return edges4[local];
    case 5: return edges5[local];
    case 6: return edges6[local];
    case 7: return edges7[local];
    default: return edges[local];
    }
}
static const uint none=0xffffffffu;
// Directory words: fine cells, face page length, edge capacity, used edges,
// level count, cold start, graph changed, connectivity changed, candidate
// level, sealed component present. Level spans start at word 16.
uint levelBase(uint l) { return 16+2*l; }
uint levelSize(uint l) { return 17+2*l; }
static const uint meta=64;
