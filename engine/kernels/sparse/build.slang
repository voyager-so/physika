// SPDX-License-Identifier: MIT OR Apache-2.0
#include "sparse/probe.slang"
[[vk::binding(0,0)]] StructuredBuffer<uint> args;
[[vk::binding(1,0)]] StructuredBuffer<uint> count;
[[vk::binding(2,0)]] StructuredBuffer<int> src;
[[vk::binding(3,0)]] StructuredBuffer<uint> ranks;
[[vk::binding(4,0)]] StructuredBuffer<uint2> table;
[[vk::binding(5,0)]] RWStructuredBuffer<uint> dst;
[[vk::binding(6,0)]] RWStructuredBuffer<uint> dimensions;
[[vk::binding(7,0)]] RWStructuredBuffer<uint> requiredTiles;

int3 keyAt(uint i) { return int3(src[3*i], src[3*i+1], src[3*i+2]); }
void put(uint i, int3 k) {
    dst[3*i] = uint(k.x);
    dst[3*i+1] = uint(k.y);
    dst[3*i+2] = uint(k.z);
}
bool beforeKey(int3 a, int3 b) {
    return a.z != b.z ? a.z < b.z : a.y != b.y ? a.y < b.y : a.x < b.x;
}
[shader("compute")]
[numthreads(64,1,1)]
void sparse_build(uint3 tid : SV_DispatchThreadID) {
    uint op = args[0], width = args[1], i = args[2] + tid.x;
    uint n = count[0];
    if (n > args[3] && op != 5) {
        if (op == 3 && i == 0) {
            requiredTiles[0] = n;
            dimensions[0] = dimensions[1] = 0;
        }
        return;
    }
    if (op == 0) {
        // Stable merge by rank in the opposite run. Left wins equal keys.
        if (i >= n) return;
        int3 k = keyAt(i);
        uint base = (i ^ width) & ~(width-1);
        uint lo = base, hi = min(n, base + width);
        while (lo < hi) {
            uint mid = (lo + hi) / 2;
            int3 other = keyAt(mid);
            if ((i & width) != 0 ? !beforeKey(k, other) : beforeKey(other, k))
                lo = mid + 1;
            else hi = mid;
        }
        put((i & ~width) + lo - base, k);
    } else if (op == 1) {
        if (i >= n) return;
        uint flag = 1;
        if (i != 0) flag = uint(any(keyAt(i) != keyAt(i-1)));
        dst[i] = flag;
    } else if (op == 2) {
        if (i >= n) return;
        uint sum = ranks[i];
        if (i >= width) sum += ranks[i-width];
        dst[i] = sum;
    } else if (op == 3) {
        if (i != 0) return;
        uint active = 0;
        if (n != 0) active = ranks[n-1];
        requiredTiles[0] = active;
        if (active > args[4]) active = 0;
        uint slots = 1;
        while (slots < 2*active) slots *= 2;
        dimensions[0] = active;
        dimensions[1] = slots-1;
    } else if (op == 4) {
        if (i >= n || dimensions[0] == 0) return;
        if (i != 0) { if (ranks[i] == ranks[i-1]) return; }
        put(ranks[i]-1, keyAt(i));
    } else if (op == 5) {
        if (i > dimensions[1]) return;
        dst[2*i] = 0;
        dst[2*i+1] = 0xffffffffu;
    } else if (op == 6) {
        if (i >= dimensions[0]) return;
        // Every slot monotonically keeps the earliest row to reach it.
        // A displaced row continues exactly where serial probing would.
        uint mask = dimensions[1], row = i, slot = fingerprint(keyAt(i)) & mask;
        for (uint p = 0; p <= mask; ++p) {
            uint old;
            InterlockedMin(dst[2*slot+1], row, old);
            if (old == 0xffffffffu) break;
            row = max(row, old);
            slot = (slot+1) & mask;
        }
    } else if (op == 7) {
        if (i > dimensions[1]) return;
        uint row = dst[2*i+1];
        if (row != 0xffffffffu) dst[2*i] = fingerprint(keyAt(row));
    } else {
        if (i >= dimensions[0]) return;
        for (uint j = 0; j < 3; ++j) {
            uint face = width+j, axis = face/2;
            int3 k = keyAt(i);
            bool high = (face & 1) != 0;
            uint row = 0xffffffffu;
            if (k[axis] != (high ? 2147483640 : (-2147483647-1))) {
                k[axis] += high ? 8 : -8;
                row = tile_row(k, src, table, dimensions[1]);
            }
            dst[3*i+j] = row;
        }
    }
}
