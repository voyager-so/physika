// SPDX-License-Identifier: MIT OR Apache-2.0
#ifndef PHYSIKA_SPARSE_PROBE
#define PHYSIKA_SPARSE_PROBE
// Keys are signed voxel origins. Triples have no trailing alignment word.
int3 tile_origin(int3 voxel) { return voxel & ~7; }
uint cell(int3 voxel) {
    uint3 p = uint3(voxel) & 7u;
    return p.x + 8u*p.y + 64u*p.z;
}
uint fingerprint(int3 origin) {
    uint3 k = uint3(origin / 8);
    return (k.x * 73856093u) ^ (k.y * 19349663u) ^ (k.z * 83492791u);
}
uint tile_row(int3 origin, StructuredBuffer<int> keys, StructuredBuffer<uint2> lookup, uint mask) {
    uint h = fingerprint(origin);
    uint i = h & mask;
    for (uint probe = 0; probe <= mask; ++probe) {
        uint2 slot = lookup[i];
        if (slot.y == 0xffffffffu) return slot.y;
        if (slot.x == h) {
            uint j = 3u * slot.y;
            if (all(int3(keys[j], keys[j+1], keys[j+2]) == origin)) return slot.y;
        }
        i = (i + 1u) & mask;
    }
    return 0xffffffffu;
}
static const uint face_slots = 1728;
uint negative_face(uint axis, uint offset) { return axis * 512 + offset; }
uint high_face(uint axis, uint u, uint v) { return 1536 + axis * 64 + u + 8*v; }
uint2 positive_face(uint row, uint axis, uint offset, uint neighbour) {
    uint stride = 1u << (3 * axis);
    if ((offset & (7 * stride)) != 7 * stride)
        return uint2(row, negative_face(axis, offset + stride));
    if (neighbour != 0xffffffffu)
        return uint2(neighbour, negative_face(axis, offset - 7 * stride));
    uint u = (offset >> (axis == 0 ? 3 : 0)) & 7;
    uint v = (offset >> (axis == 2 ? 3 : 6)) & 7;
    return uint2(row, high_face(axis, u, v));
}
// Pass inclusive signed clip bounds (INT_MIN..INT_MAX when unbounded).
// Resolve the field page from row before sampling. Triples are packed.
float field_component(int3 ijk, int3 low, int3 high, uint row, uint perPage,
                      StructuredBuffer<float> page, uint lanes, uint lane, float background) {
    if (row == 0xffffffffu || any(ijk < low) || any(ijk > high)) return background;
    return page[((row % perPage)*512 + cell(ijk))*lanes + lane];
}
#endif
