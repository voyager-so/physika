// SPDX-License-Identifier: MIT OR Apache-2.0
#include "capi/physika.h"
#include "world/module.h"
#include <type_traits>

// Compile the seam on every build, including while the lanes implement it.
namespace physika::core {
static_assert(VS_ABI == 2);
static_assert(uint32_t(Type::u8) == VS_U8 && uint32_t(Type::u32) == VS_U32 &&
              uint32_t(Type::i32) == VS_I32 && uint32_t(Type::i64) == VS_I64 &&
              uint32_t(Type::u64) == VS_U64 && uint32_t(Type::f32) == VS_F32);
static_assert(PUBLISHED == 1 && STATE == 2 && BOTH == (PUBLISHED | STATE));
static_assert(stream(UINT64_MAX) == 65535 && sequence(UINT64_MAX) == sequence_limit - 1);
static_assert(stream(sequence_limit) == 1 && sequence(sequence_limit) == 0);
static_assert(offsetof(LineageSpan, parent) == 16 && offsetof(LineageSpan, tick) == 32);
static_assert(cell(-1,-1,-1) == 511 && cell(8,0,0) == 0 && cell(1,2,3) == 209);
static_assert(tile_origin(-9) == -16 && tile_origin(-8) == -8 && tile_origin(-1) == -8);
static_assert(tile_origin(INT32_MIN) == INT32_MIN && tile_origin(INT32_MAX) == INT32_MAX - 7);
static_assert(std::is_same_v<decltype(std::declval<const Table &>().get<float>("P", 3)), const float *>);
static_assert(std::is_same_v<decltype(std::declval<Table &>().get<uint64_t>("id")), uint64_t *>);
} // namespace physika::core

namespace physika::world {
static_assert(core::negative_face(2, 511) + 1 == core::high_face(0, 0, 0));
static_assert(core::high_face(2, 7, 7) + 1 == core::face_slots);
static_assert(std::is_same_v<gpu::Page, vs_page>);
static_assert(std::is_constructible_v<gpu::Command, gpu::Dispatch>);
static_assert(std::is_constructible_v<gpu::Command, gpu::Copy>);
static_assert(std::is_constructible_v<gpu::Command, gpu::Barrier>);
static_assert(std::is_same_v<decltype(Context::gpu), DeviceContext *>);
static_assert(std::is_same_v<decltype(Demand::arrays), gpu::Plan>);
} // namespace physika::world
