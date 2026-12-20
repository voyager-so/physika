# SPDX-License-Identifier: MIT OR Apache-2.0
file(READ "${input}" data HEX)
string(REGEX REPLACE "(..)" "0x\\1," data "${data}")
file(WRITE "${output}" "#pragma once
#include \"core/asset.h\"
namespace physika::gpu::embedded {
alignas(4) inline constexpr unsigned char ${entry}_data[] = {${data}};
inline constexpr core::ByteView ${entry}{${entry}_data,sizeof(${entry}_data)};
}
")
