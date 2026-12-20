// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "gpu/device.h"
#include <filesystem>

namespace physika::cloth {
using Path = std::filesystem::path;
void solve(const Path &, const Path &, const Path &, uint32_t, uint32_t, gpu::Session *);
void warm(gpu::Device &);
}
