// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "physika.h"
#include <string>
#include <filesystem>

// Private CLI metadata. Simulation, I/O and sampling use the public ABI.
namespace physika::cli {
void copy_prefix(vs_world &, const std::filesystem::path &, const std::filesystem::path &, int64_t);
bool host_sampled(const vs_world &);
void retire_checkpoint(vs_world &, uint64_t bytes);
int64_t last_tick(const vs_world &);
std::string diagnostics(const vs_world &);
}
