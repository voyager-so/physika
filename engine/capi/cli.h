// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <map>
#include "physika.h"
#include <string>
#include <string_view>
#include <filesystem>

// Private CLI metadata. Simulation, I/O and sampling use the public ABI.
namespace physika::gpu { struct Session; }
namespace physika::cli {
int replay(vs_world &, uint32_t threads, gpu::Session *, std::string_view manifest,
           std::string_view scene, std::string_view checkpoint, int64_t tick,
           const vs_callbacks &, vs_error *);
void use_session(vs_world &, gpu::Session *);
void budget_output(vs_world &, uint64_t bytes);
void prepare_export(vs_world &, std::string_view module);
uint64_t disk_left(const vs_world &);
void charge_output(vs_world &, uint64_t bytes);
void copy_prefix(vs_world &, const std::filesystem::path &, const std::filesystem::path &, int64_t);
bool host_sampled(const vs_world &);
void retire_checkpoint(vs_world &, uint64_t bytes);
int64_t last_tick(const vs_world &);
std::map<std::string,double> metrics(const vs_world &);
std::string diagnostics(const vs_world &);
}
