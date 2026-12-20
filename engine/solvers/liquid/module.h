// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "solvers/smoke/module.h"
#include <filesystem>
namespace physika::liquid {
void study(const std::filesystem::path &, const std::filesystem::path &, gpu::Session *);
void warm_liquid(gpu::Device &);
std::unique_ptr<world::Module> create(core::Record, std::string, std::shared_ptr<smoke::Feedback>);
}
