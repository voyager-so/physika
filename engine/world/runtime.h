// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "module.h"
namespace physika::world {
inline bool streamed(std::string_view table) {
  return table == "fluid.field" || table == "rigid.load" || table == "rigid.pose" || table == "rigid.field" || table == "rigid.deform";
}
Tables streamed_inputs(const Intent &, size_t &cursor, int64_t tick, const Read &, uint64_t &available);
void execute(Module &, const Declaration &, Context &, std::function<void()> validate_motion = {});
void add_modules(std::vector<std::unique_ptr<Module>> &, const Intent &, bool skip_gas);
std::vector<size_t> schedule(const std::vector<Declaration> &);
[[noreturn]] void no_resume();
}
