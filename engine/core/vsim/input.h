// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "blocks.h"
namespace physika::core::vsim {
Intent manifest(Value);
std::vector<LineageSpan> lineage(Value, const Streams &, int64_t);
struct Scene {
  Layout layout;
  std::map<string, Track> tables;
  std::map<Hash, Blocks> assets;
  Scene(Value, Catalog &, Intent &, Ledger &);
  Scene(Value, Catalog &, Intent &, Ledger &, std::vector<LineageSpan>);
};
} // namespace physika::core::vsim
