// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "intent.h"
#include "checkpoint.h"
#include <filesystem>

namespace physika::core {
inline constexpr size_t block_size = 1u << 20;
struct Generation {
  Tick tick;
  uint64_t serial;
  Tables tables;
  Grids grids;
  std::vector<LineageSpan> births;
  std::vector<Id> dense;
  std::optional<float> knot_h;
  std::vector<std::string> warnings;
  Vec3 gravity{}; // resolved by rigid for downstream consumers of this interval
};
namespace vsim {
using Catalog = std::map<Hash, Block>;
Intent load(std::string_view manifest, std::string_view scene, const Read &,
            uint64_t budget = UINT64_MAX, Catalog *catalog = nullptr);
Table sample(const Track &, const TableDecl &, const Read &, uint64_t budget = UINT64_MAX);
// Read a published table projection for a downstream-only bake.
void replay(std::string_view index, const Intent &, Generation &, const std::vector<TableDecl> &, const Read &,
            const std::function<void(Table &, uint32_t)> &grow);
std::string error_json(const Error &);
std::string resolved_manifest(std::string_view manifest, std::string_view build);
std::string inspect(const std::filesystem::path &path);
// Empty write callback computes the same index without persisting bytes.
struct Index { std::string json; uint64_t pack_bytes; };
Index index(const Generation &, Catalog &, const Write &);
std::string checkpoint(const Intent &, int64_t, const Write &, uint64_t budget,
                       const std::function<void(Checkpoint &)> &);
struct Snapshot { int64_t tick; Checkpoint state; };
Snapshot snapshot(const Intent &, std::string_view, const Read &, uint64_t budget);
Catalog prefix(const std::filesystem::path &, int64_t tick);
struct Directory {
  std::filesystem::path path;
  void read(const Block &, void *) const;
  void write(const Block &, const void *) const;
  // Publish the writer’s index only after verifying the staged pack size.
  void publish(int64_t tick, std::string_view index_json, uint64_t pack_bytes) const;
};
} // namespace vsim
} // namespace physika::core
