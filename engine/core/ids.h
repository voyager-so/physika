// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace physika::core {
using Id = uint64_t;
using Stream = uint16_t;
using Dictionary = std::map<Stream, std::string>;
inline constexpr uint64_t sequence_limit = uint64_t{1} << 48;
constexpr Stream stream(Id id) { return Stream(id >> 48); }
constexpr uint64_t sequence(Id id) { return id & (sequence_limit - 1); }
Id make_id(Stream, uint64_t seq);
struct StreamName { std::string kind, name, table; };
struct Streams {
  Dictionary names;
  std::map<Stream, Stream> adopt(const Dictionary &);
  void assign(std::vector<StreamName>);
  Stream find(const StreamName &) const;
};
enum class Cause : uint32_t { authored, fracture, break_emit, impact_emit, source_emit, split, reseed };
struct LineageSpan {
  Id first;
  uint32_t count;
  Cause cause;
  Id parent, root;
  int64_t tick;
};
static_assert(sizeof(LineageSpan) == 40);
struct Birth {
  Stream stream;
  uint32_t count;
  Cause cause;
  Id parent, root;
};
class Ledger {
 public:
  // Input already in canonical order. Planning never consumes ids.
  std::vector<LineageSpan> plan(int64_t tick, const std::vector<Birth> &) const;
  void commit(const std::vector<LineageSpan> &);
  void rewind(int64_t tick);
  const LineageSpan &lookup(Id) const;
  uint64_t next(Stream) const;
  const std::vector<LineageSpan> &spans(Stream) const;
 private:
  std::map<Stream, std::vector<LineageSpan>> entries_;
};
} // namespace physika::core
