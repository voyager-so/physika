// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "json.h"
#include <algorithm>
#include <limits>

namespace physika::core::vsim {
string with_lineage(string, const std::vector<LineageSpan> &);
using Columns = std::map<string, Blocks>;
inline string pack_name(int64_t k) {
  check(k >= 0, "tick");
  auto s = to_string(k);
  if (s.size() < 6)
    s.insert(0, 6 - s.size(), '0');
  return s;
}
inline string checkpoint_key(const Intent &in, int64_t k) {
  int64_t tick = k;
  string key = hex(in.initial_key) + "/" + to_string(k);
  // Tick-zero initialization uses the first step for damping and cloud time.
  if (!k) key += "/" + in.clock.at(in.clock.last() ? 1 : 0).dt.str();
  for (auto span : in.clock.spans()) {
    if (!k) break;
    auto n = std::min(k, span.ticks);
    key += "/" + to_string(n) + "*" + span.dt.str();
    k -= n;
  }
  for (auto &t : in.tracks) {
    if (t.tick > tick) break;
    key += "/" + to_string(t.tick) + ":" + t.table + ":" + to_string(t.count);
    for (auto &[name, refs] : t.columns) {
      key += "/" + name;
      for (auto &ref : refs) key += hex(ref.hash);
    }
  }
  return hex(hash({key.data(), key.size()}));
}
inline uint64_t decimal(string_view s) {
  uint64_t n;
  auto r = std::from_chars(s.data(), s.data() + s.size(), n);
  check(r.ec == std::errc() && r.ptr == s.data() + s.size() &&
            (s.size() == 1 || s.front() != '0'),
        "decimal");
  return n;
}
inline uint64_t length(const Blocks &refs) {
  uint64_t size = 0;
  for (auto &b : refs) {
    check(size % block_size == 0 && b.bytes > 0 && b.bytes <= block_size &&
              b.offset <= INT64_MAX - b.bytes,
          "block range");
    size += b.bytes;
  }
  return size;
}

// Per-column identity excludes pack location and therefore survives reuse.
class Signature {
  string bytes;
  template <class T> void add(T n) {
    bytes.append(reinterpret_cast<const char *>(&n), sizeof n);
  }

public:
  explicit Signature(uint32_t n) { add(uint64_t(n)); }
  void column(const string &name, const Blocks &refs) {
    check(name.size() <= UINT32_MAX, "name length");
    add(uint32_t(name.size()));
    bytes += name;
    add(length(refs));
    for (auto &b : refs)
      bytes.append(reinterpret_cast<const char *>(b.hash.data()), 16);
  }
  string finish() const { return hex(hash({bytes.data(), bytes.size()})); }
};

// A physical range is owned by one hash. Only a previously committed
// reference may name another pack. JSON member order is immaterial.
inline Block reference(Value v) {
  return {parse_hash(v["hash"].str()), v["pack"].str(), v["offset"].number(),
          v["bytes"].number(block_size)};
}
struct Layout {
  Catalog &known;
  string current;
  std::map<uint64_t, uint64_t> ranges;
  Blocks blocks(Value a) {
    Blocks out;
    a.each([&](Value v) {
      auto b=reference(v);
      auto [it, fresh] = known.emplace(b.hash, b);
      if (fresh) {
        check(b.pack == current && ranges.emplace(b.offset, b.bytes).second,
              "pack location");
      } else {
        auto &old = it->second;
        check(b.pack == old.pack && b.offset == old.offset &&
                  b.bytes == old.bytes,
              "conflicting block");
      }
      out.push_back(std::move(b));
    });
    length(out);
    return out;
  }
  uint64_t size() const {
    uint64_t offset = 0;
    for (auto [start, n] : ranges) {
      check(start == offset, "pack gap or overlap");
      offset += n;
    }
    return offset;
  }
  Columns columns(Value v) {
    Columns cols;
    v.items([&](string name, Value a) { cols.emplace(name, blocks(a)); });
    return cols;
  }
};
inline void dimensions(const Columns &cols, const TableDecl &schema, uint32_t n,
                       bool published) {
  size_t expected = 0;
  for (auto &c : schema.columns)
    if (!published || (c.roles & PUBLISHED)) {
      auto it = cols.find(c.name);
      check(it != cols.end() && length(it->second) == uint64_t(n) * c.stride(),
            schema.name + "." + c.name);
      ++expected;
    }
  check(expected == cols.size(), schema.name + " columns");
}
inline void verify(Value row, uint32_t count, const Columns &cols,
                   const Blocks *keys = nullptr) {
  Signature sig(count);
  if (keys)
    sig.column("keys", *keys);
  for (auto &[name, b] : cols)
    sig.column(name, b);
  check(row["hash"].str() == sig.finish(), "index hash");
  Value bounds = row["bounds"];
  check(bounds.null() == (!count || (!keys && !cols.count("P"))), "bounds");
  if (!bounds.null()) {
    check(bounds.size() == 2, "bounds length");
    std::array<double, 3> lo;
    bool first = true;
    bounds.each([&](Value v) {
      auto a = v.vec<std::array<double, 3>>();
      if (first)
        lo = a;
      else
        for (int i = 0; i < 3; i++)
          check(lo[i] <= a[i], "inverted bounds");
      first = false;
    });
  }
}
} // namespace physika::core::vsim
