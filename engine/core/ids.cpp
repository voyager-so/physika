// SPDX-License-Identifier: MIT OR Apache-2.0
#include "intent.h"
#include <algorithm>
#include <tuple>

namespace physika::core {
namespace {
[[noreturn]] void invalid_stream() {
  throw Error("core.stream", "Invalid or duplicate stream", "Check the stream dictionary and producers");
}
std::string escape(std::string_view s) {
  std::string out;
  if (s.empty()) invalid_stream();
  for (char c : s) {
    switch (c) {
      case '%': out += "%25"; break;
      case ':': out += "%3A"; break;
      case '/': out += "%2F"; break;
      case 0: invalid_stream();
      default: out += c;
    }
  }
  return out;
}

std::string key(const StreamName &n) {
  return escape(n.kind)+":"+escape(n.name)+"/"+escape(n.table);
}

using Reverse = std::map<std::string, Stream>;
Reverse reverse_names(const Dictionary &d) {
  Reverse r;
  for (auto &[s,k] : d) {
    if (!s || !r.emplace(k,s).second) invalid_stream();
    auto a = k.find(':'), b = k.find('/');
    if (!a || a == k.npos || b == k.npos || b <= a+1 || b+1 == k.size() ||
        k.find(':',a+1) != k.npos || k.find('/',b+1) != k.npos || k.find(char(0)) != k.npos)
      invalid_stream();
    for (size_t i = k.find('%'); i != k.npos; i = k.find('%',i+3)) {
      auto code = k.substr(i,3);
      if (code != "%25" && code != "%3A" && code != "%2F") invalid_stream();
    }
  }
  return r;
}

Stream append(Dictionary &d, const std::string &k) {
  uint32_t n = d.empty() ? 1 : d.rbegin()->first+1;
  if (n > UINT16_MAX)
    throw Error("core.stream_limit", "Stream dictionary full", "Reduce the number of streams");
  d.emplace_hint(d.end(),Stream(n),k);
  return Stream(n);
}

[[noreturn]] void invalid_birth() {
  throw Error("core.lineage", "Invalid birth range", "Check stream, sequence, ancestry and tick order");
}
}

Id make_id(Stream s, uint64_t seq) {
  if (!s || seq >= sequence_limit)
    throw Error("core.id", "Id out of range", "Use a nonzero stream and fewer births");
  return (Id(s)<<48) | seq;
}

std::map<Stream,Stream> Streams::adopt(const Dictionary &d) {
  auto existing = reverse_names(names);
  reverse_names(d);
  Dictionary merged = names;
  std::map<Stream,Stream> remap;
  for (auto &[s,k] : d) {
    auto old = existing.find(k);
    if (old != existing.end()) remap[s] = old->second;
    else if (merged.emplace(s,k).second) remap[s] = s;
  }
  for (auto &[s,k] : d)
    if (!remap.count(s)) remap[s] = append(merged,k);
  names.swap(merged);
  return remap;
}

void Streams::assign(std::vector<StreamName> input) {
  auto tuple = [](const StreamName &s){ return std::tie(s.kind,s.name,s.table); };
  std::sort(input.begin(),input.end(),[&](auto &a, auto &b){ return tuple(a) < tuple(b); });
  Dictionary merged = names;
  auto existing = reverse_names(names);
  for (size_t i = 0; i < input.size(); ++i) {
    if (i && tuple(input[i-1]) == tuple(input[i])) invalid_stream();
    auto k = key(input[i]);
    if (!existing.count(k)) append(merged,k);
  }
  names.swap(merged);
}

Stream Streams::find(const StreamName &name) const {
  auto k = key(name);
  for (auto &[s,v] : names) if (k == v && s) return s;
  invalid_stream();
}

const std::vector<LineageSpan> &Ledger::spans(Stream s) const {
  if (!s) invalid_stream();
  static const std::vector<LineageSpan> empty;
  auto i = entries_.find(s);
  return i == entries_.end() ? empty : i->second;
}

uint64_t Ledger::next(Stream s) const {
  auto &v = spans(s);
  return v.empty() ? 0 : sequence(v.back().first)+v.back().count;
}

std::vector<LineageSpan> Ledger::plan(int64_t tick, const std::vector<Birth> &births) const {
  std::map<Stream,uint64_t> counters;
  std::vector<LineageSpan> out;
  out.reserve(births.size());
  for (auto &b : births) {
    if (!b.count) continue;
    auto &v = spans(b.stream);
    auto &seq = counters.try_emplace(b.stream,next(b.stream)).first->second;
    if (tick < 0 || (!v.empty() && tick < v.back().tick) || b.cause > Cause::reseed ||
        b.count > sequence_limit-seq) invalid_birth();
    Id first = make_id(b.stream,seq);
    Id root = !b.parent && !b.root && b.cause == Cause::authored ? first : b.root;
    out.push_back({first,b.count,b.cause,b.parent,root,tick});
    seq += b.count;
  }
  return out;
}

void Ledger::commit(const std::vector<LineageSpan> &batch) {
  // A batch may arrive grouped by stream, with children before parents.
  // Roll back every affected tail together on any invalid range.
  std::map<Stream,size_t> old;
  // Reserve each initial stream once. Later ticks retain geometric growth.
  for (auto &b : batch) ++old[stream(b.first)];
  for (auto &[s,n] : old) {
    if (!s) invalid_birth();
    auto &v = entries_[s];
    if (v.empty()) v.reserve(n);
    n = v.size();
  }
  try {
    for (auto &b : batch) {
      Stream s = stream(b.first);
      if (!s || !b.count || sequence(b.first) != next(s) || b.tick < 0 ||
          b.count > sequence_limit-sequence(b.first) || b.cause > Cause::reseed) invalid_birth();
      auto &v = entries_[s];
      if (!v.empty() && v.back().tick > b.tick) invalid_birth();
      v.push_back(b);
    }
    // Only new tails can form cycles. Colour each new span once, even
    // when the input lists a deep fracture hierarchy in reverse order.
    std::map<Stream,std::vector<uint8_t>> colours;
    for (auto [s,n] : old) colours[s].resize(entries_.at(s).size()-n);
    std::vector<uint8_t *> path;
    for (auto &b : batch) {
      if (!b.parent) {
        if (b.cause != Cause::authored || b.count != 1 || b.root != b.first) invalid_birth();
      } else {
        auto &p = lookup(b.parent);
        if (p.tick > b.tick || p.root != b.root || lookup(b.root).parent ||
            p.first == b.first) invalid_birth();
        path.clear();
        for (auto *node = &p; node->parent; node = &lookup(node->parent)) {
          Stream s = stream(node->first);
          if (!old.count(s)) break;
          size_t i = node-entries_.at(s).data();
          if (i < old.at(s)) break;
          auto &mark = colours.at(s)[i-old.at(s)];
          if (mark == 2) break;
          if (mark == 1) invalid_birth();
          mark = 1;
          path.push_back(&mark);
        }
        for (auto mark : path) *mark = 2;
      }
    }
  } catch (...) {
    for (auto [s,n] : old) entries_.at(s).resize(n);
    throw;
  }
}

void Ledger::rewind(int64_t tick) {
  for (auto &[s,v] : entries_)
    while (!v.empty() && v.back().tick > tick) v.pop_back();
}

const LineageSpan &Ledger::lookup(Id id) const {
  auto &v = spans(stream(id));
  // A singleton prefix (typically authored rows) is its own index.
  auto i = sequence(id);
  if (i < v.size() && v[i].first == id) return v[i];
  auto it = std::upper_bound(v.begin(),v.end(),id,[](Id x, auto &b){ return x < b.first; });
  if (it == v.begin() || id-(it-1)->first >= (it-1)->count) invalid_birth();
  return *(it-1);
}
} // namespace physika::core
