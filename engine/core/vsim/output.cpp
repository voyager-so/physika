// SPDX-License-Identifier: MIT OR Apache-2.0
#include "blocks.h"
#include <fstream>

namespace physika::core::vsim {
namespace {
struct Writer : Output {
  const Catalog &committed;
  Catalog pending;
  const Write &sink;
  string pack;
  uint64_t offset = 0;
  std::vector<size_t> sorted;
  Blocks column_refs;
  Writer(const Catalog &c, const Write &w, int64_t k)
      : committed(c), sink(w), pack(pack_name(k)) {}

  void append_blocks(Node a, Blocks &refs, ByteView data) {
    auto p = static_cast<const std::byte *>(data.data);
    while (data.size) {
      size_t n = std::min(data.size, block_size);
      auto h = hash({p, n});
      auto it = committed.find(h);
      if (it == committed.end()) {
        auto [pos, fresh] = pending.try_emplace(h, Block{h, pack, offset, n});
        if (fresh) {
          if (sink)
            sink(pos->second, p);
          offset += n;
        }
        it = pos;
      }
      auto &b = it->second;
      check(b.bytes == n, "block collision");
      refs.push_back(b);
      auto r = obj();
      append(a, r);
      put(r, "hash", hex(h));
      put(r, "pack", b.pack);
      put(r, "offset", b.offset);
      put(r, "bytes", b.bytes);
      p += n;
      data.size -= n;
    }
  }
  Node blocks(const string &name, ByteView data, Signature &sig) {
    column_refs.clear();
    auto a = arr();
    append_blocks(a, column_refs, data);
    sig.column(name, column_refs);
    return a;
  }
  Node bounds(const Table &table, const Grid *grid) {
    auto n = grid ? grid->keys.count() : table.count();
    if (!n)
      return nil();
    std::array<double, 3> lo{}, hi{};
    if (grid) {
      auto p = grid->keys.get<int32_t>("keys", 3);
      for (size_t i = 0; i < n; i++)
        for (int j = 0; j < 3; j++) {
          double x = p[3 * i + j];
          double h = grid->schema.h;
          if (!i || x * h < lo[j])
            lo[j] = x * h;
          if (!i || (x + 7) * h > hi[j])
            hi[j] = (x + 7) * h;
        }
    } else {
      auto &cols = table.schema().columns;
      if (std::none_of(cols.begin(), cols.end(), [](auto &c) {
            return c.name == "P" && (c.roles & PUBLISHED);
          }))
        return nil();
      auto p = table.get<float>("P", 3);
      for (size_t i = 0; i < n; i++)
        for (int j = 0; j < 3; j++) {
          double x = p[3 * i + j];
          check(std::isfinite(x), "position");
          if (!i || x < lo[j])
            lo[j] = x;
          if (!i || x > hi[j])
            hi[j] = x;
        }
    }
    auto b = arr();
    for (auto &point : {lo, hi}) {
      auto a = arr();
      append(b, a);
      for (auto x : point)
        append(a, x);
    }
    return b;
  }
  Node table(const Table &t, const Grid *g = nullptr) {
    auto row = obj();
    uint32_t n = g ? g->keys.count() : t.count();
    put(row, "count", n);
    put(row, "bounds", bounds(t, g));
    Signature sig(n);
    if (g) {
      check(t.count() == uint64_t(n) * 512, "grid value count");
      put(row, "keys",
          blocks("keys", {g->keys.get<int32_t>("keys", 3), 12ull * n}, sig));
    }
    auto columns = put(row, g ? "fields" : "columns", obj());
    // The signature and JSON both use lexical order. Sort indices so
    // publishing a table doesn't allocate a tree node per column.
    const auto &schema = t.schema().columns;
    sorted.clear();
    for (size_t i = 0; i < schema.size(); ++i)
      if (schema[i].roles & PUBLISHED) sorted.push_back(i);
    std::sort(sorted.begin(), sorted.end(), [&](size_t a, size_t b) {
      return schema[a].name < schema[b].name;
    });
    for (auto i : sorted) {
      const auto &c = schema[i];
      put(columns, c.name, blocks(c.name, {t.data(i), t.count() * c.stride()}, sig));
    }
    put(row, "hash", sig.finish());
    return row;
  }
  string run(const Generation &g) {
    auto root = obj();
    put(root, "tick", g.tick.k);
    put(root, "time", g.tick.time.str());
    auto tables = put(root, "tables", obj()), grids = put(root, "grids", obj());
    std::map<uint32_t, uint32_t> counts;
    for (auto &[name, t] : g.tables) {
      auto &cols = t.schema().columns;
      if (std::none_of(cols.begin(), cols.end(),
                       [](auto &c) { return c.roles & PUBLISHED; }))
        continue;
      put(tables, name, table(t));
      if (name == "events") {
        auto p = t.get<uint32_t>("kind");
        for (size_t i = 0; i < t.count(); i++)
          ++counts[p[i]];
      }
    }
    for (auto &[name, grid] : g.grids)
      put(grids, name, table(grid.values, &grid));
    auto events = put(root, "event_counts", obj());
    for (auto [kind, n] : counts)
      put(events, to_string(kind), n);
    put(root, "knot_h", g.knot_h ? val(*g.knot_h) : nil());
    auto dense = put(root, "dense", arr());
    for (auto id : g.dense)
      append(dense, to_string(id));
    auto warnings = put(root, "warnings", arr());
    for (auto &s : g.warnings)
      append(warnings, s);
    return with_lineage(dump(root), g.births);
  }
};
} // namespace

string with_lineage(string text, const std::vector<LineageSpan> &births) {
  check(!text.empty() && text.back() == '}', "index object");
  // Large birth batches can dwarf all other metadata. Append its
  // integer-only rows directly to the final string, avoiding a second
  // object tree and a temporary serialized copy per authored object.
  text.pop_back(); // close the root after the lineage member
  text += R"(,"lineage":{)";
  std::map<Stream, std::vector<const LineageSpan *>> streams;
  for (auto &b : births) streams[stream(b.first)].push_back(&b);
  auto number = [&](auto x) {
    char digits[24];
    auto end = std::to_chars(digits, digits + sizeof digits, x);
    text.append(digits, end.ptr);
  };
  text.reserve(text.size() + 120*births.size());
  for (auto &[id, spans] : streams) {
    if (text.back() != '{') text += ',';
    text += '"';
    number(id);
    text += R"(":[)";
    for (auto b : spans) {
      if (text.back() != '[') text += ',';
      text += R"({"first":")";
      number(b->first);
      text += R"(","count":)";
      number(b->count);
      text += R"(,"cause":)";
      number(uint32_t(b->cause));
      text += R"(,"parent":")";
      number(b->parent);
      text += R"(","root":")";
      number(b->root);
      text += R"(","tick":)";
      number(b->tick);
      text += '}';
    }
    text += ']';
  }
  text += "}}";
  return text;
}

Index index(const Generation &g, Catalog &catalog, const Write &write) {
  Writer w(catalog, write, g.tick.k);
  auto json = w.run(g);
  catalog.merge(w.pending);
  return {std::move(json), w.offset};
}
string checkpoint(const Intent &in, int64_t k, const Write &write, uint64_t budget,
                  const std::function<void(Checkpoint &)> &save) {
  Catalog catalog;
  Writer w(catalog, write, k);
  w.pack = "checkpoint-" + w.pack;
  auto root = w.obj();
  w.put(root, "checkpoint", 1);
  w.put(root, "tick", k);
  w.put(root, "key", checkpoint_key(in, k));
  auto state = w.put(root, "state", w.arr());
  Blocks refs;
  Checkpoint stream(block_size, budget, [&](ByteView data) { w.append_blocks(state, refs, data); });
  save(stream);
  stream.finish();
  Signature signature(1);
  signature.column("state", refs);
  w.put(root, "hash", signature.finish());
  return w.dump(root);
}

string error_json(const Error &e) {
  Output out;
  auto r = out.obj();
  out.put(r, "ok", false);
  out.put(r, "code", e.code);
  out.put(r, "module", e.module);
  out.put(r, "message", e.what());
  out.put(r, "fix", e.fix);
  out.put(r, "path", e.path);
  out.put(r, "target", e.target);
  out.put(out.put(r, "estimate", out.obj()), "bytes", e.bytes);
  return out.dump(r);
}

namespace fs = std::filesystem;
namespace {
void validate_block(const Block &b) {
  check(b.bytes && b.bytes <= block_size && b.offset <= INT64_MAX - b.bytes,
        "block range");
  if (b.pack != "scene") {
    auto pack = b.pack.substr(b.pack.rfind("checkpoint-", 0) == 0 ? 11 : 0);
    auto i = pack.find_first_not_of('0');
    check(!pack.empty(), "pack name");
    auto k = decimal(i == string::npos ? "0" : pack.substr(i));
    check(k <= INT64_MAX && pack_name(int64_t(k)) == pack, "pack name");
  }
}
void write_file(const fs::path &file, const void *p, size_t n,
                uint64_t offset) {
  std::ofstream f(file, std::ios::binary |
                            (offset ? std::ios::app : std::ios::trunc));
  if (offset)
    f.seekp(0, std::ios::end);
  check(f && f.tellp() == std::streamoff(offset), "pack offset");
  if (n)
    f.write(static_cast<const char *>(p), n);
  f.close();
  check(bool(f), "file write");
}
} // namespace
void Directory::read(const Block &b, void *p) const {
  validate_block(b);
  std::ifstream f(path / "packs" / (b.pack + ".pack"), std::ios::binary);
  check(p && f.seekg(std::streamoff(b.offset)) &&
            f.read(static_cast<char *>(p), b.bytes),
        "pack read");
}
void Directory::write(const Block &b, const void *p) const {
  validate_block(b);
  check(p && b.pack != "scene" &&
            !fs::exists(path / "ticks" / (b.pack + ".json")),
        "uncommitted pack");
  fs::create_directories(path / "packs");
  write_file(path / "packs" / (b.pack + ".pack.tmp"), p, b.bytes, b.offset);
}
void Directory::publish(int64_t k, string_view text, uint64_t end) const {
  auto pack = pack_name(k);
  auto packs = path / "packs", ticks = path / "ticks";
  fs::create_directories(packs);
  fs::create_directories(ticks);
  auto file = packs / (pack + ".pack"), tmp = packs / (pack + ".pack.tmp"),
       idx = ticks / (pack + ".json"), stage = ticks / (pack + ".json.tmp");
  check(!fs::exists(idx), "already published tick");
  // A cancelled attempt may have left bytes even if this attempt reuses
  // everything.
  if (!end)
    write_file(tmp, nullptr, 0, 0);
  check(fs::exists(tmp) && fs::file_size(tmp) == end, "staged pack size");
  write_file(stage, text.data(), text.size(), 0);
  fs::rename(tmp, file);
  fs::rename(stage, idx);
}
} // namespace physika::core::vsim
