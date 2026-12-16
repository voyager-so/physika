// SPDX-License-Identifier: MIT OR Apache-2.0
#include "input.h"
#include <fstream>
#include <unordered_map>
namespace physika::core::vsim {
namespace fs = std::filesystem;
namespace {
string read_text(const fs::path &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  auto n = f.tellg();
  check(n >= 0, p.u8string());
  string s(size_t(n), '\0');
  check(f.seekg(0) && f.read(s.data(), n), p.u8string());
  return s;
}

std::set<int64_t> ticks(const fs::path &dir) {
  std::set<int64_t> indexes;
  if (fs::exists(dir))
    for (auto &e : fs::directory_iterator(dir)) {
      auto p = e.path();
      if (p.extension() != ".json")
        continue;
      auto name = p.stem().u8string();
      if (name.size() < 6 ||
          name.find_first_not_of("0123456789") != string::npos)
        continue;
      int64_t k;
      auto r = std::from_chars(name.data(), name.data() + name.size(), k);
      check(r.ec == std::errc() && pack_name(k) == name, "tick filename");
      indexes.insert(k);
    }
  return indexes;
}

struct Take {
  Intent in;
  Catalog known;
  Ledger ledger;
  std::unordered_set<Id> dense;
  explicit Take(Value m) : in(manifest(m)) {}
  void initial(Value s, uint64_t bytes) {
    Scene scene(s, known, in, ledger);
    check(scene.layout.size() == bytes, "scene pack size");
    std::vector<LineageSpan>().swap(in.lineage);
    dense.insert(in.dense.begin(), in.dense.end());
  }
  void tick(int64_t k, Value v, uint64_t bytes) {
    check(v["tick"].tick() == k && v["time"].str() == in.clock.at(k).time.str(),
          "tick time");
    Layout layout{known, pack_name(k)};
    auto tables = v["tables"], grids = v["grids"];
    size_t total = 0;
    for (auto &[name, t] : in.schemas)
      if (std::any_of(t.columns.begin(), t.columns.end(),
                      [](auto &c) { return c.roles & PUBLISHED; })) {
        ++total;
        auto row = tables[name.c_str()];
        auto n = row["count"].count();
        auto cols = layout.columns(row["columns"]);
        dimensions(cols, t, n, true);
        verify(row, n, cols);
      }
    check(total == tables.size() && yyjson_is_obj(tables.p), "take tables");
    check(grids.size() == in.grids.size() && yyjson_is_obj(grids.p),
          "take grids");
    for (auto &g : in.grids) {
      auto row = grids[g.name.c_str()];
      auto n = row["count"].count();
      auto keys = layout.blocks(row["keys"]);
      check(n <= UINT32_MAX / 512 && length(keys) == 12ull * n, "grid keys");
      TableDecl t{g.name, {}};
      for (auto &f : g.fields)
        t.columns.push_back(f.column);
      auto fields = layout.columns(row["fields"]);
      dimensions(fields, t, n * 512, true);
      verify(row, n, fields, &keys);
    }
    check(layout.size() == bytes, "take pack size");
    ledger.commit(lineage(v["lineage"], in.streams, k));
    v["dense"].each([&](Value id) {
      auto n = decimal(id.str());
      ledger.lookup(n);
      check(dense.insert(n).second, "dense id");
    });
    v["warnings"].each([](Value w) { w.str(); });
    if (!v["knot_h"].null())
      check(v["knot_h"].scalar() >= 0, "knot spacing");
    uint64_t count = 0;
    v["event_counts"].items([&](string key, Value n) {
      check(decimal(key) <= UINT32_MAX, "event kind");
      count += n.count();
    });
    check(count ==
              (tables.has("events") ? tables["events"]["count"].count() : 0),
          "event counts");
  }
};

Node summary(Output &o, Value v, bool scene = false) {
  auto row = o.obj();
  for (auto key : {"tables", "grids"}) {
    if (scene && string_view(key) == "grids")
      continue;
    auto group = o.put(row, key, o.obj());
    v[key].items([&](string name, Value t) {
      auto item = o.put(group, name, o.obj());
      for (auto attr : {"count", "bounds", "hash"})
        o.put(item, attr, t[attr]);
    });
  }
  if (scene) {
    o.put(row, "lineage", v["lineage"]);
    o.put(row, "assets", v["assets"].size());
    o.put(row, "tracks", v["tracks"].size());
    return row;
  }
  for (auto key : {"tick", "time", "lineage", "dense", "event_counts",
                   "warnings", "knot_h"})
    o.put(row, key, v[key]);
  return row;
}
} // namespace

Catalog prefix(const fs::path &path, int64_t last) {
  Take take(Json(read_text(path / "manifest.json")).root());
  take.initial(Json(read_text(path / "scene.json")).root(), fs::file_size(path / "packs/scene.pack"));
  for (int64_t k = 0; k <= last; ++k) {
    auto name = pack_name(k);
    take.tick(k, Json(read_text(path / "ticks" / (name + ".json"))).root(),
              fs::file_size(path / "packs" / (name + ".pack")));
  }
  return std::move(take.known);
}

// Build authored spans from the same parsed registry used for validation.
// Parents can follow children. Cache each resolved path, including tombstones.
static std::vector<LineageSpan> authored(const std::vector<Object> &objects) {
  std::unordered_map<Id, Id> parents, roots;
  for (auto &o : objects)
    if (o.parent)
      parents.emplace(o.id, o.parent);
  std::vector<LineageSpan> spans;
  spans.reserve(2 * objects.size());
  std::vector<Id> chain;
  for (auto &o : objects) {
    auto root = o.id;
    chain.clear();
    while (parents.count(root)) {
      auto [it, fresh] = roots.emplace(root, 0);
      if (!fresh) {
        check(it->second != 0, "ancestry cycle");
        root = it->second;
        break;
      }
      chain.push_back(root);
      root = parents.at(root);
    }
    for (auto id : chain)
      roots.at(id) = root;
    spans.push_back({o.id, 1, o.parent ? Cause::fracture : Cause::authored,
                     o.parent, root, 0});
    for (auto id : {o.piece, o.link})
      if (id)
        spans.push_back({id, 1, Cause::authored, o.id, root, 0});
  }
  std::sort(spans.begin(), spans.end(),
            [](auto &a, auto &b) { return a.first < b.first; });
  return spans;
}

string finish_scene(const fs::path &path) {
  Take take(Json(read_text(path / "manifest.json")).root());
  auto text = read_text(path / "scene.json");
  auto spans = authored(take.in.objects);
  for (auto &b : spans)
    check(take.in.streams.names.count(stream(b.first)), "lineage stream");
  Scene scene(Json(text).root(), take.known, take.in, take.ledger, std::move(spans));
  check(scene.layout.size() == fs::file_size(path / "packs/scene.pack"),
        "scene pack size");
  return with_lineage(std::move(text), take.in.lineage);
}

// The Python reader keeps only fingerprints of checked indexes, so random
// column reads do not retain an entire take or trust a replaced index.
string scan(const fs::path &path, bool fingerprints) {
  Output o;
  auto root = o.obj();
  auto read = [&](const string &name) {
    auto s = read_text(path / name);
    if (fingerprints)
      o.put(root, name, hex(hash({s.data(), s.size()})));
    return Json(s);
  };
  auto pack_size = [&](const string &name) {
    return fs::file_size(path / "packs" / (name + ".pack"));
  };
  // Release each parse tree before reading the next.
  Take take = [&] {
    auto doc = read("manifest.json");
    auto m = doc.root();
    if (!fingerprints) {
      o.put(root, "ok", true);
      for (auto key :
           {"vsim", "physika", "up", "units", "origin", "clock", "engine",
            "schemas", "grids", "streams", "objects", "intent"})
        o.put(root, key, m[key]);
    }
    return Take(m);
  }();
  {
    auto s = read("scene.json");
    take.initial(s.root(), pack_size("scene"));
    if (!fingerprints)
      o.put(root, "scene", summary(o, s.root(), true));
  }
  Node frames = nullptr;
  if (!fingerprints) {
    auto modules = o.put(root, "modules", o.arr());
    o.append(modules, "rigid");
    std::set<string> seen;
    for (auto &r : take.in.records)
      if (seen.insert(r.kind).second)
        o.append(modules, r.kind);
    frames = o.put(root, "ticks", o.arr());
  }
  int64_t last = -1;
  for (auto k : ticks(path / "ticks")) {
    check(k == last + 1, "missing tick");
    auto name = pack_name(k);
    auto tick = read("ticks/" + name + ".json");
    take.tick(k, tick.root(), pack_size(name));
    if (frames)
      o.append(frames, summary(o, tick.root()));
    last = k;
  }
  if (!fingerprints) {
    o.put(root, "last_tick", last);
    o.put(root, "complete", last == take.in.clock.last());
    if (fs::exists(path / "report.json"))
      o.put(root, "report", read("report.json").root());
  }
  return o.dump(root);
}
string inspect(const fs::path &path) { return scan(path, false); }
} // namespace physika::core::vsim
