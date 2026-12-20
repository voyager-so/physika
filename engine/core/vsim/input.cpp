// SPDX-License-Identifier: MIT OR Apache-2.0
#include "input.h"
#include <tuple>
namespace physika::core::vsim {
namespace {
const TableDecl &schema(const Intent &in, const string &name) {
  auto i = in.schemas.find(name);
  check(i != in.schemas.end(), name);
  return i->second;
}
void identities(Intent &in, Ledger &ledger) {
  ledger.commit(in.lineage);
  std::unordered_set<Id> seen;
  for (auto id : in.dense) {
    ledger.lookup(id);
    check(seen.insert(id).second, "dense id");
  }
  seen.clear();
  seen.reserve(in.objects.size());
  for (auto &o : in.objects) {
    check(ledger.lookup(o.id).parent == o.parent, "object lineage");
    for (auto id : {o.piece, o.link})
      if (id)
        check(seen.insert(id).second && ledger.lookup(id).parent == o.id,
              "piece or link lineage");
  }
}
void read_blocks(const Blocks &blocks, const Read &read, void *out) {
  auto p = static_cast<std::byte *>(out);
  for (auto &b : blocks) {
    check(bool(read), "read callback");
    read(b, p);
    check(hash({p, size_t(b.bytes)}) == b.hash, "block hash");
    p += b.bytes;
  }
}
void charge(uint64_t &budget, uint64_t n) {
  if (n > budget)
    throw Error("vsim.memory", "Input exceeds remaining host budget",
                "Raise the host budget or reduce input.", {}, {}, n);
  budget -= n;
}
void charge(uint64_t &budget, const Track &t) {
  for (auto &[name, refs] : t.columns)
    charge(budget, length(refs));
}

void mesh(ByteView bytes) {
  check(bytes.size >= 8, "mesh header");
  auto p = static_cast<const std::byte *>(bytes.data);
  auto word = [&](size_t i) {
    uint32_t x;
    std::memcpy(&x, p + 4 * i, 4);
    return x;
  };
  uint64_t n = word(0), t = word(1);
  check(bytes.size == 8 + 12 * n + 76 * t, "mesh size");
  for (size_t i = 2; i < bytes.size / 4 - t; i++) {
    if (i >= 2 + 3 * n && i < 2 + 3 * n + 3 * t)
      check(word(i) < n, "mesh index");
    else {
      float f;
      std::memcpy(&f, p + 4 * i, 4);
      check(std::isfinite(f), "mesh data");
    }
  }
}
void prototypes(const Intent &in, uint64_t scratch) {
  std::set<Hash> visited, active, meshes;
  for (auto &p : in.prototypes) {
    if (p.mesh && meshes.insert(*p.mesh).second)
      mesh(in.assets.at(*p.mesh));
    std::vector<std::pair<Hash, bool>> stack{{p.collision, false}};
    while (!stack.empty()) {
      auto [key, done] = stack.back();
      stack.pop_back();
      if (done) {
        visited.insert(key);
        active.erase(key);
        continue;
      }
      if (visited.count(key))
        continue;
      check(active.insert(key).second, "shape cycle");
      auto bytes = in.assets.at(key);
      // A decoded shape lives only until its child hashes are queued.
      auto available = scratch;
      if (bytes.size >= 40)
        charge(available, bytes.size - 40);
      auto shape = decode_shape(bytes);
      stack.emplace_back(key, true);
      for (auto &c : shape.children)
        stack.emplace_back(c.shape, false);
    }
  }
}
} // namespace

Scene::Scene(Value scene, Catalog &catalog, Intent &in, Ledger &ledger)
    : Scene(scene, catalog, in, ledger, lineage(scene["lineage"], in.streams, 0)) {}

Scene::Scene(Value scene, Catalog &catalog, Intent &in, Ledger &ledger,
             std::vector<LineageSpan> spans)
    : layout{catalog, "scene"} {
  scene["tables"].items([&](string name, Value v) {
    Track t{0, 0, name, v["count"].count(), layout.columns(v["columns"])};
    dimensions(t.columns, schema(in, name), t.count, false);
    verify(v, t.count, t.columns);
    tables.emplace(name, std::move(t));
  });
  scene["assets"].items([&](string h, Value a) {
    assets.emplace(parse_hash(h), layout.blocks(a));
  });
  std::tuple<int64_t, float, string> prev{-1, 0, {}};
  scene["tracks"].each([&](Value v) {
    double frac = v["frac"].real();
    check(frac >= 0 && frac <= 1 && (v["tick"].tick() || !frac),
          "track fraction");
    Track t{v["tick"].tick(), v["frac"].scalar(), v["table"].str(),
            v["count"].count(), layout.columns(v["columns"])};
    auto key = std::make_tuple(t.tick, t.frac, t.table);
    check(!tables.count(t.table) && key > prev, "track order or fraction");
    prev = key;
    check(t.tick <= in.clock.last(), "track tick");
    auto &decl = schema(in, t.table);
    for (auto &c : decl.columns)
      check(!c.roles, "track roles");
    dimensions(t.columns, decl, t.count, false);
    in.tracks.push_back(std::move(t));
  });
  layout.size();
  in.lineage = std::move(spans);
  identities(in, ledger);
  for (auto &p : in.prototypes)
    check(assets.count(p.collision) && (!p.mesh || assets.count(*p.mesh)),
          "prototype asset");
}
Table sample(const Track &t, const TableDecl &decl, const Read &read,
             uint64_t budget) {
  check(t.table == decl.name, "sample schema");
  dimensions(t.columns, decl, t.count, false);
  charge(budget, t);
  auto d = decl;
  d.capacity = t.count;
  Table result(std::move(d));
  result.resize(t.count);
  for (auto &[name, refs] : t.columns)
    read_blocks(refs, read, result.data(result.index(name)));
  return result;
}
void replay(string_view text, const Intent &in, Generation &g, const std::vector<TableDecl> &projection, const Read &read,
            const std::function<void(Table &, uint32_t)> &grow) {
  Json doc(text);
  auto v=doc.root();
  check(v["tick"].tick()==g.tick.k && v["time"].str()==g.tick.time.str(),"replay clock");
  auto tables=v["tables"];
  for (auto &decl:projection) {
    auto &name=decl.name;
    auto &t=g.tables.at(name);
    auto row=tables[name.c_str()];
    uint32_t n=row["count"].count();
    Columns columns;
    row["columns"].items([&](string key,Value refs) {
      auto &out=columns[key];
      refs.each([&](Value ref) {
        auto b=reference(ref);
        int64_t tick=0;
        auto parsed=std::from_chars(b.pack.data(),b.pack.data()+b.pack.size(),tick);
        check(b.pack=="scene" || (parsed.ec==std::errc() && tick>=0 && tick<=g.tick.k && b.pack==pack_name(tick)),
              "replay block pack");
        out.push_back(std::move(b));
      });
    });
    dimensions(columns,t.schema(),n,true);
    verify(row,n,columns);
    grow(t,n);
    t.resize(n);
    for (auto &[key,refs]:columns) read_blocks(refs,read,t.data(t.index(key)));
  }
  g.births=lineage(v["lineage"],in.streams,g.tick.k);
  if (!v["knot_h"].null()) g.knot_h=v["knot_h"].scalar();
}
Snapshot snapshot(const Intent &in, string_view text, const Read &read, uint64_t budget) {
  Json doc(text);
  auto v = doc.root();
  int64_t k = v["tick"].tick();
  check(k <= in.clock.last() && v["checkpoint"].number() == 1, "checkpoint tick/version");
  if (v["key"].str() != checkpoint_key(in, k))
    throw Error("world.checkpoint", "Checkpoint build or inputs differ", "Rebake from tick zero.");
  Catalog catalog;
  Layout layout{catalog, "checkpoint-" + pack_name(k)};
  auto blocks = layout.blocks(v["state"]);
  layout.size();
  Signature signature(1);
  signature.column("state", blocks);
  check(signature.finish() == v["hash"].str(), "checkpoint hash");
  auto n = length(blocks);
  charge(budget, block_size);
  return {k, Checkpoint(std::move(blocks), read, n, budget)};
}

Intent load(string_view m, string_view s, const Read &read, uint64_t budget,
            Catalog *catalog) {
  Json doc(m);
  auto in = manifest(doc.root());
  // Exclude the duration and lazy track suffix. The index key folds in
  // resolved time spans and sampled column hashes up to its own tick.
  auto root = doc.root();
  yyjson_set_str(root["engine"]["build"].p, PHYSIKA_BUILD);
  string key;
  root.items([&](string name, Value v) {
    if (name == "clock") v = v["t0"];
    size_t size = 0;
    std::unique_ptr<char, decltype(&free)> text(yyjson_val_write(v.p, 0, &size), free);
    check(bool(text), "checkpoint manifest");
    key += name + ":" + hex(hash({text.get(), size}));
  });
  doc.doc.reset();
  Catalog known;
  Scene scene = [&] {
    Ledger ledger;
    Json scene_doc(s);
    auto value = scene_doc.root();
    Scene scene(value, known, in, ledger);
    value["tables"].items([&](string name, Value t) { key += name + ":" + t["hash"].str(); });
    for (auto &[h, refs] : scene.assets) key += hex(h);
    Output output;
    key += output.dump(output.val(value["lineage"]));
    in.initial_key = hash({key.data(), key.size()});
    return scene;
  }();
  // Preflight the entire eager set before the first callback or payload
  // allocation.
  for (auto &[key, refs] : scene.assets)
    charge(budget, length(refs));
  auto scratch = budget;
  for (auto &[name, t] : scene.tables)
    charge(budget, t);
  for (auto &[key, refs] : scene.assets) {
    Bytes data(length(refs));
    read_blocks(refs, read, data.data());
    check(in.assets.insert(std::move(data)) == key, "asset hash");
  }
  prototypes(in, scratch);
  for (auto &[name, t] : scene.tables)
    in.initial.emplace(name, sample(t, in.schemas.at(name), read));
  if (catalog)
    *catalog = std::move(known);
  return in;
}
} // namespace physika::core::vsim
