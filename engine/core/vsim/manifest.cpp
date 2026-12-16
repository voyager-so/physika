// SPDX-License-Identifier: MIT OR Apache-2.0
#include "../effects.h"
#include "input.h"
#include <unordered_map>
namespace physika::core::vsim {
namespace {
Stream stream_id(uint64_t n) {
  check(n && n <= UINT16_MAX, "stream");
  return Stream(n);
}

ColumnDecl declaration(Value v) {
  static const std::map<string, Type> types = {
      {"u8", Type::u8},   {"u32", Type::u32}, {"i32", Type::i32},
      {"i64", Type::i64}, {"u64", Type::u64}, {"f32", Type::f32}};
  auto s = v["type"].str();
  auto x = s.find('x');
  auto t = types.find(s.substr(0, x));
  check(t != types.end(), "column type");
  uint8_t lanes = 1;
  if (x != s.npos) {
    check(x + 2 == s.size() && s.back() >= '2' && s.back() <= '9',
          "column lanes");
    lanes = uint8_t(s.back() - '0');
  }
  ColumnDecl c{v["name"].str(), t->second, lanes, uint8_t(v["roles"].number(3)),
               v["unit"].str()};
  c.stride();
  for (auto &standard_name : standard)
    if (c.name == standard_name.name)
      check(c.type == standard_name.type && c.lanes == standard_name.lanes &&
                c.unit == standard_name.unit,
            c.name);
  return c;
}
void schemas(Value m, Intent &in) {
  m["schemas"].items([&](string key, Value a) {
    check(!key.empty(), "table name");
    TableDecl t{key, {}};
    a.each([&](Value c) { t.columns.push_back(declaration(c)); });
    Table checked(t);
    in.schemas.emplace(key, std::move(t));
  });
  m["grids"].items([&](string key, Value v) {
    check(!key.empty() && !in.schemas.count(key), "grid name");
    GridDecl g{key, v["h"].scalar(), {}};
    v["fields"].each([&](Value f) {
      auto kind = f["class"].str();
      check(kind == "fog" || kind == "level_set" || kind == "vector",
            "field class");
      FieldDecl field{declaration(f), kind == "fog" ? FieldClass::fog
                                      : kind == "vector"
                                          ? FieldClass::vector
                                          : FieldClass::level_set};
      auto bg = f["background"];
      check(bg.size() == field.column.lanes && bg.size() <= 3, "background");
      size_t i = 0;
      bg.each([&](Value x) { field.background[i++] = x.scalar(); });
      g.fields.push_back(field);
    });
    auto clip = v["clip"];
    if (!clip.null()) {
      check(clip.size() == 2, "clip");
      size_t i = 0;
      g.clip.emplace();
      clip.each([&](Value k) { (*g.clip)[i++] = k.vec<Key>(); });
    }
    Grid checked(g);
    in.grids.push_back(std::move(g));
  });
}
void objects(Value m, Intent &in) {
  // Views stay valid because we reserve the full object array before
  // inserting keys. Mark slot membership in the same lookup.
  std::unordered_map<string_view, bool> keys;
  std::unordered_set<Id> ids;
  auto count = m["objects"].size();
  in.objects.reserve(count);
  keys.reserve(count);
  ids.reserve(count);
  m["objects"].each([&](Value v) {
    Object o{v["key"].str(),
             v["name"].str(),
             decimal(v["id"].str()),
             decimal(v["parent"].str()),
             decimal(v["piece"].str()),
             decimal(v["link"].str())};
    in.objects.push_back(std::move(o));
    auto &obj = in.objects.back();
    check(!obj.key.empty() && keys.emplace(obj.key, false).second && obj.id &&
              ids.insert(obj.id).second,
          "object identity");
  });
  for (auto &o : in.objects)
    check(!o.parent || ids.count(o.parent), "object parent");
  in.slots.reserve(m["slots"].size());
  m["slots"].each([&](Value v) {
    auto key = v.str();
    auto it = keys.find(key);
    check(it != keys.end() && !it->second, "slot key");
    it->second = true;
    in.slots.push_back(std::move(key));
  });
  std::set<std::pair<string, string>> seen;
  m["intent"].each([&](Value v) {
    Record r{v["kind"].str(), v["name"].str(), v["material"].str()};
    bool smoke = r.kind == "smoke";
    check((smoke || r.kind == "debris") &&
              r.name.find_first_not_of(" \t\n\r") != string::npos &&
              seen.emplace(r.kind, r.name).second,
          "intent record");
    std::unordered_set<string> targets;
    v["targets"].each([&](Value k) {
      auto key = k.str();
      check(keys.count(key) && targets.insert(key).second, "intent target");
      r.targets.push_back(key);
    });
    check(!r.targets.empty() && v.size() == (smoke ? 8 : 6), "intent keys");
    auto profile = v["profile"];
    auto fields =
        smoke
            ? std::vector<string>{"area", "fall", "life"}
            : std::vector<string>{"length", "width",       "thickness", "count",
                                  "launch", "restitution", "friction"};
    check(profile.size() == fields.size(), "profile keys");
    for (auto &s : fields)
      r.profile[s] = profile[s.c_str()].scalar();
    auto amount = r.parameters["amount"] = v["amount"].scalar();
    check(effects::debris_amount(amount), "amount");
    if (smoke) {
      auto voxel = r.parameters["voxel"] = v["voxel"].scalar();
      auto turbulence = r.parameters["turbulence"] = v["turbulence"].scalar();
      check(effects::smoke_voxel(voxel) &&
                effects::smoke_turbulence(turbulence),
            "smoke parameters");
      check(r.material == "concrete_dust" || r.material == "wood_dust" ||
                r.material == "glass_dust",
            "smoke material");
    } else
      check(r.material == "concrete" || r.material == "wood" ||
                r.material == "glass",
            "debris material");
    in.records.push_back(std::move(r));
  });
}
} // namespace

Intent manifest(Value m) {
  check(m["vsim"].number() == 1 && m["physika"].number() == 2, "version");
  auto up = m["up"].str();
  check((up == "+Z" || up == "+Y") && m["units"].str() == "SI",
        "coordinate system");
  auto clock = m["clock"];
  std::vector<Span> spans;
  clock["spans"].each([&](Value v) {
    spans.push_back({v["ticks"].tick(), Rational(v["dt"].str())});
  });
  Intent in{up == "+Y" ? Up::Y : Up::Z,
            m["origin"].vec<std::array<double, 3>>(),
            Clock(Rational(clock["t0"].str()), std::move(spans))};
  if (m.has("gravity"))
    in.gravity = m["gravity"].vec<Vec3>();
  else
    in.gravity[up == "+Y" ? 1 : 2] = -9.81f;
  in.seed = decimal(m["seed"].str());
  in.substeps = m["rigid"]["substeps"].count();
  in.iterations = m["rigid"]["iterations"].count();
  check(in.substeps && in.iterations, "rigid settings");
  auto engine = m["engine"];
  engine["build"].str();
  engine["slang"].str();
  engine["kernels"].items([](string, Value h) { parse_hash(h.str()); });
  m["streams"].items([&](string key, Value v) {
    in.streams.names.emplace(stream_id(decimal(key)), v.str());
  });
  in.streams.assign({});
  m["imports"].each([&](Value v) {
    v["source"].str();
    v["remap"].items([&](string key, Value to) {
      stream_id(decimal(key));
      check(in.streams.names.count(stream_id(to.number())), "remapped stream");
    });
  });
  m["dense"].each([&](Value v) { in.dense.push_back(decimal(v.str())); });
  schemas(m, in);
  objects(m, in);
  m["prototypes"].each([&](Value v) {
    Prototype p{parse_hash(v["collision"].str()),
                {},
                v["com"].vec<Vec3>(),
                v["inertia"].vec<std::array<float, 9>>()};
    if (!v["mesh"].null())
      p.mesh = parse_hash(v["mesh"].str());
    in.prototypes.push_back(p);
  });
  return in;
}

std::vector<LineageSpan> lineage(Value l, const Streams &streams,
                                 int64_t tick) {
  std::vector<LineageSpan> out;
  size_t total = 0;
  l.items([&](const char *, Value a) { total += a.size(); });
  out.reserve(total);
  l.items([&](string s, Value a) {
    Stream key = stream_id(decimal(s));
    check(streams.names.count(key), "lineage stream");
    a.each([&](Value v) {
      LineageSpan b{decimal(v["first"].str()),   v["count"].count(),
                    Cause(v["cause"].number(6)), decimal(v["parent"].str()),
                    decimal(v["root"].str()),    v["tick"].tick()};
      check(stream(b.first) == key && b.tick == tick, "lineage");
      out.push_back(b);
    });
  });
  return out;
}

string resolved_manifest(string_view text, string_view build) {
  Json j(text);
  auto m = j.root();
  check(m["vsim"].number() == 1 && m["physika"].number() == 2, "version");
  // Only the build key changes. This document is private to the call, so
  // point its scalar at the supplied string while writing, without copying
  // every object and slot into a second mutable document.
  auto key = m["engine"]["build"];
  check(yyjson_is_str(key.p) && build.find(char(0)) == build.npos &&
            yyjson_set_strn(key.p, build.empty() ? "" : build.data(), build.size()),
        "engine build");
  size_t len = 0;
  std::unique_ptr<char, decltype(&free)> bytes(yyjson_write(j.doc.get(), 0, &len), free);
  check(bool(bytes), "UTF-8 manifest");
  return {bytes.get(), len};
}
} // namespace physika::core::vsim
