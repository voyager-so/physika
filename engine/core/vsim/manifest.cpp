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
// Pre-pyro fire inputs declared normalized fuel and the dimensional
// reaction rate. Upgrade only that exact pair on fire grids. Both load
// and the resolved output manifest must agree on the new field units.
void fire_units(Value m) {
  m["grids"].items([](string key, Value grid) {
    if (key.rfind("fire.", 0) != 0) return;
    yyjson_val *fuel = nullptr, *flame = nullptr;
    grid["fields"].each([&](Value f) {
      auto name = f["name"].str();
      if (name == "fuel" && f["unit"].str().empty()) fuel = f["unit"].p;
      if (name == "flame" && f["unit"].str() == "1/s") flame = f["unit"].p;
    });
    if (fuel && flame)
      check(yyjson_set_str(fuel, "kg/m^3") && yyjson_set_str(flame, ""), "fire units");
  });
}

void schemas(Value m, Intent &in) {
  fire_units(m);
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
    bool fire = r.kind == "fire";
    bool smoke = r.kind == "smoke" || fire;
    check((smoke || r.kind == "liquid" || r.kind == "debris") &&
              r.name.find_first_not_of(" \t\n\r") != string::npos &&
              seen.emplace(r.kind, r.name).second,
          "intent record");
    std::unordered_set<string> targets;
    v["targets"].each([&](Value k) {
      auto key = k.str();
      check(keys.count(key) && targets.insert(key).second, "intent target");
      r.targets.push_back(key);
    });
    if (r.kind=="liquid") {
      check(r.targets.size()==1 && v.size()==(v.has("boxes")?8u:16u)+v.has("whitewater")+v.has("transfer") && v["profile"].size()==2 &&
            (r.material=="water" || r.material=="mud" || r.material=="honey"), "liquid record");
      if (v.has("transfer")) {
        auto transfer=v["transfer"].str();
        check(transfer=="FLIP" || transfer=="APIC","liquid transfer");
        r.parameters["apic"]=transfer=="APIC";
      }
      if (v.has("whitewater")) {
        auto w=v["whitewater"];
        check(w.size()==8,"whitewater settings");
        auto range=[&](const char *key,float limit) {
          auto a=w[key].vec<std::array<float,2>>();
          check(a[0]>=0 && a[0]<=a[1] && a[1]<=limit,key);
          return a;
        };
        auto air=range("trappedair",1000), crest=range("wavecrest",1000);
        auto energy=range("energy",1000), life=range("lifetime",4000);
        auto sampling=w["sampling"].vec<std::array<float,2>>();
        float buoyancy=w["buoyancy"].scalar(), drag=w["drag"].scalar();
        for (float rate:sampling) check(rate>=0 && rate<=10000,"whitewater sampling");
        check(buoyancy>=0 && buoyancy<=100 && drag>=0 && drag<=100,"bubble forces");
        r.whitewater={uint32_t(w["types"].number(7)),air[0],air[1],crest[0],crest[1],
                      energy[0],energy[1],sampling[0],sampling[1],buoyancy,drag,life[0],life[1]};
      }
      for(auto key:{"density","viscosity"}) r.profile[key]=v["profile"][key].scalar();
      r.parameters["voxel"]=v["voxel"].scalar();
      if (!v.has("boxes")) for(auto key:{"x","y","z","sx","sy","sz","vx","vy","vz","inflow"})
        r.parameters[key]=v[key].scalar();
      check(effects::smoke_voxel(r.parameters["voxel"]) && r.profile["density"]>0 &&
            r.profile["viscosity"]>=0 && r.profile["viscosity"]<=1 &&
            (r.parameters["inflow"]==0 || r.parameters["inflow"]==1),"liquid parameters");
      auto &p=r.parameters;
      if (!v.has("boxes")) r.liquidBoxes.push_back({{p["x"],p["y"],p["z"]},{p["sx"],p["sy"],p["sz"]},
                               {p["vx"],p["vy"],p["vz"]},p["inflow"]?"INFLOW":"GEOMETRY"});
      if (v.has("boxes")) v["boxes"].each([&](Value box) {
        auto mode=box["behavior"].str();
        check(box.size()==4 && (mode=="GEOMETRY" || mode=="REFILL" || mode=="FLUX" || mode=="RESERVOIR" || mode=="OUTFLOW"),"liquid box");
        auto size=box["size"].vec<Vec3>();
        for (float x:size) check(x>0 && x<=100000,"liquid size");
        auto velocity=box["velocity"].vec<Vec3>();
        // Historical REFILL inferred reservoir intent from zero speed.
        // Explicit FLUX has a continuous zero-discharge limit.
        if (mode=="REFILL" && velocity==Vec3{}) mode="RESERVOIR";
        if (mode=="FLUX") mode="REFILL";
        check(mode!="RESERVOIR" || velocity==Vec3{},"reservoir velocity");
        r.liquidBoxes.push_back({box["center"].vec<Vec3>(),size,velocity,mode});
      });
      if (v.has("boxes")) {
        check(!r.liquidBoxes.empty(),"empty liquid sources");
        auto bounds=v["bounds"];
        check(bounds.size()==2,"liquid bounds");
        std::array<Vec3,2> limits;
        size_t i=0;
        bounds.each([&](Value b){ limits[i++]=b.vec<Vec3>(); });
        auto &[lo,hi]=limits;
        for (int a=0;a<3;++a) check(lo[a]<hi[a],"liquid bounds");
        r.liquidBounds=std::array<Vec3,2>{lo,hi};
      }
      in.records.push_back(std::move(r));
      return;
    }
    if (v.has("solver")) {
      check(!fire && smoke && v["solver"].str() == "smoke", "intent solver");
    }
    size_t expected = (fire ? 13 : smoke ? 8 : 6) + v.has("solver");
    if (smoke) {
      auto option = [&](const char* key, bool (*valid)(float)) {
        if (!v.has(key)) return;
        ++expected;
        auto value = v[key].scalar();
        check(valid(value), key);
        r.parameters[key] = value;
      };
      option("swirl_size", effects::smoke_swirl_size);
      option("disturbance", effects::smoke_disturbance);
      option("sharpening", effects::smoke_sharpening);
      if (v.has("flame_range"))
        option("vorticity", [](float rate) { return rate >= 0; });
      else
        option("vorticity", effects::smoke_vorticity);
      if (fire) {
        option("ignition", effects::fire_ignition);
        option("blast_strength", effects::fire_blast_strength);
        option("blast_speed", effects::fire_blast_speed);
        check(r.material == "explosion" || !r.parameters.count("blast_strength") ||
              r.parameters.at("blast_strength") == 0, "blast material");
        option("heat_rate",effects::fire_heat_rate);
        option("heat_rate_k_s",effects::fire_heat_rate_k_s);
        check(!(r.parameters.count("heat_rate") && r.parameters.count("heat_rate_k_s")) &&
              (!v.has("flows") || (!v.has("heat_rate") && !v.has("heat_rate_k_s"))), "point heat rate");
        option("premixed", effects::fire_premixed);
        option("shredding", effects::fire_shredding);
      }
    }
    check(!r.targets.empty() && v.size() == expected + 4*v.has("flows") + (v.has("flows") && v.has("flame_range")) + (v.has("flows") && v.has("soot_color")), "intent keys");
    if (v.has("flows")) {
      if (v.has("flame_range")) {
        auto range = v["flame_range"].vec<std::array<float,2>>();
        check(range[0] > 0 && range[1] > 0, "flame temperatures");
        r.parameters["flame_low"] = 100 * range[0];
      }
      check(fire && v["flows"].size() && v["amount"].scalar()==0, "mesh flow record");
      r.closed = uint32_t(v["closed"].number(63));
      r.buoyancy = v["buoyancy"].scalar();
      r.heatLift = v["heat_lift"].scalar();
      std::map<string, Id> pieces;
      for (auto &o : in.objects) if (targets.count(o.key)) pieces.emplace(o.key,o.piece);
      auto rgb=[](Value value) {
        auto tint=value.vec<std::array<float,3>>();
        for (float x:tint) check(x>=0 && x<=1,"smoke color");
        return tint;
      };
      if (v.has("soot_color")) r.sootColor=rgb(v["soot_color"]);
      v["flows"].each([&](Value f) {
        auto key=f["target"].str();
        check(f.size()==8+f.has("color")+2*f.has("particles")+f.has("mask")+f.has("heat_rate")+f.has("heat_rate_k_s") && pieces.count(key) && pieces.at(key), "mesh flow target");
        auto sample=f["sample"].vec<std::array<float,16>>();
        MeshFlow m{pieces.at(key),f["thickness"].scalar(),f["volume"].scalar(),
                   f["inherit"].scalar(),f["normal"].scalar(),sample,uint32_t(f["absolute"].number(1)),
                   uint32_t(f["velocity"].number(1))};
        if (f.has("color")) {
          check(r.sootColor.has_value(),"missing smoke color field");
          m.color=rgb(f["color"]);
        }
        check(m.thickness>=0 && m.volume>=0 && m.volume<=1 && sample[7]>=0 &&
              sample[8]>=sample[7] && sample[9]>=0 && sample[10]>=0 && sample[11]>=0 &&
              sample[12]>=0 && sample[13]>=0 && sample[13]<=1 &&
              (sample[14]==0 || sample[14]==1 || sample[14]==2), "mesh flow values");
        if (f.has("heat_rate") || f.has("heat_rate_k_s")) {
          check(sample[14]==0 && !(f.has("heat_rate") && f.has("heat_rate_k_s")), "continuous heat source");
          if (f.has("heat_rate")) m.heatRate=f["heat_rate"].scalar();
          else m.heatRateKs=f["heat_rate_k_s"].scalar();
          check(effects::fire_heat_rate(m.heatRate) && effects::fire_heat_rate_k_s(m.heatRateKs),"heat rate");
        }
        if (f.has("mask")) {
          check(!f.has("particles"),"mesh mask");
          f["mask"].each([&](Value weight) {
            float x=weight.scalar();
            check(x>=0 && x<=1,"mesh mask weight");
            m.mask.push_back(x);
          });
          check(!m.mask.empty() && m.mask.size()%3==0 && m.mask.size()<=UINT32_MAX/4,"triangle mask");
        }
        if (f.has("particles")) {
          m.tick = f["tick"].count();
          check(m.tick>0,"particle frame");
          f["particles"].each([&](Value particle) {
            auto a=particle.vec<std::array<float,8>>();
            check(a[3]>0 && a[7]>0,"particle radius and weight");
            m.particles.push_back(a);
          });
        }
        r.flows.push_back(std::move(m));
      });
    }
    auto profile = v["profile"];
    auto fields =
        fire ? std::vector<string>{"area", "fall", "life", "speed", "burn", "heat", "cooling", "soot"} :
        smoke
            ? std::vector<string>{"area", "fall", "life"}
            : std::vector<string>{"length", "width",       "thickness", "count",
                                  "launch", "restitution", "friction"};
    if (v.has("flows"))
      fields.insert(fields.end(), {"decay", "fade", "burn_limit", "flame_curl"});
    if (smoke && profile.has("drag")) fields.push_back("drag");
    check(profile.size() == fields.size(), "profile keys");
    for (auto &s : fields)
      r.profile[s] = profile[s.c_str()].scalar();
    auto amount = r.parameters["amount"] = v["amount"].scalar();
    check(effects::debris_amount(amount), "amount");
    if (smoke) {
      auto voxel = r.parameters["voxel"] = v["voxel"].scalar();
      auto turbulence = r.parameters["turbulence"] = v["turbulence"].scalar();
      check((fire ? effects::fire_voxel(voxel) : effects::smoke_voxel(voxel)) &&
                effects::smoke_turbulence(turbulence),
            "smoke parameters");
      if (fire) {
        for (auto key : {"start", "duration", "wind_x", "wind_y", "wind_z"})
          r.parameters[key] = v[key].scalar();
        check(effects::fire_start(r.parameters["start"]) && effects::fire_duration(r.parameters["duration"]) &&
              effects::fire_wind_x(r.parameters["wind_x"]) && effects::fire_wind_y(r.parameters["wind_y"]) &&
              effects::fire_wind_z(r.parameters["wind_z"]), "fire parameters");
        check(r.material == "wood" || r.material == "gasoline" ||
              r.material == "campfire" || r.material == "torch" || r.material == "house_fire" ||
              r.material == "explosion" || r.material == "candle", "fire material");
      } else check(r.material == "concrete_dust" || r.material == "wood_dust" ||
                r.material == "glass_dust" || r.material == "debris_dust" ||
                r.material == "steam" || r.material == "demolition_dust",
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
  auto mix = [&](const char *name, bool friction) {
    auto rigid = m["rigid"];
    if (!rigid.has(name)) return Mix::product;
    auto value = rigid[name].str();
    if (value == "product") return Mix::product;
    if (value == "min") return Mix::minimum;
    if (value == "max") return Mix::maximum;
    if (friction && value == "geometric_mean") return Mix::geometric_mean;
    if (!friction && value == "average") return Mix::average;
    throw Error("rigid.invalid", "Unknown contact rule",
                friction ? "Use product, min, max or geometric_mean." : "Use product, min, max or average.",
                string("rigid.") + name);
  };
  in.contact = {mix("friction_combine", true), mix("restitution_combine", false)};
  auto engine = m["engine"];
  if (m.has("forces")) m["forces"].each([&](Value v) {
    check(v.size() == 5, "force declaration");
    auto &f = in.programs.emplace_back();
    f.force = v["force"].str();
    f.torque = v["torque"].str();
    v["targets"].each([&](Value id) { f.targets.push_back(decimal(id.str())); });
    v["bodies"].items([&](string name, Value id) { f.bodies.emplace(name,decimal(id.str())); });
    v["inputs"].items([&](string name, Value value) {
      auto &data = f.inputs[name];
      if (yyjson_is_arr(value.p)) {
        check(value.size() == 3, "force vector");
        value.each([&](Value x){ data.push_back(x.scalar()); });
      } else data.push_back(value.scalar());
    });
  });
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
  fire_units(m);
  // This document is private to the call, so
  // point its scalar at the supplied string while writing, without copying
  // every object and slot into a second mutable document.
  auto key = m["engine"]["build"];
  check(yyjson_is_str(key.p) && build.find(char(0)) == build.npos &&
            yyjson_set_strn(key.p, build.empty() ? "" : build.data(), build.size()),
        "engine build");
  // Native fire publishes a derived fog field. Include it in the take's
  // schema even when the scene predates front reconstruction. Resume reads
  // this same manifest, so a second resolution must be idempotent.
  std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)> output(nullptr, yyjson_mut_doc_free);
  // Native open boundaries and imported domains both use a clip box.
  std::set<string> native;
  size_t fireIndex = 0;
  m["intent"].each([&](Value record) {
    if (record["kind"].str() != "fire") return;
    auto name = "fire." + std::to_string(fireIndex++);
    if (!record.has("flows")) native.insert(name);
  });
  m["grids"].items([&](string name, Value grid) {
    if (!native.count(name)) return;
    yyjson_val *flame = nullptr;
    bool front = false;
    grid["fields"].each([&](Value f) {
      if (f["name"].str() == "flame") flame = f.p;
      if (f["name"].str() == "front") front = true;
    });
    if (!flame || front) return;
    if (!output) output.reset(yyjson_doc_mut_copy(j.doc.get(), nullptr));
    check(bool(output), "fire manifest");
    auto grids = yyjson_mut_obj_get(yyjson_mut_doc_get_root(output.get()), "grids");
    auto fields = yyjson_mut_obj_get(yyjson_mut_obj_get(grids, name.c_str()), "fields");
    auto field = yyjson_val_mut_copy(output.get(), flame);
    check(yyjson_mut_set_str(yyjson_mut_obj_get(field, "name"), "front") &&
          yyjson_mut_arr_append(fields, field), "fire front");
  });
  size_t len = 0;
  std::unique_ptr<char, decltype(&free)> bytes(output ? yyjson_mut_write(output.get(), 0, &len)
                                                     : yyjson_write(j.doc.get(), 0, &len), free);
  check(bool(bytes), "UTF-8 manifest");
  return {bytes.get(), len};
}
} // namespace physika::core::vsim
