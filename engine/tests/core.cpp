// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/intent.h"
#include "core/philox.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>

using namespace physika::core;
#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error(#__VA_ARGS__); } while (0)
template<class F> void refuses(F f) {
  try { f(); } catch (const Error &e) {
    CHECK(!e.code.empty() && !e.fix.empty());
    return;
  }
  throw std::runtime_error("Expected refusal");
}

void storage() {
  Table t({"pieces", {column("P", BOTH), column("id", PUBLISHED)}, 2});
  t.resize(2);
  auto p = t.get<float>("P", 3);
  CHECK(!(uintptr_t(p) % 64) && !(uintptr_t(t.data(1)) % 64));
  p[5] = -7;
  refuses([&]{ t.resize(3); });
  CHECK(t.count() == 2);
  t.reserve(4);
  CHECK(t.get<float>("P", 3)[5] == -7);
  refuses([&]{ t.get<float>("P"); });
  refuses([&]{ t.get<int32_t>("P",3); });
  refuses([&]{ t.index("missing"); });
  refuses([]{ Table({"x", {column("v", STATE),column("v", BOTH)}}); });
  refuses([]{ ColumnDecl{"x", Type::u64, 9}.stride(); });
  refuses([]{ ColumnDecl{"x", Type::u64, 1, 4}.stride(); });
  CHECK(column("C", STATE).stride() == 36);

  Grid g({"dust", .1f, {{column("density", PUBLISHED), FieldClass::fog}}});
  CHECK(g.tile_row({}) == absent);
  refuses([&]{ g.reserve(UINT32_MAX/512+1); });
  g.reserve(6);
  g.resize(6);
  int32_t keys[] = {INT32_MIN,0,0, -8,0,0, 0,0,0, 128,0,0, INT32_MAX-7,0,0, 0,8,0};
  auto k = g.keys.get<int32_t>("keys",3);
  std::copy_n(keys,18,k);
  g.rebuild();
  CHECK(g.values.count() == 3072 && g.lookup.count() == 16);
  CHECK(g.tile_row({128,0,0}) == 3 && g.tile_row({256,0,0}) == absent);
  auto a = g.neighbours.get<uint32_t>("nbrs0",3);
  auto b = g.neighbours.get<uint32_t>("nbrs1",3);
  CHECK(a[0] == absent && a[13] == absent && a[4] == 2 && a[6] == 1 && b[6] == 5);
  k[3] = -7;
  refuses([&]{ g.rebuild(); });
  k[3] = 0;
  refuses([&]{ g.rebuild(); });
}

void frames() {
  Frame f{Up::Z, Up::Y}, inv{Up::Y, Up::Z};
  CHECK(f.vector({1,2,3}) == Vec3{1,3,-2});
  CHECK(f.scale({1,2,3}) == Vec3{1,3,2});
  CHECK(f.voxel({-8,9,4}) == Key{-8,4,-9});
  refuses([&]{ f.voxel({0,INT32_MIN,0}); });
  CHECK(f.limits({1,2,3},{4,5,6})[0] == Vec3{1,3,-5});
  Quat q{0,-0.f,1,0}, r = inv.rotation(f.rotation(q));
  CHECK(!std::memcmp(q.data(),r.data(),16));
  std::array<float,9> a{1,2,3,4,5,6,7,8,9};
  CHECK(f.tensor(a) == std::array<float,9>{1,3,-2,7,9,-8,-4,-6,5});
  CHECK(inv.tensor(f.tensor(a)) == a);
}

void assets() {
  CHECK(hex(hash({nullptr,0})) == "99aa06d3014798d86001c324468d497f");
  refuses([]{ parse_hash("99AA06d3014798d86001c324468d497f"); });
  Assets a;
  Shape box{"BOX",2,{1,2,3}};
  auto h = a.insert(encode_shape(box));
  CHECK(parse_hash(hex(h)) == h && a.insert(encode_shape(box)) == h && a.all().size() == 1);
  CHECK(decode_shape(a.at(h)).data == box.data);
  Shape compound{"COMPOUND"};
  compound.children.push_back({h,{1,2,3},{0,0,0,1},{1,1,1},.02f});
  auto b = encode_shape(compound);
  CHECK(b.size() == 100 && encode_shape(decode_shape({b.data(),b.size()})) == b);
  refuses([&]{ decode_shape({b.data(),99}); });
  b[12] = std::byte{255};
  refuses([&]{ decode_shape({b.data(),100}); });
  refuses([]{ encode_shape(Shape{"CONVEX_HULL"}); });
  refuses([]{ encode_shape(Shape{"SPHERE",2,{0}}); });
  box.data.clear();
  refuses([&]{ encode_shape(box); });
}

void time_tests() {
  for (auto s : {"", "-0", "01", "+1", "0/2", "1/1", "2/4", "1/-2", "1/2/3", "1/0",
                 "170141183460469231731687303715884105728"})
    refuses([&]{ (void)Rational(s); });
  Clock offset(Rational("1000000000"),{{11,Rational("1/10")}});
  CHECK(offset.at(10).boundary(offset.start(),1,1)==1.f);
  CHECK(offset.at(3).boundary(offset.start(),1,1)==.3);
  Clock fractional(Rational("0"),{{3,Rational("1001/24000")}});
  CHECK(fractional.at(3).boundary(fractional.start(),4,7)==.10725);
  Clock shortTicks(Rational("0"),{{1,Rational("1")},{3,Rational("1/33554432")}});
  CHECK(shortTicks.at(2).boundary(shortTicks.start(),1,1)>1);
  CHECK(offset.at(7).boundary(offset.start(),1,1)>.7f);
  Clock negative(Rational("-3"),{{5,Rational("1")}});
  CHECK(negative.at(1).boundary(negative.start(),1,1)==1.f);
  CHECK(negative.at(5).boundary(negative.start(),0,1)==4.f);
  Rational dt("1001/24000");
  Clock c(Rational("-1/2"), {{1,dt},{2,dt},{4,{}},{1,Rational("1")}});
  CHECK(c.last() == 8 && c.spans().size() == 3);
  CHECK(c.at(0).dt.str() == "0" && c.at(2).time.str() == "-4999/12000");
  CHECK(c.at(7).dt.str() == "0" && c.at(8).time.str() == "5001/8000");
  CHECK(Rational("14709199/16515583").seconds(57) == 0x1.00000ap-6f);
  CHECK(dt.seconds(10) == 0.00417083315551281f);
  CHECK(Rational("16777217/16777216").seconds() == 1);
  CHECK(Rational("16777219/16777216").seconds() == 0x1.000004p0f);
  CHECK(Rational("1/85070591730234615865843651857942052864").seconds(1<<23) ==
        std::numeric_limits<float>::denorm_min());
  CHECK(Rational("-170141183460469231731687303715884105728").seconds() == -0x1p127f);
  refuses([]{ Clock(Rational("1/85070591730234615865843651857942052865"),
                      {{3,Rational("1/3")}}); });
  refuses([]{ Clock(Rational("170141183460469231731687303715884105727/2"),
                      {{3,Rational("1/2")}}); });
  Clock edge(Rational("170141183460469231731687303715884105725/2"), {{3,Rational("1/2")}});
  CHECK(edge.at(3).time.str() == "85070591730234615865843651857942052864");
  refuses([&]{ c.at(9); });
  refuses([&]{ dt.seconds(0); });
  refuses([]{ Clock({},{{INT64_MAX,{}},{1,{}}}); });
  refuses([]{ Clock({},{{1,Rational("-1")}}); });
  refuses([]{ Clock(Rational("170141183460469231731687303715884105727"),{{1,Rational("1")}}); });
}

void identity() {
  Streams d;
  StreamName a{"rigid","a:/%","pieces"}, b{"rigid","b","pieces"};
  d.assign({b,a});
  CHECK(d.names.at(1) == "rigid:a%3A%2F%25/pieces" && d.find(b) == 2);
  auto remap = d.adopt({{1,"x:y/z"},{3,"x:y/a"},{7,"rigid:b/pieces"}});
  CHECK(remap.at(1) == 4 && remap.at(3) == 3 && remap.at(7) == 2);
  d.assign({{"dust","a","dust"},a});
  CHECK(d.find(a) == 1 && d.names.at(5) == "dust:a/dust");
  refuses([&]{ d.assign({b,b}); });
  refuses([&]{ d.adopt({{0,"x:y/z"}}); });
  refuses([]{ make_id(0,0); });
  refuses([]{ make_id(1,sequence_limit); });
  CHECK(make_id(65535,sequence_limit-1) == UINT64_MAX);
  Ledger l;
  Id root = make_id(1,0);
  auto born = l.plan(0,{{1,1,Cause::authored,0,0},{1,0,Cause::fracture,root,root}});
  CHECK(l.next(1) == 0 && born.size() == 1);
  l.commit(born);
  l.commit(l.plan(1,{{1,2,Cause::fracture,root,root}}));
  auto batch = l.plan(2,{{2,10000,Cause::fracture,root+2,root},{2,2,Cause::split,root+1,root}});
  l.commit(batch);
  CHECK(l.lookup(make_id(2,9999)).parent == root+2 && l.lookup(make_id(2,10000)).root == root);
  l.rewind(1);
  CHECK(l.next(2) == 0 && l.next(1) == 3);
  refuses([&]{ l.lookup(make_id(2,0)); });
  batch[1].first++;
  refuses([&]{ l.commit(batch); });
  CHECK(l.next(2) == 0);
  refuses([&]{ l.commit(l.plan(2,{{1,1,Cause::fracture,root+4,root},
                                  {1,1,Cause::fracture,root+3,root}})); });
  CHECK(l.next(1) == 3);
  // Reach the last 48-bit sequence without materializing the particles.
  std::vector<Birth> full(65536, {65535,UINT32_MAX,Cause::split,root,root});
  full.push_back({65535,65536,Cause::split,root,root});
  l.commit(l.plan(2,full));
  CHECK(l.next(65535) == sequence_limit && l.lookup(UINT64_MAX).root == root);
  refuses([&]{ l.plan(3,{{65535,1,Cause::split,root,root}}); });
  l.rewind(1);
  CHECK(l.next(65535) == 0);
}

int main() {
  Draws zero(0, 0, 0, 0, 0);
  for (auto w : {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u})
    CHECK(zero.word() == w);
  storage();
  frames();
  assets();
  time_tests();
  identity();
  std::cout << "PASS core\n";
}
