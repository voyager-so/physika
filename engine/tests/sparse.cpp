// SPDX-License-Identifier: MIT OR Apache-2.0
#include "core/sparse.h"
#include "sparse_check.h"
#include <cstring>
#include <iostream>
#include <random>

using namespace physika;
using namespace physika::gpu;
using namespace physika::core;

void check(Device &device, std::vector<Key> keys, uint32_t capacity) {
  auto limits = device.limits();
  limits.groups[0] = 2; // exercise split dispatches
  uint32_t count = uint32_t(keys.size());
  uint32_t bound = count ? count + 3 : 0;
  auto service = sparse({"test", .25f, {}, capacity}, bound, limits);
  service->warm(device);
  Views views;
  Chunks chunks;
  std::vector<std::unique_ptr<Buffer>> buffers;
  auto allocate = [&](uint64_t bytes, Memory m = Memory::device) -> Buffer & {
    return *buffers.emplace_back(device.allocate({bytes,m}));
  };
  uint64_t uploaded = 0;
  auto upload = [&](const View &v, ByteView bytes) {
    uploaded += bytes.size;
    auto &b = allocate(bytes.size, Memory::upload);
    std::memcpy(b.mapped(), bytes.data, bytes.size);
    chunks.push_back({"upload", 1, {Copy{b.view(),v.pages.at(0)},Barrier{}}});
  };
  auto input = [&](const void *data, uint32_t n, uint32_t stride) {
    View v{{}, n, stride, n};
    if (n) {
      v.pages.push_back(allocate(n*stride).view());
      upload(v, {data,n*stride});
    }
    return v;
  };
  auto read = [&](Page p) {
    auto &b = allocate(p.bytes, Memory::readback);
    chunks.push_back({"read", 1, {Barrier{},Copy{p,b.view()}}});
    return b.mapped();
  };
  for (auto &a : service->plan()) {
    View v{{},a.capacity,a.stride,layout(a,limits,0).per_page};
    if (a.capacity) v.pages.push_back(allocate(a.capacity*a.stride).view());
    views.emplace(a.name, v);
  }
  auto d = service->bind(views).directory;
  auto required = allocate(4).view();
  Step step{views,views,chunks,upload};
  keys.resize(bound);
  Candidates in{input(keys.data(), bound, 12),input(&count,1,4).pages[0]};
  keys.resize(count);
  uploaded = 0;
  service->rebuild(step, in, d, required);
  if (uploaded != service->uploads()) throw std::runtime_error("staging budget mismatch");
  auto need = read(required), size = read(d.size);
  auto lookup = read(d.lookup.pages[0]);
  std::sort(keys.begin(), keys.end(), [](Key a, Key b) {
    return std::lexicographical_compare(a.rbegin(),a.rend(),b.rbegin(),b.rend());
  });
  keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
  uint32_t unique = uint32_t(keys.size());
  uint32_t active = unique > capacity ? 0 : unique;
  Grid reference({"test",.25f,{},active});
  reference.resize(active);
  if (active) std::memcpy(reference.keys.data(0),keys.data(),12*active);
  reference.rebuild();
  struct Comparison { const char *name; const void *actual, *expected; size_t bytes; };
  uint32_t dims[] = {active,reference.lookup.count()-1};
  std::vector<Comparison> comparisons{
    {"required",need,&unique,4}, {"size",size,dims,8},
    {"lookup",lookup,reference.lookup.data(0),8*reference.lookup.count()}};
  if (active) {
    comparisons.push_back({"keys",read(d.keys.pages[0]),keys.data(),12*active});
    comparisons.push_back({"nbrs0",read(d.nbrs0.pages[0]),reference.neighbours.data(0),12*active});
    comparisons.push_back({"nbrs1",read(d.nbrs1.pages[0]),reference.neighbours.data(1),12*active});
  }
  std::vector<uint32_t> expected;
  if (capacity) {
    std::vector<Key> queries;
    for (int i = 0; i < 512; ++i) {
      Key v{(i%8)-8, (i/8)%8+8, (i/64)%8};
      queries.push_back(v);
      queries.push_back(v);
    }
    queries.insert(queries.end(), {{8,-8,0},{-9,-1,0},{0,0,0},{INT32_MIN,0,0},{INT32_MAX,0,0}});
    for (uint32_t i = 0; i < queries.size(); ++i) {
      auto [x,y,z] = queries[i];
      auto row = reference.tile_row({tile_origin(x),tile_origin(y),tile_origin(z)});
      auto local = cell(x,y,z);
      expected.insert(expected.end(),{row,local});
      for (uint32_t a = 0; a < 3; ++a) {
        auto face = positive_face(row,a,local,i%2 ? absent : 17);
        expected.insert(expected.end(),face.begin(),face.end());
      }
    }
    uint32_t n = uint32_t(queries.size());
    auto q = input(queries.data(), n, 12);
    auto result = allocate(n*32).view();
    Dispatch probe{"sparse_check",{n,1,1},{d.keys.pages[0],d.lookup.pages[0],d.size,q.pages[0],result}};
    chunks.push_back({"probe",n,{probe,Barrier{}}});
    comparisons.push_back({"probe",read(result),expected.data(),expected.size()*4});
  }
  auto receipt = device.executor().run(chunks,device.completed(),0,{});
  device.wait(receipt.signal);
  device.executor().collect();
  for (auto c : comparisons)
    if (std::memcmp(c.actual,c.expected,c.bytes))
      throw std::runtime_error(std::string(c.name)+" mismatch at capacity "+std::to_string(capacity));
}

int main() try {
  auto device = gpu::open();
  std::cout << device->limits().device << std::endl;
  device->warm({"sparse_check",embedded::sparse_check,{1,1,1},5});
  check(*device,{},0);
  check(*device,{},4);
  check(*device,{{0,0,0}},1);
  std::vector<Key> keys{{INT32_MIN,0,0},{INT32_MAX-7,0,0},{8,-8,0},{-8,8,0}};
  for (int z = -2; z <= 2; ++z)
    for (int y = -4; y <= 4; ++y)
      for (int x = -4; x <= 4; ++x) keys.push_back({8*x,8*y,8*z});
  std::mt19937 rng(17);
  for (auto capacity : {0,406,407,512}) {
    std::shuffle(keys.begin(),keys.end(),rng);
    check(*device,keys,capacity);
  }
} catch (const Error &e) {
  std::cerr << e.code << " " << e.what() << " " << e.path << std::endl;
  return e.code == "gpu.absent" ? 77 : 1;
}
