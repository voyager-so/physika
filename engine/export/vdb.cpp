// SPDX-License-Identifier: MIT OR Apache-2.0
#include "vdb.h"
#include "solvers/smoke/module.h"
#include "lz4.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <tuple>

namespace physika::vdb {
namespace {
// VDB 224, little endian, standard Tree4 (5,4,3). Each internal node
// has only children and inactive background. Active-mask coding therefore
// stores no internal values. Leaves repeat their mask in the buffer section.
struct Bytes : std::vector<char> {
  template <class T> void put(T v) {
    auto n = size();
    resize(n + sizeof v);
    std::memcpy(data() + n, &v, sizeof v);
  }
  void str(const std::string &s) {
    put(uint32_t(s.size()));
    insert(end(), s.begin(), s.end());
  }
  void meta(const char *key, const std::string &value) {
    str(key);
    str("string");
    str(value);
  }
};

uint16_t half(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  auto sign = (u >> 16) & 0x8000;
  u &= 0x7fffffff;
  if (u >= 0x7f800000)
    throw std::runtime_error("Nonfinite VDB value");
  if (u >= 0x477fe000)
    return sign | 0x7bff;
  // Adding 0.5 rounds subnormals at the half mantissa spacing (2^-24).
  if (u < 0x38800000) {
    float y = std::abs(x) + .5f;
    std::memcpy(&u, &y, 4);
    return sign | (u - 0x3f000000);
  }
  return sign | ((u - 0x38000000 + 4095 + ((u >> 13) & 1)) >> 13);
}

struct Tile {
  Key root;
  unsigned upper, lower;
  size_t row;
  auto order() const { return std::tie(root, upper, lower); }
};
struct Leaf {
  std::array<uint64_t, 8> mask{};
};
template <unsigned lanes>
void encode(Bytes &block, Leaf &leaf, const Field &f, size_t row) {
  uint16_t values[1536];
  unsigned n = 0;
  const auto background = half(f.background());
  const bool flame = f.name == "flame";
  auto src = f.values.data() + row * 512 * lanes;
  for (unsigned i = 0; i < 512; ++i) {
    unsigned j = (i >> 6) | (i & 56) | ((i & 7) << 6);
    unsigned start = n, active = 0;
    for (unsigned c = 0; c < lanes; ++c) {
      // The render mask is bounded even when a combustion source burns
      // faster than one unit per second. Keep the simulation field intact.
      auto x = src[j * lanes + c];
      if (flame && std::isfinite(x))
        x = std::clamp(x, 0.f, 1.f);
      auto h = half(x);
      values[n++] = h;
      active |= background ? h != background : (h & 32767) != 0;
    }
    if (active)
      leaf.mask[i >> 6] |= uint64_t(1) << (i & 63);
    else
      n = start;
  }
  block.put(leaf.mask);
  block.put(uint8_t(0)); // inactive = background
  unsigned bytes = 2 * n;
  if (!bytes)
    return;
  // Blosc v1, one unsplit LZ4 block, no shuffle. As in VDB, use
  // a negative size and raw values when the block would grow.
  char buf[3072];
  auto raw = reinterpret_cast<const char *>(values);
  int size = bytes > 24 ? LZ4_compress_default(raw, buf, bytes, bytes - 24) : 0;
  if (size) {
    block.put(int64_t(size + 24));
    block.put(std::array<uint8_t, 4>{2, 1, 0x30, 2});
    block.put(bytes);
    block.put(bytes);
    block.put(uint32_t(size + 24));
    block.put(20u);
    block.put(uint32_t(size));
    block.insert(block.end(), buf, buf + size);
  } else {
    block.put(-int64_t(bytes));
    block.insert(block.end(), raw, raw + bytes);
  }
}

struct Tree {
  std::vector<Tile> tiles;
  std::vector<Leaf> leaves;
  uint32_t roots = 0;
  explicit Tree(const std::vector<Key> &keys) {
    for (auto k : keys) {
      auto index = [&](int shift, unsigned mask, int bits) {
        auto part = [&](int i) { return (unsigned(k[i]) >> shift) & mask; };
        return (part(0) << (2 * bits)) | (part(1) << bits) | part(2);
      };
      if ((k[0] | k[1] | k[2]) & 7)
        throw std::runtime_error("Unaligned VDB key");
      tiles.push_back({{k[0] & ~4095, k[1] & ~4095, k[2] & ~4095},
                       index(7, 31, 5),
                       index(3, 15, 4),
                       tiles.size()});
    }
    std::sort(tiles.begin(), tiles.end(),
              [](auto &a, auto &b) { return a.order() < b.order(); });
    for (size_t i = 0; i < tiles.size(); ++i) {
      if (!i || tiles[i].root != tiles[i - 1].root)
        ++roots;
      else if (tiles[i].order() == tiles[i - 1].order())
        throw std::runtime_error("Duplicate VDB key");
    }
  }

  void node(Bytes &b, size_t begin, size_t end, bool upper) {
    auto mask = b.size();
    b.resize(mask + (upper ? 8192 : 1024));
    for (size_t i = begin; i < end; ++i) {
      unsigned bit = upper ? tiles[i].upper : tiles[i].lower;
      b[mask + bit / 8] |= char(1u << (bit % 8));
    }
    b.put(uint8_t(0));
    for (size_t i = begin; i < end;) {
      if (!upper)
        b.put(leaves[i].mask);
      size_t j = i + 1;
      if (upper) {
        while (j < end && tiles[j].upper == tiles[i].upper)
          ++j;
        node(b, i, j, false);
      }
      i = j;
    }
  }

  void grid(std::ofstream &out, const Field &f, double h, unsigned threads,
            uint64_t limit) {
    if ((f.lanes != 1 && f.lanes != 3) ||
        f.values.size() != tiles.size() * 512 * f.lanes)
      throw std::runtime_error("Invalid VDB dimensions");
    leaves.clear();
    leaves.resize(tiles.size());
    constexpr size_t chunk = 32;
    std::vector<Bytes> blocks((tiles.size() + chunk - 1) / chunk);
    std::atomic<size_t> next{0};
    auto worker = [&] {
      for (;;) {
        auto index = next.fetch_add(1);
        if (index >= blocks.size())
          break;
        auto &block = blocks[index];
        block.reserve(chunk * (73 + 1024 * f.lanes));
        auto append = f.lanes == 1 ? encode<1> : encode<3>;
        for (size_t i = index * chunk;
             i < std::min((index + 1) * chunk, tiles.size()); ++i)
          append(block, leaves[i], f, tiles[i].row);
      }
    };
    std::vector<std::future<void>> jobs;
    for (unsigned i = 1; i < threads && i < blocks.size(); ++i)
      jobs.push_back(std::async(std::launch::async, worker));
    worker();
    for (auto &job : jobs)
      job.get();

    Bytes b;
    b.str(f.name);
    b.str(f.lanes == 1 ? "Tree_float_5_4_3_HalfFloat"
                       : "Tree_vec3s_5_4_3_HalfFloat");
    b.str("");
    auto pos = b.size();
    b.resize(pos + 24);
    int64_t base = out.tellp();
    int64_t offsets[3]{base + int64_t(b.size())};
    b.put(6u); // BLOSC + ACTIVE_MASK
    b.put(3u);
    b.meta("name", f.name);
    b.meta("class", f.lanes == 1 ? "fog volume" : "unknown");
    b.str("is_saved_as_half_float");
    b.str("bool");
    b.put(1u);
    b.put(uint8_t(1));
    b.str("UniformScaleMap");
    for (double scale : {h, h, 1 / h, 1 / (h * h), .5 / h})
      b.put(std::array<double, 3>{scale, scale, scale});
    b.put(1u);
    for (unsigned i = 0; i < f.lanes; ++i)
      b.put(f.background());
    b.put(0u);
    b.put(roots);
    for (size_t i = 0; i < tiles.size();) {
      size_t j = i + 1;
      while (j < tiles.size() && tiles[j].root == tiles[i].root)
        ++j;
      b.put(tiles[i].root);
      node(b, i, j, true);
      i = j;
    }
    offsets[1] = base + int64_t(b.size());
    offsets[2] = offsets[1];
    for (auto &block : blocks)
      offsets[2] += block.size();
    if (uint64_t(offsets[2]) > limit)
      throw BudgetExceeded{};
    std::memcpy(b.data() + pos, offsets, 24);
    out.write(b.data(), b.size());
    for (auto &block : blocks)
      out.write(block.data(), block.size());
  }
};
} // namespace

void Domain::map(std::vector<Field> &fields) const {
  Field *temp = nullptr, *mask = nullptr, *fuel = nullptr;
  for (auto &field : fields) {
    if (field.name == "temperature") temp = &field;
    if (field.name == "fuel") fuel = &field;
    if (field.name == "flame") mask = &field;
  }
  if (!temp || !mask || !fuel || fuel->values.size() != mask->values.size() || temp->values.size() != mask->values.size())
    throw std::runtime_error("Missing domain fields");
  // Reuse the private fuel snapshot for the public Blender heat grid.
  fuel->name = "heat";
  temp->ambient = 0;
  // Smoke and ignition both use 100 K per authored unit. Blender's
  // heat grid stores half that contrast, including in mixed domains.
  for (size_t i = 0; i < temp->values.size(); ++i) {
    auto &k = temp->values[i];
    auto &f = mask->values[i];
    // Match Blender RNA temperature_grid. Heat remains independent of
    // the playback cutoff, including in a completely spent plume.
    fuel->values[i] = (k - 293.f) / 200.f;
    k = f > .01f ? low + f * (high - low) : 0.f;
  }
}

void write(const std::filesystem::path &path, double pitch,
           const std::vector<Key> &keys, const std::vector<Field> &fields,
           unsigned threads, std::string digest, uint64_t limit) {
  Tree tree(keys);
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path, std::ios::binary);
  Bytes b;
  b.put(uint64_t(0x56444220));
  b.put(224u);
  b.put(12u);
  b.put(0u);
  b.put(uint8_t(1));
  // Use the immutable take grid signature as the archive identifier.
  // Replaying a tick on another thread count must reproduce every byte.
  if (digest.size() != 32)
    throw std::runtime_error("Invalid VDB signature");
  for (int i : {20, 16, 12, 8})
    digest.insert(i, "-");
  b.insert(b.end(), digest.begin(), digest.end());
  b.put(0u);
  b.put(uint32_t(fields.size()));
  if (b.size() > limit)
    throw BudgetExceeded{};
  out.write(b.data(), b.size());
  for (auto &f : fields)
    tree.grid(out, f, pitch, threads, limit);
  out.close();
}
} // namespace physika::vdb
