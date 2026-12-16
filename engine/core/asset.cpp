// SPDX-License-Identifier: MIT OR Apache-2.0
#include "intent.h"
#define XXH_INLINE_ALL
#include "third_party/xxhash.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace physika::core {
Hash hash(ByteView v) {
  if (v.size && !v.data) throw Error("core.bytes", "Missing bytes", "Provide a valid buffer");
  XXH128_canonical_t canonical;
  XXH128_canonicalFromHash(&canonical, XXH3_128bits(v.data, v.size));
  Hash out;
  std::copy_n(canonical.digest, out.size(), out.begin());
  return out;
}

static constexpr std::string_view digits = "0123456789abcdef";
std::string hex(Hash h) {
  std::string out;
  out.reserve(32);
  for (auto b : h) {
    out += digits[b >> 4];
    out += digits[b & 15];
  }
  return out;
}

Hash parse_hash(std::string_view s) {
  Hash out{};
  if (s.size() == 32) {
    for (size_t i = 0; i < s.size(); ++i) {
      auto n = digits.find(s[i]);
      if (n == digits.npos) break;
      out[i/2] = uint8_t(16*out[i/2] + n);
      if (i == 31) return out;
    }
  }
  throw Error("core.hash", "Invalid hash", "Use exactly 32 lowercase hexadecimal digits");
}

Hash Assets::insert(Bytes b) {
  auto h = hash({b.data(), b.size()});
  auto result = data_.try_emplace(h, std::move(b));
  if (!result.second && result.first->second != b)
    throw Error("core.collision", "Conflicting asset bytes", "Check asset hashes", hex(h));
  return h;
}
ByteView Assets::at(Hash h) const {
  auto it = data_.find(h);
  if (it == data_.end()) throw Error("core.asset", "Unknown asset", "Include the asset", hex(h));
  return {it->second.data(), it->second.size()};
}

namespace {
constexpr std::string_view kinds[] = {"EMPTY", "BOX", "SPHERE", "CAPSULE", "CYLINDER",
                                     "CONVEX_HULL", "MESH", "COMPOUND"};
[[noreturn]] void invalid() {
  throw Error("core.shape", "Invalid shape asset", "Check the shape kind, axis, counts and components");
}

uint64_t shape_size(size_t kind, uint32_t axis, size_t n, size_t children) {
  constexpr int widths[] = {0,3,1,2,2,3,9,0};
  if (kind >= std::size(kinds) || axis > 2 || n > UINT32_MAX || children > UINT32_MAX ||
      (kind == 5 || kind == 6 ? n % widths[kind] != 0 : n != size_t(widths[kind])) ||
      ((kind == 7) != (children != 0)) || ((kind == 5 || kind == 6) && !n)) invalid();
  return 40 + 4ull*n + 60ull*children;
}

// Both directions walk exactly the same tightly packed layout, including
// unaligned f64s in caller-provided buffers. All supported hosts are LE.
template<class S, class Transfer> void components(S &s, Transfer transfer) {
  auto numbers = [&](auto &a) {
    transfer(a.data(), a.size() * sizeof(a[0]));
    for (auto x : a) if (!std::isfinite(x)) invalid();
  };
  numbers(s.mean_square);
  if (s.mean_square != std::array<double,3>{-1,-1,-1})
    for (auto x : s.mean_square) if (x < 0) invalid();
  numbers(s.data);
  if (s.kind != "MESH" && s.kind != "CONVEX_HULL")
    for (auto x : s.data) if (x <= 0) invalid();
  for (auto &c : s.children) {
    transfer(c.shape.data(), 16);
    numbers(c.P);
    numbers(c.orient);
    numbers(c.scale);
    transfer(&c.margin, 4);
    if (!std::isfinite(c.margin)) invalid();
  }
}
}

Bytes encode_shape(const Shape &s) {
  auto k = std::find(std::begin(kinds), std::end(kinds), s.kind) - kinds;
  Bytes b(shape_size(k, s.axis, s.data.size(), s.children.size()));
  uint32_t header[] = {uint32_t(k), s.axis, uint32_t(s.data.size()), uint32_t(s.children.size())};
  auto dst = b.data();
  auto put = [&](const void *src, size_t n) {
    if (n) std::memcpy(dst, src, n);
    dst += n;
  };
  put(header, sizeof header);
  components(s, put);
  return b;
}

Shape decode_shape(ByteView b) {
  if (!b.data || b.size < 40) invalid();
  auto src = static_cast<const std::byte *>(b.data);
  auto get = [&](void *dst, size_t n) {
    if (n) std::memcpy(dst, src, n);
    src += n;
  };
  uint32_t h[4];
  get(h, sizeof h);
  if (shape_size(h[0], h[1], h[2], h[3]) != b.size) invalid();
  Shape s;
  s.kind = kinds[h[0]];
  s.axis = h[1];
  s.data.resize(h[2]);
  s.children.resize(h[3]);
  components(s, get);
  return s;
}
} // namespace physika::core
