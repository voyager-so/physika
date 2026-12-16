// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "intent.h"
#include <algorithm>
#include <cstring>
#include <type_traits>

namespace physika::core {
// Native, build-local state. Never serialize owning objects or addresses.
class Checkpoint {
  std::function<void(ByteView)> out;
  Bytes buffer;
  void flush() {
    if (!buffer.empty()) out({buffer.data(), buffer.size()});
    buffer.clear();
  }
  Read load;
  Blocks blocks;
  size_t cursor = 0, offset = 0;
  uint64_t remaining = 0, available = 0;
  void refill() {
    const auto &block = blocks.at(cursor++);
    buffer.resize(block.bytes);
    load(block, buffer.data());
    require(hash({buffer.data(), buffer.size()}) == block.hash);
    offset = 0;
  }
  size_t block_bytes = 0;
 public:
  Checkpoint(size_t block, uint64_t budget, std::function<void(ByteView)> write)
      : out(std::move(write)), block_bytes(block) {
    if (block > budget)
      throw Error("world.memory", "Checkpoint exceeds host budget", "Increase the host budget.");
    buffer.reserve(block);
  }
  Checkpoint(Blocks refs, const Read &read, uint64_t bytes, uint64_t budget)
      : load(read), blocks(std::move(refs)), remaining(bytes), available(budget) {
    require(bool(load) && !blocks.empty());
    refill();
  }
  bool reading() const { return !out; }
  static void require(bool valid) {
    if (!valid) throw Error("world.checkpoint", "Invalid checkpoint state", "Rebake from tick zero.");
  }
  void write(const void *p, size_t n) {
    require(bool(out));
    auto b = static_cast<const std::byte *>(p);
    while (n) {
      size_t count = std::min<size_t>(n, block_bytes - buffer.size());
      buffer.insert(buffer.end(), b, b + count);
      if (buffer.size() == block_bytes) flush();
      b += count;
      n -= count;
    }
  }
  void read(void *p, size_t n) {
    require(!out && n <= remaining);
    auto dst = static_cast<std::byte *>(p);
    while (n) {
      if (offset == buffer.size()) refill();
      auto count = std::min(n, buffer.size() - offset);
      std::memcpy(dst, buffer.data() + offset, count);
      offset += count;
      dst += count;
      n -= count;
      remaining -= count;
    }
  }
  template<class T> void match(const T &expected) {
    T value = expected;
    (*this)(value);
    require(value == expected);
  }
  void finish() {
    require(!remaining);
    if (out) flush();
  }
  template<class T> void array(T *p, size_t n) {
    static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
    if (out) write(p, sizeof(T) * n);
    else read(p, sizeof(T) * n);
  }
  template<class T> void operator()(T &v) { array(&v, 1); }
  template<class T> void operator()(std::vector<T> &v) {
    size_t n = v.size();
    (*this)(n);
    if (reading()) {
      admit(n, sizeof(T), sizeof(T));
      v.resize(n);
    }
    array(v.data(), n);
  }
  uint64_t headroom() const { return available; }
  void admit(size_t n, size_t encoded, size_t resident) {
    require(reading() && (!encoded || n <= remaining / encoded));
    if (n > available / resident)
      throw Error("world.memory", "Checkpoint exceeds host budget", "Increase the host budget.");
    available -= n * resident;
  }
};
}
