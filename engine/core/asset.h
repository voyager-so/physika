// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace physika::core {
using Hash = std::array<uint8_t, 16>;
using Bytes = std::vector<std::byte>;
struct ByteView { const void *data; size_t size; };
Hash hash(ByteView);
std::string hex(Hash);
Hash parse_hash(std::string_view);
class Assets {
 public:
  Hash insert(Bytes);
  void erase(Hash h) { data_.erase(h); }
  ByteView at(Hash) const;
  const std::map<Hash, Bytes> &all() const noexcept { return data_; }
 private:
  std::map<Hash, Bytes> data_;
};
} // namespace physika::core
