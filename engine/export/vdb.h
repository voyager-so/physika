// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace physika::vdb {
using Key = std::array<int32_t, 3>;
struct Field {
  std::string name;
  unsigned lanes;
  std::vector<float> values; // x fastest, interleaved components
  float ambient = 293.f;
  float background() const { return name == "temperature" ? ambient : 0.f; }
};
struct Domain {
  float low, high;
  void map(std::vector<Field> &) const;
};
struct BudgetExceeded {};
void write(const std::filesystem::path &, double pitch,
           const std::vector<Key> &, const std::vector<Field> &,
           unsigned threads, std::string digest, uint64_t limit = UINT64_MAX);
} // namespace physika::vdb
