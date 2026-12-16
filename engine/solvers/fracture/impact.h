// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include <cstdint>
#include <array>
#include <vector>
#include <memory>
#include <iosfwd>

namespace physika::fracture {
struct Solid {
  std::vector<double> xyz;
  std::vector<uint64_t> triangles;
  std::vector<int> source;
  double volume, minimum, stress, toughness;
  unsigned seed;
  bool remainder = false;
  bool fails(double impulse, double energy, double width) const;
};
using Part = std::shared_ptr<Solid>;
void validate(const Part &);
std::vector<Part> partition(const Solid &, std::array<double, 3>, double energy);
}
