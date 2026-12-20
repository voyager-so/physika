// SPDX-License-Identifier: MIT OR Apache-2.0
#include "increment.cpp"

int main() {
  uint32_t data[] = {3, 7, 11};
  GlobalParams_0 globals{{data, 3}};
  ComputeVaryingInput range{};
  range.startGroupID.x = 1;
  range.endGroupID = {3, 1, 1};
  increment(&range, nullptr, &globals);
  return data[0] != 3 || data[1] != 8 || data[2] != 12;
}
