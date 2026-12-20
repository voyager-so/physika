// SPDX-License-Identifier: MIT OR Apache-2.0
#pragma once
#include "hierarchy.h"
namespace physika::pressure {
struct Command {
  Index op, base, count, mode, page_shift = 0;
};
template <bool shared = false, class Run>
void cycle(const Hierarchy &h, Run run) {
  Index n = h.levels.front().size;
  run(Command{0, 0, n, 0});
  auto smooth = [&](const Level &l, bool reverse, int times) {
    auto &c = l.colors;
    if (shared && l.base && l.size <= 256) {
      run(Command{18, l.base, 1,
                  l.size | ((c[1] - l.base) << 9) | (Index(times) << 18) |
                      (Index(reverse) << 24)});
      return;
    }
    while (times--)
      for (size_t k = 1; k < c.size(); ++k) {
        size_t j = reverse ? c.size() - k - 1 : k - 1;
        if (!l.base && j < 2)
          run(Command{11, 0, c[1], Index(j)});
        else if (c[j + 1] > c[j])
          run(Command{1, c[j], c[j + 1] - c[j], 0});
      }
  };
  auto last = h.levels.size() - 1;
  for (size_t k = 0; k < last; ++k) {
    smooth(h.levels[k], false, 3);
    auto &coarse = h.levels[k + 1];
    run(Command{2, coarse.base, coarse.size, 0});
  }
  auto &bottom = h.levels.back();
  // At this size one deterministic serial solve is cheaper than launching
  // a separate grid for each colour. The level order is already red/black.
  if (!shared && bottom.size <= 64)
    run(Command{12, bottom.base, 1, bottom.size});
  else {
    smooth(bottom, false, 8);
    smooth(bottom, true, 8);
  }
  for (size_t k = last; k > 0; --k) {
    auto &l = h.levels[k - 1];
    run(Command{3, l.base, l.size, 0});
    smooth(l, true, 3);
  }
  for (Index j = 0; j < 2; ++j) {
    auto blocks = shared ? (n + 1023) / 1024 : (n + 127) / 128;
    run(Command{4, j, blocks, n});
    run(Command{5, j, 1, blocks});
    if (!j) {
      run(Command{6, 0, n, 0});
      run(Command{7, 0, n, 0});
    } else
      run(Command{8, 0, n, 0});
  }
  if (!h.sealed.empty())
    run(Command{9, 0, Index(h.sealed.size()), h.rooms});
}
} // namespace physika::pressure
