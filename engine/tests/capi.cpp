// SPDX-License-Identifier: MIT OR Apache-2.0
#include "physika.h"
#include <cstring>

static constexpr char scene[] =
    "physika 1\nworld 0 0 -9.81 24 10 10 1 1 3 0\n"
    "body box ACTIVE 0 1 BOX 1 .5 0 0 0 0 0 0 0 1 .4 .5 0 0 2 0 0 0 1 1 1 1 .5 .5 .5\n";

int main() {
  char error[128];
  auto collect = [](void *ctx, int f, const physika_pose *poses, size_t n) {
    if (n != 1 || poses[0].body != 0 || f < 1 || f > 3) return 1;
    static_cast<float *>(ctx)[f - 1] = poses[0].transform[2];
    return 0;
  };
  float a[3]{}, b[3]{};
  if (physika_bake_v1("bad", 3, 1, collect, a, error, sizeof error) != 1 || !*error) return 1;
  auto stop = [](void *, int, const physika_pose *, size_t) { return 1; };
  if (physika_bake_v1(scene, sizeof scene - 1, 1, stop, nullptr, nullptr, 0) != 2) return 2;
  if (physika_bake_v1(scene, sizeof scene - 1, 1, collect, a, error, sizeof error) || *error) return 3;
  if (physika_bake_v1(scene, sizeof scene - 1, 2, collect, b, error, sizeof error)) return 4;
  return a[0] == 2 && a[0] > a[1] && a[1] > a[2] && a[2] > 1 && !std::memcmp(a, b, sizeof a) ? 0 : 5;
}
