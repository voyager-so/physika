// SPDX-License-Identifier: MIT OR Apache-2.0
#include "gpu/plan.h"

using namespace physika;
int main() {
  gpu::Limits limits{};
  limits.binding_bytes = 128;
  gpu::Array a{"test/P", 21, 12, core::BOTH};
  const auto l = layout(a, limits, 1);
  if (l.pages != 3 || l.per_page != 10 || l.slots != 3 || l.bytes_per_slot != 252) return 1;
  a.capacity = 20;
  a.roles = core::STATE;
  if (layout(a, limits, 9).slots != 2 || layout(a, limits, 9).pages != 2) return 2;
  a.roles = core::SCRATCH;
  a.capacity = 0;
  if (layout(a, limits, 0).slots != 1 || layout(a, limits, 0).pages) return 3;
  auto refused = [&](uint64_t n, uint32_t stride) {
    try { layout({"bad", n, stride, core::PUBLISHED}, limits, 1); }
    catch (const core::Error &e) { return e.code == "gpu.layout"; }
    return false;
  };
  if (!refused(1, 0) || !refused(1, 129) || !refused(UINT64_MAX, 2)) return 4;
  limits.binding_bytes = UINT64_MAX;
  if (!refused(UINT64_MAX / 2, 1)) return 5;
  return 0;
}
