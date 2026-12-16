# SPDX-License-Identifier: MIT
from math import tau

groups = [(0, 0, 7), (-21.65, 0, 4), (21.65, 0, 4)] + [(x, y, 2) for x in (-14, 14) for y in (-11, 11)]


def rows(pilot=False):
    for g, (cx, cy, K) in enumerate(groups):
        for k in range(K):
            if pilot and (g or k):
                continue
            for i in range(70):
                r = 0.25 + k * 1.91 + i * 0.026 + (0.013 if i else 0)
                n = (
                    32 * 2 ** sum(i >= a for a in (8, 26, 62))
                    if not k
                    else int(tau * (0.25 + k * 1.91) / 0.035)
                )
                yield g, cx, cy, k, i, r, n
