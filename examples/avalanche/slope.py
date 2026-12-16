# SPDX-License-Identifier: MIT
from math import sin, cos


def ground(x, y):
    return max(
        0,
        y * 1.45
        + min(1, max(0, y / 10))
        * (1.5 * sin(x * 0.19 + y * 0.09) + 0.6 * cos(x * 0.48 - y * 0.18) + 0.23 * sin(x * 1.3 + y * 0.7)),
    )
