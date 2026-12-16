# SPDX-License-Identifier: MIT
import random

P = 0.03
H = 0.30
D = 0.145
W = 16.5 * P
pins = [
    ((i + 0.5 * (j % 2)) * P + (0.004 if j % 4 < 2 else -0.004), H + 0.032 + j * 0.034 + 0.004 * (j % 2))
    for j in range(23)
    for i in range(-16, 17 - j % 2)
]
walls = [((0, 0, -0.008), (2 * W, D, 0.016))]
for sign in (-1, 1):
    walls.append(((sign * 0.0235, 0, 2.61), (0.01, D, 2.98)))
    walls.extend(
        [
            ((sign * (W + 0.009), 0, 2.05), (0.018, D, 4.12)),
            ((0, sign * (D / 2 + 0.004), 2.05), (2 * W, 0.008, 4.12)),
        ]
    )
for i in range(-16, 16):
    walls.append((((i + 0.5) * P, 0, H / 2), (0.002, D, H)))


def feed(n):
    r = random.Random(82)
    for k in range(n):
        for j in range(16):
            for i in range(4):
                yield (
                    (i - 1.5) * 0.009 + r.uniform(-0.00045, 0.00045),
                    (j - 7.5) * 0.009 + r.uniform(-0.00045, 0.00045),
                    1.135 + k * 0.009 + r.uniform(-0.00045, 0.00045),
                )
