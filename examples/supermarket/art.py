# SPDX-License-Identifier: MIT
from PIL import Image, ImageDraw, ImageFont
import random

random.seed(9)


def font(sz, ser=False):
    return ImageFont.truetype("DejaVu" + ("Serif" if ser else "Sans") + "-Bold.ttf", sz)


for t, items in enumerate(
    [
        "TOMATO PEAS CORN SOUP BEANS PLUMS CHILLI PEACH",
        "ORANGE LIME LEMON BERRY COLA APPLE MANGO GRAPE",
        "FLAKES OATS CRUNCH HONEY BRAN RINGS RICE PUFFS",
        "SALSA OLIVES RELISH JAM PESTO PICKLES PLUM PEARS",
        "CITRUS LIMES APPLES PLUMS ORANGES MELON LEMONS APPLES",
    ].copy()
):
    for i, word in enumerate(items.split()):
        c = ["#cb2722", "#167253", "#ed9411", "#722942", "#153a6b", "#98af35", "#ec5624", "#4c306e"][i]
        paper = "#fff2cd"
        im = Image.new("RGB", (768, 512), c)
        d = ImageDraw.Draw(im)

        def txt(x, y, w, size, color=paper, s=False):
            d.text((x, y), w, font=font(size, s), anchor="mm", fill=color)

        for x in [0, 768]:
            d.rectangle((x - 126, 56, x + 126, 431), fill=paper)
            for j in range(33):
                d.rectangle((x - 110, 71 + j * 8, x + random.randint(60, 110), 74 + j * 8), fill="#392c28")
            for a in range(-100, 100, 5):
                d.line((x + a, 355, x + a, 416), "black", random.randint(1, 4))
        for y in [12, 478]:
            d.rectangle((0, y, 768, y + 10), fill=paper)
        d.ellipse((192, 174, 576, 566), fill="#ffd568")
        for j in range(21 if t == 2 else 5):
            x = random.randrange(265, 490)
            y = random.randrange(260, 396)
            r = random.randrange(19, 46) if t == 2 else 69
            for a in range(r, 0, -3):
                u = 1 - a / r
                xx = x - int(u * r * 0.44)
                yy = y - int(u * r * 0.52)
                d.ellipse(
                    (xx - a, yy - a, xx + a, yy + a),
                    fill=(int(147 + 104 * u), int(63 + 145 * u), int(9 + 100 * u))
                    if t == 2 or i % 3 == 0
                    else (int(67 + 160 * u), int(99 + 141 * u), int(12 + 88 * u)),
                )
            if t != 2:
                d.polygon([(x, y - r + 15), (x + 69, y - r - 47), (x + 45, y - r + 3)], fill="#328635")
        d.polygon([(113, 95), (648, 65), (622, 208), (139, 231)], fill=c)
        txt(384, 56, "•   F I N E   F O O D S   •", 21)
        txt(384, 148, word, min(100, 588 // len(word)), paper, t != 1)
        d.rectangle((0, 423, 768, 512), fill=paper)
        txt(384, 464, "ORIGINAL    /    " + ["450 g", "850 mL", "375 g", "560 g", "400 g"][t], 29, c)
        im.save("p%d%d.png" % (t, i))
im = Image.new("RGB", (512, 96), "#fffcec")
d = ImageDraw.Draw(im)
d.rectangle((0, 0, 171, 96), fill="#ffd42d")
d.text((9, 4), "2.49", font=font(64), fill="black")
d.text((184, 4), "SPECIAL   /   EACH", font=font(26), fill="black")
for i in range(185, 478, 5):
    d.line((i, 42, i, 81), "black", random.randint(1, 4))
im.save("price.png")
