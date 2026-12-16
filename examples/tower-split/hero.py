# SPDX-License-Identifier: MIT
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = Path("/System/Library/Fonts/Avenir Next.ttc")
W, H = 1920, 1080


def overlay(name, blender_time, ours_time, path):
    title = (
        ImageFont.truetype(str(FONT), 52, index=2) if FONT.exists() else ImageFont.load_default(size=46)
    )  # Demi Bold
    sub = (
        ImageFont.truetype(str(FONT), 40, index=5) if FONT.exists() else ImageFont.load_default(size=38)
    )  # Medium
    image = Image.new("RGBA", (W, H))
    draw = ImageDraw.Draw(image)
    halves = (
        (0, "Blender", "inaccurate physics", f"{blender_time} to bake", (255, 120, 105)),
        (W // 2, name, "realistic physics", f"{ours_time} to bake", (120, 230, 150)),
    )
    for x0, who, claim, time, accent in halves:
        line1 = f"{who}: {claim}"
        # The clip is letterboxed (rows 0-133 are black), so the labels sit in the top bar, no plate needed.
        draw.text((x0 + W // 4, 50), line1, font=title, fill="white", anchor="mm")
        draw.text((x0 + W // 4, 104), time, font=sub, fill=accent + (255,), anchor="mm")
    # A thin divider between the two halves.
    draw.rectangle((W // 2 - 2, 0, W // 2 + 1, H), fill=(255, 255, 255, 200))
    image.save(path)
