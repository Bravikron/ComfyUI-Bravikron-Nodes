# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""Card list parsing, text fitting, finished cards, print sheets and the looping shine. The frames are in frames.py."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from . import frames

FIELDS = ("Name", "Rarity", "Attack", "Defense", "Card text", "Picture prompt")
RARITIES = tuple(frames.RARITIES)
FONTS = Path(__file__).parent / "fonts"
BODY = FONTS / "AlegreyaSans-Medium.ttf"
NUMBERS = FONTS / "YesevaOne-Regular.ttf"
TITLES = {"Storybook": FONTS / "YesevaOne-Regular.ttf", "Arcane": FONTS / "AlegreyaSC-ExtraBold.ttf"}
SMALLEST = 12  # pixels, about 3 points in print
LINE = 1.2  # line height, holds descenders and Cyrillic accents
PAPERS = {"A4": (2480, 3508), "US Letter": (2550, 3300)}  # 300 DPI
POSITIONS = {"top": 0., "center": .5, "bottom": 1.}


def _number(field, value):
    if not (value.isascii() and value.isdigit() and int(value) <= 999):
        raise ValueError(f"{field} must be a whole number from 0 to 999, got '{value}'")
    return int(value)


def _line(line):
    parts = [p.strip() for p in line.split("|")]
    if len(parts) != len(FIELDS):
        raise ValueError(f"expected 6 fields ({' | '.join(FIELDS)}), found {len(parts)}")
    name, rarity, attack, defense, text, picture = parts
    if not name:
        raise ValueError("Name is empty")
    if rarity.capitalize() not in RARITIES:
        raise ValueError(f"unknown rarity '{rarity}', use {', '.join(RARITIES)}")
    if not picture:
        raise ValueError("Picture prompt is empty")
    card = {"name": name, "rarity": rarity.capitalize(), "attack": _number("Attack", attack),
            "defense": _number("Defense", defense), "text": text, "picture": picture}
    check_letters(card)
    return card


def parse(text):
    """One card per line. Every bad line is reported with its number in the list."""
    cards, errors = [], []
    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            cards.append(_line(line))
        except ValueError as error:
            errors.append(f"Line {number}: {error}.")
    if errors:
        raise ValueError("Card list has errors.\n" + "\n".join(errors))
    if not cards:
        raise ValueError("Card list has no cards. Write one card per line: " + " | ".join(FIELDS))
    return cards


@lru_cache(256)
def load_font(path, size):
    return ImageFont.truetype(str(path), size)


@lru_cache(4096)
def _has(path, letter):
    font = load_font(path, 40)
    return bytes(font.getmask(letter)) != bytes(font.getmask("\uffff"))


def check_letters(card):
    """Letters outside the bundled fonts would print as empty boxes, so name them instead."""
    for field, paths in (("name", TITLES.values()), ("text", (BODY,))):
        missing = sorted({x for x in card[field] if not x.isspace() and not all(_has(p, x) for p in paths)})
        if missing:
            raise ValueError(f"the card fonts have no letter {' '.join(missing)} (Latin and Cyrillic only)")


def _wrap(font, text, width):
    lines = [""]
    for word in text.split():
        joined = f"{lines[-1]} {word}".strip()
        if font.getlength(joined) <= width:
            lines[-1] = joined
            continue
        if lines[-1]:
            lines.append("")
        for letter in word:  # a word wider than the box is broken between letters
            if lines[-1] and font.getlength(lines[-1] + letter) > width:
                lines.append("")
            lines[-1] += letter
    return lines


def measure(font, lines):
    return max(font.getlength(x) for x in lines), len(lines) * font.size * LINE


def fit(text, path, box, largest, most_lines=99):
    """Largest font size at which the whole text fits the box, and its lines, evenly filled."""
    width, height = box
    for size in range(largest, SMALLEST - 1, -1):
        font = load_font(path, size)
        lines = _wrap(font, text, width)
        if len(lines) <= most_lines and measure(font, lines)[1] <= height:
            for narrow in range(int(width) - 8, int(width * .5), -8):
                even = _wrap(font, text, narrow)
                if len(even) > len(lines) or any(" " not in x and len(x) > 12 for x in even):
                    break
                lines = even
            return font, lines
    raise ValueError(f"Text is too long to print on a card ({len(text)} letters): '{text[:40]}...'")


def _write(draw, text, path, box, largest, colour, most_lines=99, edge=None, edge_width=0):
    if not text:
        return
    left, top, right, bottom = box
    font, lines = fit(text, path, (right - left - 2 * edge_width, bottom - top), largest, most_lines)
    step = font.size * LINE
    y = (top + bottom - len(lines) * step) / 2 + step / 2 + font.size * .34
    for line in lines:
        draw.text(((left + right) / 2, y), line, font=font, fill=colour, anchor="ms",
                  stroke_width=edge_width, stroke_fill=edge)
        y += step


def crop(image, size, position):
    """Fill the size without stretching. The position matters for pictures that are too tall."""
    return ImageOps.fit(image, size, Image.Resampling.LANCZOS, centering=(.5, POSITIONS[position]))


def draw(card, picture, style, position):
    """Finished 750 x 1050 RGBA card."""
    layout = frames.LAYOUTS[style]
    left, top, right, bottom = layout["window"]
    out = Image.new("RGBA", frames.SIZE)
    out.paste(crop(picture.convert("RGB"), (right - left, bottom - top), position), (left, top))
    frame = frames.frame(style, card["rarity"])
    out.alpha_composite(frame)
    out.putalpha(frames.outline())

    letters = Image.new("RGBA", frames.SIZE)
    pen = ImageDraw.Draw(letters)
    _write(pen, card["name"], TITLES[style], layout["name"], 46, layout["name_colour"], 2, layout["name_edge"], 2)
    for key in ("attack", "defense"):
        _write(pen, str(card[key]), NUMBERS, layout[key], 58, layout["number_colour"], 1, layout["number_edge"], 2)
    shadow = Image.new("RGBA", frames.SIZE)
    shadow.putalpha(letters.getchannel("A").filter(ImageFilter.GaussianBlur(1.2)).point(lambda a: a * 6 // 10))
    out.alpha_composite(shadow, (1, 2))
    out.alpha_composite(letters)
    _write(ImageDraw.Draw(out), card["text"], BODY, layout["text"], 38, layout["text_colour"])
    return out


def sheets(cards, paper):
    """3 x 3 pages at real size (63.5 x 88.9 mm) with thin cut lines."""
    width, height = PAPERS[paper]
    w, h = frames.SIZE
    left, top = (width - 3 * w) // 2, (height - 3 * h) // 2
    pages = []
    for start in range(0, len(cards), 9):
        page = Image.new("RGB", (width, height), "white")
        for i, card in enumerate(cards[start:start + 9]):
            page.paste(card, (left + i % 3 * w, top + i // 3 * h), card)
        pen = ImageDraw.Draw(page)
        for i in range(4):
            x, y = left + i * w, top + i * h
            pen.line((x, top, x, top + 3 * h), fill=(170, 170, 170))
            pen.line((left, y, left + 3 * w, y), fill=(170, 170, 170))
            for a, b in ((top - 62, top - 12), (top + 3 * h + 12, top + 3 * h + 62)):
                pen.line((x, a, x, b), fill=(60, 60, 60), width=2)
            for a, b in ((left - 62, left - 12), (left + 3 * w + 12, left + 3 * w + 62)):
                pen.line((a, y, b, y), fill=(60, 60, 60), width=2)
        pages.append(page)
    return pages


def shine(card, count=36):
    """Holographic foil that moves over the card. The last frame leads back into the first."""
    base = np.asarray(card, np.float32) / 255
    h, w = base.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    rng = np.random.default_rng(5)
    warp = frames.noise(rng, (h, w), 170) * .5 + frames.noise(rng, (h, w), 60) * .16
    grain = rng.random((h // 3 + 1, w // 3 + 1)).repeat(3, 0).repeat(3, 1)[:h, :w].astype(np.float32)
    slope = (x + y * .55) / (w + h * .55)
    light = base[..., :3].mean(2)
    keep = .25 + .75 * np.clip(light * 1.6, 0, 1)  # foil shows on light areas, dark lines stay readable
    out = []
    for i in range(count):
        t = i / count
        turn = 2 * np.pi * (slope * 1.6 + warp - t)[..., None]
        rainbow = .5 + .5 * np.cos(turn + np.array([0, 2.1, 4.2], np.float32))
        band = .5 + .5 * np.cos(2 * np.pi * (slope + warp * .22 - t))
        glint = np.clip(np.cos(2 * np.pi * (grain + slope * 2 - t)) - .93, 0, 1) * 14 * band ** 3
        foil = rainbow * (band ** 4 * .5 + .07)[..., None] + (band ** 40 * .34 + glint * .5)[..., None]
        rgb = 1 - (1 - base[..., :3]) * (1 - np.clip(foil * keep[..., None], 0, 1))
        rgb = rgb * (1 - (1 - rainbow) * (band ** 3 * .34 * light ** 2)[..., None])  # white paper needs a tint
        frame = np.dstack((rgb, base[..., 3]))
        out.append(Image.fromarray((frame * 255 + .5).astype(np.uint8)))
    return out
