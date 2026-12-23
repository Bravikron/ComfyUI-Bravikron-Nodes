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
SMALLEST_NAME = 28  # 11 pixels when the card is shown 300 pixels wide
LARGEST_TEXT = 38
ONE_LINE_NAME = 36  # smaller than this, a name gets two lines and a taller banner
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
    for style in frames.STYLES:  # the list does not know the frame, so the card must fit both
        fit_name(name, style)
        if text:
            fit(text, BODY, _size(frames.layout(style)["text"]), LARGEST_TEXT)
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
            errors.append(f"Line {number}: {error}")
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


def _size(box):
    return box[2] - box[0], box[3] - box[1]


def _fit(text, path, room, largest, smallest, most_lines, whole_words):
    width, height = room
    for size in range(largest, smallest - 1, -1):
        font = load_font(path, size)
        if font.getlength(text) / width * font.size * LINE > height + font.size * LINE:
            continue  # far too long, no need to wrap it
        longest = max(font.getlength(word) for word in text.split())
        if whole_words and longest > width:
            continue
        lines = _wrap(font, text, width)
        if len(lines) <= most_lines and measure(font, lines)[1] <= height:
            for narrow in range(int(width) - 8, int(max(width * .5, longest)), -8):  # fill the lines evenly
                even = _wrap(font, text, narrow)
                if len(even) > len(lines):
                    break
                lines = even
            return font, lines
    return None


def fit(text, path, room, largest, most_lines=99):
    """Largest font size at which the whole text fits the room (width, height), and its lines."""
    found = _fit(text, path, room, largest, SMALLEST, most_lines, False)
    if not found:
        raise ValueError(f"card text is too long to print ({len(text)} letters): '{text[:40]}...'")
    return found


def fit_name(name, style):
    """Font, lines and whether the name needs the taller banner for two lines. Words are never broken."""
    def room(tall):
        left, top, right, bottom = frames.layout(style, tall)["name"]
        return right - left - 4, bottom - top  # 2 pixels are the outline of the letters
    path = TITLES[style]
    one = _fit(name, path, room(False), 46, ONE_LINE_NAME, 1, True)
    two = one or _fit(name, path, room(True), 40, SMALLEST_NAME, 2, True)
    if not two:
        raise ValueError(f"name is too long for two readable lines ({len(name)} letters): '{name[:60]}'")
    return *two, one is None


def _write(draw, font, lines, box, colour, edge=None, edge_width=0):
    left, top, right, bottom = box
    step = font.size * LINE
    y = (top + bottom - len(lines) * step) / 2 + step / 2 + font.size * .34
    for line in lines:
        draw.text(((left + right) / 2, y), line, font=font, fill=colour, anchor="ms",
                  stroke_width=edge_width, stroke_fill=edge)
        y += step


def crop(image, size, position):
    """Fill the size without stretching. The position matters for pictures that are too tall."""
    return ImageOps.fit(image, size, Image.Resampling.LANCZOS, centering=(.5, POSITIONS[position]))


def letters(card, style):
    """Name with numbers, card text, and the layout that holds them."""
    title, body = (Image.new("RGBA", frames.SIZE) for _ in range(2))
    pen, tall = ImageDraw.Draw(title), False
    layout = frames.layout(style)
    if card["name"]:
        font, lines, tall = fit_name(card["name"], style)
        layout = frames.layout(style, tall)
        _write(pen, font, lines, layout["name"], layout["name_colour"], layout["name_edge"], 2)
    for key in ("attack", "defense"):
        left, top, right, bottom = layout[key]
        number = fit(str(card[key]), NUMBERS, (right - left - 4, bottom - top), 58, 1)
        _write(pen, *number, layout[key], layout["number_colour"], layout["number_edge"], 2)
    if card["text"]:
        _write(ImageDraw.Draw(body), *fit(card["text"], BODY, _size(layout["text"]), LARGEST_TEXT), layout["text"],
               layout["text_colour"])
    return title, body, layout | {"tall": tall}


def draw_full(card, picture, style, position):
    """Card with square corners and 2 mm of bleed on every side."""
    title, body, layout = letters(card, style)
    frame, b = frames.frame(style, card["rarity"], layout["tall"]), frames.BLEED
    left, top, right, bottom = layout["window"]
    out = Image.new("RGBA", frame.size, "black")
    out.paste(crop(picture.convert("RGB"), (right - left, bottom - top), position), (left + b, top + b))
    out.alpha_composite(frame)
    shadow = Image.new("RGBA", frames.SIZE)
    shadow.putalpha(title.getchannel("A").filter(ImageFilter.GaussianBlur(1.2)).point(lambda a: a * 6 // 10))
    out.alpha_composite(shadow, (b + 1, b + 2))
    out.alpha_composite(title, (b, b))
    out.alpha_composite(body, (b, b))
    return out.convert("RGB")


def draw(card, picture, style, position):
    """Finished 750 x 1050 RGBA card."""
    return frames.cut(draw_full(card, picture, style, position))


def backdrop(image, rarity):
    """Replace a plain white background by a soft painted gradient. Returns the picture and whether it changed.

    Only white that is connected to the picture edges is touched. When the character has no clear outline there is
    no safe border between background and character, so the picture is left as it is.
    """
    from scipy.ndimage import (binary_dilation, binary_erosion, binary_propagation, distance_transform_edt, label,
                               minimum_filter)
    image = image.convert("RGB")
    data = np.asarray(image)
    low, spread = data.min(2).astype(int), np.ptp(data, axis=2).astype(int)
    h, w = low.shape
    border = np.ones((h, w), bool)
    border[2:-2, 2:-2] = False
    level = np.median(low[border])
    white = (np.abs(low - level) <= 5) & (spread <= 10)  # shaded white fur is not background
    if level < 240 or white[border].mean() < .8:
        return image, False

    def flood(area, start, gap):
        """Area reachable from start without passing openings narrower than two gaps."""
        core = binary_erosion(area, iterations=gap, border_value=1)
        core = binary_propagation(core & start, mask=core)
        return binary_dilation(core, iterations=gap) & area
    gap = max(1, round(min(h, w) / 200))
    region = flood(white, border, gap)
    pale = (low >= 205) & (spread <= 14)  # soft sticker shadows on the background
    near = distance_transform_edt(~region) < min(h, w) * .04
    region |= flood((pale & near) | region, region, gap)
    parts, count = label(~region)
    area = np.bincount(parts.ravel(), minlength=count + 1)
    colourful = np.bincount(parts.ravel(), ((low < 150) | (spread > 14)).ravel(), count + 1)
    scraps = (colourful == 0) & (area < h * w * .01)  # grey rests of a shadow that do not touch the character
    scraps[0] = False
    region |= scraps[parts]
    area[0] = 0
    if area.max() < h * w * .05:  # only eyes or a nose are left: the character itself is white
        return image, False
    rim = binary_dilation(region) & ~region
    if (minimum_filter(low, 4 * gap + 1)[rim] > 190).mean() > .12:
        return image, False

    y, x = np.mgrid[:h, :w].astype(np.float32)
    rng = np.random.default_rng(9)
    far = np.hypot((x / w - .5) * 1.1, (y / h - .45)) / .78
    far = far ** 1.35  # wide light behind the character
    dabs = frames.noise(rng, (h, w), min(h, w) / 5) * .11 + frames.noise(rng, (h, w), min(h, w) / 16) * .05
    t = (far + dabs).clip(0, 1)[..., None]
    light, middle, deep = (frames.rgb(c) for c in frames.RARITIES[rarity]["backdrop"])
    paint = np.where(t < .5, light + (middle - light) * t * 2, middle + (deep - middle) * (t - .5) * 2)
    soft = np.asarray(Image.fromarray((binary_dilation(region) * 255).astype(np.uint8))
                      .filter(ImageFilter.GaussianBlur(.7)), np.float32)[..., None] / 255
    soft[~binary_dilation(region, iterations=2)] = 0
    out = data * (1 - soft + soft * paint)  # multiply keeps soft shadows and smooth outlines
    return Image.fromarray(out.clip(0, 255).round().astype(np.uint8)), True


MARGIN, GAP = 35, 12  # 3 mm at the paper edge, 1 mm between cards


def bleed_of(paper):
    """Bleed in pixels: 2 mm, or as much as nine cards leave free on the page."""
    return min(frames.BLEED, *((side - 2 * MARGIN - 2 * GAP - 3 * card) // 6
                               for side, card in zip(PAPERS[paper], frames.SIZE)))


def sheets(cards, paper, bleed):
    """3 x 3 pages at real size (63.5 x 88.9 mm).

    With bleed the cards are the ones from draw_full, with gaps and cut marks at the real card edge.
    Without bleed they are finished cards, side by side with thin cut lines.
    """
    width, height = PAPERS[paper]
    w, h = frames.SIZE
    b = bleed_of(paper) if bleed else 0
    step_x, step_y = (w + 2 * b + GAP, h + 2 * b + GAP) if bleed else (w, h)
    left, top = (width - 2 * step_x - w) // 2, (height - 2 * step_y - h) // 2  # real edge of the first card
    columns, rows = ([start + i * step for i in range(3)] for start, step in ((left, step_x), (top, step_y)))
    pages = []
    for start in range(0, len(cards), 9):
        page = Image.new("RGB", (width, height), "white")
        for i, card in enumerate(cards[start:start + 9]):
            spare = frames.BLEED - b if bleed else 0
            card = card.convert("RGBA").crop((spare, spare, card.width - spare, card.height - spare))
            page.paste(card, (columns[i % 3] - b, rows[i // 3] - b), card)
        pen = ImageDraw.Draw(page)
        if bleed:
            across = [(0, rows[0] - b - 6)] + [(y + h + b, y + h + b + GAP - 1) for y in rows[:2]] + [
                (rows[2] + h + b + 6, height)]
            down = [(0, columns[0] - b - 6)] + [(x + w + b, x + w + b + GAP - 1) for x in columns[:2]] + [
                (columns[2] + w + b + 6, width)]
            for x in (e for c in columns for e in (c, c + w)):
                for a, z in across:
                    a, z = max(a, rows[0] - b - 56), min(z, rows[2] + h + b + 56)
                    pen.line((x, a, x, z), fill=(40, 40, 40), width=2)
            for y in (e for r in rows for e in (r, r + h)):
                for a, z in down:
                    a, z = max(a, columns[0] - b - 56), min(z, columns[2] + w + b + 56)
                    pen.line((a, y, z, y), fill=(40, 40, 40), width=2)
        else:
            for i in range(4):
                x, y = left + i * w, top + i * h
                pen.line((x, top, x, top + 3 * h), fill=(170, 170, 170))
                pen.line((left, y, left + 3 * w, y), fill=(170, 170, 170))
                for a, z in ((top - 62, top - 12), (top + 3 * h + 12, top + 3 * h + 62)):
                    pen.line((x, a, x, z), fill=(60, 60, 60), width=2)
                for a, z in ((left - 62, left - 12), (left + 3 * w + 12, left + 3 * w + 62)):
                    pen.line((a, y, z, y), fill=(60, 60, 60), width=2)
        pages.append(page)
    return pages


SHINE = (500, 700)


def _quiet(style):
    """1 where the foil has full strength, a quarter over the name, the card text and the numbers."""
    scale = SHINE[0] / frames.SIZE[0]
    boxes = Image.new("L", SHINE)
    pen = ImageDraw.Draw(boxes)
    for tall in (False, True):
        for key in ("name", "text", "attack", "defense"):
            a, b, c, d = (v * scale for v in frames.layout(style, tall)[key])
            pen.rounded_rectangle((a - 9, b - 9, c + 9, d + 9), 9, fill=255)
    soft = np.asarray(boxes.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255
    return 1 - .75 * soft


def shine(card, style, count=36):
    """Holographic foil that moves over the card. The last frame leads back into the first."""
    base = np.asarray(card.convert("RGBa").resize(SHINE, Image.Resampling.LANCZOS).convert("RGBA"), np.float32) / 255
    h, w = base.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    rng = np.random.default_rng(5)
    warp = frames.noise(rng, (h, w), 113) * .5 + frames.noise(rng, (h, w), 40) * .16
    grain = rng.random((h // 2 + 1, w // 2 + 1)).repeat(2, 0).repeat(2, 1)[:h, :w].astype(np.float32)
    slope = (x + y * .55) / (w + h * .55)
    light = base[..., :3].mean(2)
    quiet = _quiet(style)
    keep = (.25 + .75 * np.clip(light * 1.6, 0, 1)) * quiet  # foil shows on light areas, dark lines stay readable
    out = []
    for i in range(count):
        t = i / count
        turn = 2 * np.pi * (slope * 1.6 + warp - t)[..., None]
        rainbow = .5 + .5 * np.cos(turn + np.array([0, 2.1, 4.2], np.float32))
        band = .5 + .5 * np.cos(2 * np.pi * (slope + warp * .22 - t))
        glint = np.clip(np.cos(2 * np.pi * (grain + slope * 2 - t)) - .93, 0, 1) * 14 * band ** 3
        foil = rainbow * (band ** 4 * .55 + .07)[..., None] + (band ** 40 * .34 + glint * .5)[..., None]
        rgb = 1 - (1 - base[..., :3]) * (1 - foil.clip(0, 1) * keep[..., None])
        rgb = rgb * (1 - (1 - rainbow) * (band ** 3 * .4 * light ** 2 * quiet)[..., None])  # white paper needs a tint
        frame = np.dstack((rgb, base[..., 3]))
        out.append(Image.fromarray((frame * 255 + .5).astype(np.uint8)))
    return out


def save_shine(loop, path, limit=3_000_000):
    """Endless animated WebP, saved again with a lower quality while it is over the limit."""
    for quality in (80, 70, 60, 50, 35, 20):
        loop[0].save(path, save_all=True, append_images=loop[1:], duration=70, loop=0, quality=quality, method=2)
        if path.stat().st_size < limit:
            break
