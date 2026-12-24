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
TITLES = {"Storybook": FONTS / "YesevaOne-Regular.ttf", "Arcane": FONTS / "AlegreyaSC-ExtraBold.ttf",
          "Cyber Neon": FONTS / "Jura-Regular.ttf", "Pixel Quest": FONTS / "Rubik-Regular.ttf",
          "Gothic Horror": FONTS / "Kurale-Regular.ttf", "Ocean Depths": FONTS / "Philosopher-Bold.ttf",
          "Wild Forest": FONTS / "Alice-Regular.ttf", "Winter Holiday": FONTS / "AmaticSC-Bold.ttf"}
BODIES = {"Cyber Neon": FONTS / "Rubik-Regular.ttf", "Pixel Quest": FONTS / "Rubik-Regular.ttf"}  # the others use BODY
FIGURES = {"Cyber Neon": FONTS / "Oswald-Bold.ttf", "Pixel Quest": FONTS / "Rubik-Bold.ttf",
           "Gothic Horror": FONTS / "Kurale-Regular.ttf", "Ocean Depths": FONTS / "Philosopher-Bold.ttf",
           "Winter Holiday": FONTS / "Rubik-Bold.ttf"}  # the others use NUMBERS
FIRST = ("Storybook", "Arcane")  # frames of version 1.3: their text must stay exactly where it was
SMALLEST = 12  # pixels, about 3 points in print
SMALLEST_NAME = 28  # 11 pixels when the card is shown 300 pixels wide
LARGEST_TEXT = 38
READABLE = 5  # points in print: a smaller card text gets a warning in the report
ONE_LINE_NAME = 36  # smaller than this, a name gets two lines and a taller banner
LINE = 1.2  # line height, holds descenders and Cyrillic accents
TIGHT = 1.08  # line height for very long texts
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
    for style in FIRST:  # the list does not know the frame. What fits these two fits every other frame as well
        fit_name(name, style)
        if text:
            fit_text(text, style)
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


def has_letters(path, text):
    return all(x.isspace() or _has(path, x) for x in text)


def check_letters(card):
    """Letters outside the bundled fonts would print as empty boxes, so name them instead."""
    for field, paths in (("name", [TITLES[x] for x in FIRST]), ("text", (BODY,))):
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


class Dots:
    """A font without smoothing on a grid of large square pixels: height in grid pixels and the size of one of them.

    Bold letters are thin ones, one pixel wider. A real bold font closes the gaps in i and e at this size.
    """

    def __init__(self, path, height, zoom, bold=False):
        self.font, self.zoom, self.size, self.bold = load_font(path, height), zoom, height * zoom, bold
        self.leading = round(height * 1.2) / height
        self.space = max(3, round(height * .36))  # the space of the font is too small without smoothing
        self.wide, self.drawn = {" ": self.space}, {}

    def _width(self, letter):
        if letter not in self.wide:
            self.wide[letter] = int(round(self.font.getlength(letter, "1"))) + self.bold
        return self.wide[letter]

    def getlength(self, text):
        return sum(map(self._width, text)) * self.zoom

    def _letter(self, letter, base, height):
        """One letter with a free column on the left. Its lowest row above the line is base - 1."""
        if letter not in self.drawn:
            image = Image.new("1", (self._width(letter) + 4, height))
            pen = ImageDraw.Draw(image)
            pen.fontmode = "1"
            if letter != ",":
                pen.text((1, base), letter, font=self.font, fill=1, anchor="ls")
            dots = np.asarray(image).copy()
            if letter == ",":  # the tail gets lost at this size, and a comma looks like a full stop
                dots[[base - 1, base, base + 1], [1, 1, 0]] = True
            elif letter == "Q" and not dots[base:].any():  # the same for Q and O
                right = np.flatnonzero(dots.any(0))[-1]
                dots[[base - 2, base], [right - 1, right]] = True
            if self.bold:
                thin = np.pad(dots, ((0, 0), (0, 2)))
                dots[:, 1:] |= thin[:, :-3] & ~thin[:, 2:-1]  # a gap of one pixel stays open
            self.drawn[letter] = dots
        return self.drawn[letter]

    def paint(self, text):
        """0/1 array of one line, with the height of a full line."""
        height = round(self.font.size * self.leading)
        dots, x = np.zeros((height + 2, self.getlength(text) // self.zoom + 5), bool), 0
        for letter in text:
            if letter != " ":
                part = self._letter(letter, round(height * .5 + self.font.size * .36), height + 2)
                dots[:, x:x + part.shape[1]] |= part
            x += self._width(letter)
        return dots


def leading(font):
    return getattr(font, "leading", LINE)


@lru_cache(256)
def _spaced(path, size, line):
    font = ImageFont.truetype(str(path), size)
    font.leading = line
    return font


def measure(font, lines):
    return max(font.getlength(x) for x in lines), len(lines) * font.size * leading(font)


def _size(box):
    return box[2] - box[0], box[3] - box[1]


def _even(font, text, width, count):
    """Best places for the line breaks: even lines, no single word at the end, no lone letter before a break."""
    words = text.split()
    space = font.getlength(" ")
    ends = np.cumsum([0] + [font.getlength(w) + space for w in words])
    target = (ends[-1] / count + width) / 2
    cost, came = np.full((count + 1, len(words) + 1), np.inf), np.zeros((count + 1, len(words) + 1), int)
    cost[0, 0] = 0
    for line in range(1, count + 1):
        for end in range(1, len(words) + 1):
            for start in range(end - 1, -1, -1):
                long = ends[end] - ends[start] - space
                if long > width:
                    break
                last = end == len(words)
                lost = max(target - long, 0) / width if last else abs(target - long) / width
                price = cost[line - 1, start] + lost ** 2 + .06 * (last and end - start == 1 and count > 1) + (
                    .015 * (not last and len(words[end - 1]) == 1))
                if price < cost[line, end]:
                    cost[line, end], came[line, end] = price, start
    if not np.isfinite(cost[count, -1]):
        return None
    lines, end = [], len(words)
    for line in range(count, 0, -1):
        start = came[line, end]
        lines.insert(0, " ".join(words[start:end]))
        end = start
    return lines if all(font.getlength(x) <= width for x in lines) else None


def _fit(text, fonts, room, most_lines, whole_words, even=False):
    width, height = room
    for font in fonts:
        step = font.size * leading(font)
        if font.getlength(text) / width * step > height + step:
            continue  # far too long, no need to wrap it
        longest = max(font.getlength(word) for word in text.split())
        if whole_words and longest > width:
            continue
        lines = _wrap(font, text, width)
        if len(lines) <= most_lines and measure(font, lines)[1] <= height:
            if even:
                return font, longest <= width and _even(font, text, width, len(lines)) or lines
            for narrow in range(int(width) - 8, int(max(width * .5, longest)), -8):  # fill the lines evenly
                evener = _wrap(font, text, narrow)
                if len(evener) > len(lines):
                    break
                lines = evener
            return font, lines
    return None


def _sizes(path, largest, smallest):
    return (load_font(path, size) for size in range(largest, smallest - 1, -1))


def fit(text, path, room, largest, most_lines=99):
    """Largest font size at which the whole text fits the room (width, height), and its lines."""
    found = _fit(text, _sizes(path, largest, SMALLEST), room, most_lines, False) or _fit(
        text, (_spaced(path, size, TIGHT) for size in (SMALLEST + 1, SMALLEST)), room, most_lines, False, True)
    if not found:
        raise ValueError(f"card text is too long to print ({len(text)} letters): '{text[:40]}...'")
    return found


def fit_text(text, style):
    """Font and lines of the card text. Long texts get smaller letters and closer lines until all of it fits."""
    room = _size(frames.layout(style)["text"])
    if style in FIRST:
        return fit(text, BODY, room, LARGEST_TEXT)
    path = BODIES.get(style, BODY)
    if not has_letters(path, text):
        path = BODY
    if style in frames.GRIDS:
        grid = frames.GRIDS[style]
        fonts = [Dots(path, dots, grid) for dots in (13, 12, 11, 10)] + [Dots(path, dots, 2) for dots in (13, 12, 11, 10)]
        fonts += [_spaced(path, size, TIGHT) for size in range(16, 9, -1)]
    else:
        fonts = (_spaced(path, size, round(float(np.interp(size, (13, 30), (TIGHT, 1.22))), 3))
                 for size in range(LARGEST_TEXT, 9, -1))
    found = _fit(text, fonts, room, 99, False, True)
    if not found:
        raise ValueError(f"card text is too long to print ({len(text)} letters): '{text[:40]}...'")
    return found


def points(text, style):
    """Size of the card text in print."""
    return fit_text(text, style)[0].size * 72 / 300


def fit_name(name, style):
    """Font, lines and whether the name needs the taller banner for two lines. Words are never broken."""
    def room(tall):
        left, top, right, bottom = frames.layout(style, tall)["name"]
        return right - left - 4, bottom - top  # 2 pixels are the outline of the letters
    path = TITLES[style]
    if style in FIRST:
        first, second = _sizes(path, 46, ONE_LINE_NAME), _sizes(path, 40, SMALLEST_NAME)
    else:
        if not has_letters(path, name):
            path = TITLES["Storybook"]
        if style in frames.GRIDS:
            grid = frames.GRIDS[style]
            first = [Dots(path, dots, grid, True) for dots in (14, 13, 12)]
            second = [Dots(path, dots, grid, True) for dots in (13, 12, 11)]
            second += [Dots(path, dots, 2, True) for dots in range(15, 8, -1)]
        else:
            large, small = frames.layout(style).get("name_sizes", (46, 40))
            first = _sizes(path, large, max(ONE_LINE_NAME, round(large * .78)))
            second = _sizes(path, small, 16)  # smaller only for names that nearly filled the first two frames
    one = _fit(name, first, room(False), 1, True)
    two = one or _fit(name, second, room(True), 2, True, style not in FIRST)
    if not two:
        raise ValueError(f"name is too long for two readable lines ({len(name)} letters): '{name[:60]}'")
    return *two, one is None


def fit_number(value, style, box):
    room, path = (box[2] - box[0] - 4, box[3] - box[1]), FIGURES.get(style, NUMBERS)
    if style in frames.GRIDS:
        grid = frames.GRIDS[style]
        return _fit(str(value), [Dots(path, dots, grid) for dots in range(18, 8, -1)], room, 1, True)
    return fit(str(value), path, room, 58, 1)


def _write_dots(image, font, lines, box, colour, edge, edge_width, align):
    """Lines of square pixels, exactly on the grid of the frame."""
    from scipy.ndimage import binary_dilation
    left, top, right, bottom = box
    zoom = font.zoom
    step = round(font.font.size * leading(font))
    y = round((top + bottom) / 2 / zoom - len(lines) * step / 2)
    for line in lines:
        dots = np.pad(font.paint(line), 2)
        width = font.getlength(line) / zoom
        x = round(left / zoom) if align == "left" else round((left + right) / 2 / zoom - width / 2)
        around = binary_dilation(dots, np.ones((3, 3), bool)) if edge_width else dots
        around = around | np.roll(around, 1, 0) if edge_width else dots
        for mask, paint in ((around, edge), (dots, colour)) if edge_width else ((dots, colour),):
            large = Image.fromarray((mask * 255).astype(np.uint8)).resize((mask.shape[1] * zoom, mask.shape[0] * zoom), 0)
            image.paste(Image.new("RGBA", large.size, paint), ((x - 3) * zoom, (y - 3) * zoom), large)
        y += step


def _write(image, font, lines, box, colour, edge=None, edge_width=0, align="center", weight=0):
    if isinstance(font, Dots):
        _write_dots(image, font, lines, box, colour, edge, edge_width, align)
        return
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = box
    step = font.size * leading(font)
    y = (top + bottom - len(lines) * step) / 2 + step / 2 + font.size * .34
    x, anchor = (left + 2, "ls") if align == "left" else ((left + right) / 2, "ms")
    for line in lines:
        draw.text((x, y), line, font=font, fill=colour, anchor=anchor, stroke_width=edge_width + weight, stroke_fill=edge)
        if weight:
            draw.text((x, y), line, font=font, fill=colour, anchor=anchor, stroke_width=weight, stroke_fill=colour)
        y += step


def crop(image, size, position):
    """Fill the size without stretching. The position matters for pictures that are too tall."""
    return ImageOps.fit(image, size, Image.Resampling.LANCZOS, centering=(.5, POSITIONS[position]))


def letters(card, style, label=""):
    """Name with numbers, card text, and the layout that holds them. The label is the small line with the card number."""
    title, body = (Image.new("RGBA", frames.SIZE) for _ in range(2))
    tall = False
    layout = frames.layout(style)
    if card["name"]:
        font, lines, tall = fit_name(card["name"], style)
        layout = frames.layout(style, tall)
        _write(title, font, lines, layout["name"], layout["name_colour"], layout["name_edge"], 2,
               layout.get("name_align", "center"), layout.get("name_weight", 0))
    for key in ("attack", "defense"):
        _write(title, *fit_number(card[key], style, layout[key]), layout[key], layout["number_colour"],
               layout["number_edge"], 2)
    if card["text"]:
        _write(body, *fit_text(card["text"], style), layout["text"], layout["text_colour"])
    if label:
        _write_label(body, label, style, layout)
    return title, body, layout | {"tall": tall}


def label_of(number, total, set_name):
    """Small line at the foot of the card: 007/054 · Whispering Wood. Both parts are optional."""
    digits = max(3, len(str(total)))
    return " \u00b7 ".join(p for p in (f"{number:0{digits}}/{total:0{digits}}" if number else "", set_name.strip()) if p)


def _write_label(image, label, style, layout):
    """The line sits on a small plate, so it can be read on every frame."""
    left, top, right, bottom = box = layout["label"]
    if missing := sorted({x for x in label if not x.isspace() and not _has(BODY, x)}):
        raise ValueError(f"the card fonts have no letter {' '.join(missing)} for the set name (Latin and Cyrillic only)")
    if style in frames.GRIDS:
        path = BODIES[style] if has_letters(BODIES[style], label) else BODY
        fonts = [Dots(path, dots, grid) for grid in (frames.GRIDS[style], 2) for dots in (11, 10)]  # 8 is clearer with 11
    else:
        fonts = _sizes(BODY, bottom - top - 3, 13)
    found = _fit(label, fonts, (right - left - 24, (bottom - top) * 1.9), 1, True)
    if not found:
        raise ValueError(f"set_name is too long for one line ({len(label)} letters): '{label[:60]}'")
    font, lines = found
    half = font.getlength(lines[0]) / 2 + 12
    middle, grid = (left + right) / 2, frames.GRIDS.get(style, 1)
    if grid > 1 and font.zoom == grid:  # large dots need a taller plate
        top, bottom = top - 2 * grid, bottom + 2 * grid
    plate = [round(v / grid) * grid for v in (middle - half, top, middle + half, bottom)]
    fill, colour = layout["label_colours"]
    alpha = int(fill[7:] or "ff", 16)
    large = Image.new("L", (image.width * 2, image.height * 2))
    ImageDraw.Draw(large).rounded_rectangle([v * 2 - k for v, k in zip(plate, (0, 0, 1, 1))],
                                            0 if grid > 1 else bottom - top, fill=alpha)
    ground = Image.new("RGBA", image.size, fill[:7])
    ground.putalpha(large.resize(image.size, Image.Resampling.BOX))
    image.alpha_composite(ground)
    words = Image.new("RGBA", image.size, colour[:7] + "00")
    _write(words, font, lines, box, colour)
    image.alpha_composite(words)


def pixels(image, size, grid, colours=72):
    """Picture on the same pixel grid as the frame, with a small palette like the games of the 32-bit years."""
    small = image.resize((size[0] // grid, size[1] // grid), Image.Resampling.BOX)
    small = small.filter(ImageFilter.UnsharpMask(1, 70, 2)).quantize(colours, dither=Image.Dither.NONE).convert("RGB")
    return small.resize(size, Image.Resampling.NEAREST)


def draw_full(card, picture, style, position, label="", pixel_picture=True):
    """Card with square corners and 2 mm of bleed on every side."""
    title, body, layout = letters(card, style, label)
    frame, b = frames.frame(style, card["rarity"], layout["tall"]), frames.BLEED
    left, top, right, bottom = layout["window"]
    out = Image.new("RGBA", frame.size, "black")
    picture = crop(picture.convert("RGB"), (right - left, bottom - top), position)
    if style in frames.GRIDS and pixel_picture:
        picture = pixels(picture, picture.size, frames.GRIDS[style])
    out.paste(picture, (left + b, top + b))
    out.alpha_composite(frame)
    alpha = title.getchannel("A")
    if layout.get("name_glow"):  # neon letters light up what is behind them
        for radius, power in ((9, 1.1), (3, .8)):
            light = Image.new("RGBA", frames.SIZE, frames.look(style, card["rarity"])["light"])
            light.putalpha(alpha.filter(ImageFilter.GaussianBlur(radius)).point(lambda a: min(int(a * power), 255)))
            out.alpha_composite(light, (b, b))
    elif style not in frames.GRIDS:
        shadow = Image.new("RGBA", frames.SIZE)
        shadow.putalpha(alpha.filter(ImageFilter.GaussianBlur(1.2)).point(lambda a: a * 6 // 10))
        out.alpha_composite(shadow, (b + 1, b + 2))
    out.alpha_composite(title, (b, b))
    out.alpha_composite(body, (b, b))
    return out.convert("RGB")


def draw(card, picture, style, position, label="", pixel_picture=True):
    """Finished 750 x 1050 RGBA card."""
    return frames.cut(draw_full(card, picture, style, position, label, pixel_picture), style in frames.GRIDS)


def back(style, text="", as_qr=False):
    """Card back, with a plate for a short text or a QR code in the middle if there is a text."""
    text = " ".join(text.split())
    if not text:
        return frames.back(style)
    grid = frames.GRIDS.get(style, 1)
    if as_qr:
        from . import qr
        code = 1 - np.pad(qr.encode(text), 4)
        left, top, right, bottom = frames.PLATES["qr"]
        module = (right - left) // len(code) // grid * grid or (right - left) // len(code)
        image = Image.fromarray(code * np.uint8(255)).resize((len(code) * module,) * 2, Image.Resampling.NEAREST)
        out = frames.back(style, "qr").copy()
        dark, light = frames.QR_COLOURS
        image = ImageOps.colorize(image, dark, light)
        out.paste(image, tuple(round((a + c - image.width) / 2 / grid) * grid for a, c in ((left, right), (top, bottom))))
        return out
    if missing := sorted({x for x in text if not x.isspace() and not _has(BODY, x)}):
        raise ValueError(f"the card fonts have no letter {' '.join(missing)} for back_text (Latin and Cyrillic only)")
    layout, box = frames.layout(style), frames.PLATES["text"]
    path = TITLES[style] if has_letters(TITLES[style], text) else BODY
    fonts = [Dots(path, dots, grid, True) for dots in range(16, 9, -1)] if grid > 1 else _sizes(path, 48, 22)
    found = _fit(text, fonts, _size(box), 4, True, True)
    if not found:
        raise ValueError(f"back_text is too long ({len(text)} letters). Use a few words, or print it as a QR code.")
    out = frames.back(style, "text").copy()
    words = Image.new("RGBA", out.size)
    _write(words, *found, box, layout["name_colour"], layout["name_edge"], 2, "center",
           layout.get("name_weight", 0))
    out.alpha_composite(words)
    return out


def backdrop(image, rarity, style="Storybook"):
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
    light, middle, deep = (frames.rgb(c) for c in frames.look(style, rarity)["backdrop"])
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
STRENGTHS = {"light": .5, "medium": 1., "strong": 1.75}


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


def shine(card, style, count=36, strength="medium"):
    """Holographic foil that moves over the card. The last frame leads back into the first."""
    power, soft = STRENGTHS[strength], Image.Resampling.NEAREST if style in frames.GRIDS else Image.Resampling.LANCZOS
    base = np.asarray(card.convert("RGBa").resize(SHINE, soft).convert("RGBA"), np.float32) / 255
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
        foil, tint = foil.clip(0, 1), (band ** 3 * .4 * light ** 2 * quiet)[..., None]
        if power != 1:
            foil, tint = (foil * power).clip(0, .95), tint * power
        foil = foil * keep[..., None]
        if style in frames.GRIDS:
            foil, tint, rainbow = (x[1::2, 1::2].repeat(2, 0).repeat(2, 1) for x in (foil, tint, rainbow))
        rgb = 1 - (1 - base[..., :3]) * (1 - foil)
        rgb = rgb * (1 - (1 - rainbow) * tint)  # white paper needs a tint
        frame = np.dstack((rgb, base[..., 3]))
        out.append(Image.fromarray((frame * 255 + .5).astype(np.uint8)))
    return out


def save_shine(loop, path, limit=3_000_000):
    """Endless animated WebP, saved again with a lower quality while it is over the limit."""
    for quality in (80, 70, 60, 50, 35, 20):
        loop[0].save(path, save_all=True, append_images=loop[1:], duration=70, loop=0, quality=quality, method=2)
        if path.stat().st_size < limit:
            break
