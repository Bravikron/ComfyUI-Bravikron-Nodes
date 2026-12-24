# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: LicenseRef-Bravikron-Assets
# Free to use, and the cards you make are yours, also to sell. Please do not sell the frame designs themselves.
# This file is not under the MIT License. Full terms: LICENSE-ASSETS.md.

"""Original card frames drawn by code: shapes become height maps, height maps are lit as wood, cloth, steel or gem.

Coordinates are card pixels (750 x 1050). Everything is painted at twice that size and reduced at the end.
The painting continues 2 mm past the card on every side for printing, cut() makes the finished card from it.
"""
from functools import lru_cache
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = (750, 1050)
STYLES = ("Storybook", "Arcane", "Cyber Neon", "Pixel Quest", "Gothic Horror", "Ocean Depths", "Wild Forest",
          "Winter Holiday")
GRIDS = {"Pixel Quest": 3}  # frames drawn in large square pixels, and the size of one
BLEED = 24  # 2 mm at 300 DPI
S = 2
W, H = (SIZE[0] + 2 * BLEED) * S, (SIZE[1] + 2 * BLEED) * S
CORNER = 36

# metal: colours of the reflected surroundings from the dark ground to the bright sky; gem: deep, body, light
RARITIES = {
    "Common": {"metal": ("#1c120c", "#4a2f1d", "#7d5434", "#a87850", "#d9ae82", "#f6dcb8"),
               "gem": ("#0c3322", "#3f9a63", "#c6f5cf"), "cloth": "#4d6b3c", "light": "#8fe0a4", 
               "backdrop": ("#f4f3d6", "#bcd3a0", "#6f9468"), "glow": 0., "pips": 1},
    "Rare": {"metal": ("#10151d", "#3c4757", "#75849a", "#a9b8ca", "#dfe9f3", "#ffffff"),
             "gem": ("#06195c", "#2a78f0", "#c4ecff"), "cloth": "#2c5b8c", "light": "#4aa0ff", 
               "backdrop": ("#eef7fb", "#a3c8e6", "#4c7fb4"), "glow": .55, "pips": 2},
    "Epic": {"metal": ("#170a24", "#46305f", "#8566a0", "#b99fce", "#ecdcf7", "#ffffff"),
             "gem": ("#2c0560", "#a03cf0", "#f3cdff"), "cloth": "#6b3a86", "light": "#b45cff", 
               "backdrop": ("#faeef8", "#cdb0e3", "#7d57a8"), "glow": .8, "pips": 3},
    "Legendary": {"metal": ("#2a1203", "#7a4309", "#c38518", "#edbb3f", "#ffe68e", "#fffbe0"),
                  "gem": ("#5c0400", "#f2420c", "#ffd95a"), "cloth": "#9c2b27", "light": "#ffb02a", 
               "backdrop": ("#fff6d8", "#f8cf7c", "#d2803a"), "glow": 1., "pips": 4},
}
LAYOUTS = {
    "Storybook": {"window": (60, 56, 690, 618), "name": (122, 623, 628, 685), "text": (98, 722, 652, 890),
                  "attack": (222, 924, 312, 992), "defense": (438, 924, 528, 992),
                  "name_colour": "#fff6df", "name_edge": "#2a170d", "text_colour": "#3a2415",
                  "number_colour": "#fff3d6", "number_edge": "#20110a",
                  "label": (200, 1019, 550, 1041), "label_colours": ("#2a170dd8", "#f4dfb4")},
    "Arcane": {"window": (54, 60, 696, 642), "name": (112, 644, 638, 708), "text": (98, 738, 652, 892),
               "attack": (232, 926, 322, 994), "defense": (428, 926, 518, 994),
               "name_colour": "#f4f1ff", "name_edge": "#0a0b14", "text_colour": "#e4e6f2",
               "number_colour": "#ffffff", "number_edge": "#07080f",
               "label": (200, 1010, 550, 1031), "label_colours": ("#0a0b14d8", "#c9cde4")},
}
RISE = {"Storybook": 22, "Arcane": 28}  # a banner for two lines grows up by this much
TALL = {"Storybook": {"window": (60, 56, 690, 596), "name": (118, 598, 632, 688)},
        "Arcane": {"window": (54, 60, 696, 614), "name": (108, 617, 642, 707)}}


# back of the card: room for a QR code or a few words
PLATES = {"qr": (243, 393, 507, 657), "text": (207, 465, 543, 585)}
QR_COLOURS = ("#17110f", "#fffaf0")
LOOKS = {}  # colours of the frames that do not use the ones from RARITIES, filled next to each frame


def look(style, rarity):
    return RARITIES[rarity] | LOOKS.get(style, {}).get(rarity, {})


def layout(style, tall=False):
    return LAYOUTS[style] | (TALL[style] if tall else {})


def rgb(colour):
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def noise(rng, shape, cell):
    """Smooth random field, about -1 to 1. cell is the size of the blobs: one number or (vertical, horizontal)."""
    cy, cx = (cell, cell) if np.isscalar(cell) else cell
    small = rng.random((max(2, int(shape[0] / cy) + 2), max(2, int(shape[1] / cx) + 2)), np.float32) * 2 - 1
    return np.asarray(Image.fromarray(small).resize(shape[::-1], Image.Resampling.BICUBIC))


def blur(field, radius):
    """Soft blur of a 0..1 field, radius in card pixels."""
    image = Image.fromarray((field.clip(0, 1) * 255).astype(np.uint8))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(radius * S)), np.float32) / 255


def shape(draw):
    """0..1 mask. draw(pen, k) paints white with coordinates already multiplied through k()."""
    image = Image.new("L", (W, H))
    draw(ImageDraw.Draw(image), lambda *points: [tuple((v + BLEED) * S for v in p) for p in points])
    return np.asarray(image, np.float32) / 255


def polygon(*points):
    return shape(lambda pen, k: pen.polygon(k(*points), fill=255))


def rounded(left, top, right, bottom, radius):
    return shape(lambda pen, k: pen.rounded_rectangle(k((left, top), (right, bottom)), radius * S, fill=255))


def ellipse(x, y, rx, ry=None):
    ry = rx if ry is None else ry
    return shape(lambda pen, k: pen.ellipse(k((x - rx, y - ry), (x + rx, y + ry)), fill=255))


def stroke(points, start, end=None):
    """Line of round dabs whose width goes from start to end."""
    end = start if end is None else end
    points = np.asarray(points, np.float32)
    steps = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    along = np.arange(0, steps[-1], .6)
    xs, ys = (np.interp(along, steps, points[:, i]) for i in (0, 1))
    radii = np.interp(along, (0, steps[-1]), (start / 2, end / 2))

    def paint(pen, k):
        for x, y, r in zip(xs, ys, radii):
            pen.ellipse(k((x - r, y - r), (x + r, y + r)), fill=255)
    return shape(paint)


def mirror(mask):
    return np.maximum(mask, mask[:, ::-1])


def spiral(x, y, radius, start, turns, flip=1):
    """Points of a scroll that starts on the outside and curls in."""
    t = np.linspace(0, 1, 90)
    angle = start + flip * turns * 2 * pi * t
    r = radius * (1 - t) ** .8 + 1.5
    return np.stack([x + r * np.cos(angle), y + r * np.sin(angle)], 1)


def box_of(mask, margin=0):
    rows, columns = np.flatnonzero(mask.max(1) > .01), np.flatnonzero(mask.max(0) > .01)
    m = int(margin * S)
    return (slice(max(rows[0] - m, 0), min(rows[-1] + 1 + m, H)),
            slice(max(columns[0] - m, 0), min(columns[-1] + 1 + m, W)))


def height(mask, bevel, power=2.):
    """Rounded edge of the given width in card pixels, flat inside."""
    from scipy.ndimage import distance_transform_edt
    depth = distance_transform_edt(np.pad(mask > .5, 1))[1:-1, 1:-1].astype(np.float32) / S
    t = 1 - (depth / bevel).clip(0, 1)
    return bevel * (1 - t ** power) ** (1 / power)


def normals(field, soft=1.2):
    from scipy.ndimage import gaussian_filter
    gy, gx = np.gradient(gaussian_filter(field * S, soft))
    n = np.dstack((-gx, -gy, np.ones_like(gx)))
    return n / np.linalg.norm(n, axis=2, keepdims=True)


LIGHT = np.array([-.42, -.62, .66], np.float32)
LIGHT /= np.linalg.norm(LIGHT)
HALF = (LIGHT + [0, 0, 1]) / np.linalg.norm(LIGHT + [0, 0, 1])


def matte(colour, normal, shine=0., gloss=18):
    """Painted wood, cloth or paper."""
    light = .42 + .88 * (normal @ LIGHT).clip(0, 1)
    out = colour * light[..., None]
    if shine:
        out = out + (shine * (normal @ HALF).clip(0, 1) ** gloss)[..., None]
    return out


def metal(tones, normal, rng, rough=.025, dark=1.):
    """Reflection of a simple studio: dark ground, a dark horizon band and a bright sky."""
    n = normal
    up = -(2 * n[..., 2] * n[..., 1]) * .8 - (2 * n[..., 2] * n[..., 0]) * .5
    up = up + noise(rng, up.shape, (90, 260)) * .16 + noise(rng, up.shape, (3, 40)) * rough
    stops = (-1., -.5, -.12, .18, .55, .95)
    colours = np.stack([rgb(c) for c in tones])
    out = np.dstack([np.interp(up, stops, colours[:, c]) for c in range(3)]).astype(np.float32)
    out += ((n @ HALF).clip(0, 1) ** 60 * .28)[..., None] * colours[5]
    return out * dark


class Canvas:
    def __init__(self):
        self.colour = np.zeros((H, W, 3), np.float32)  # premultiplied
        self.alpha = np.zeros((H, W), np.float32)

    def put(self, colour, mask, where=(slice(None), slice(None))):
        if mask.shape == (H, W) and where == (slice(None), slice(None)):  # only the part that is covered
            rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
            if not len(rows):
                return
            where = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
            mask, colour = mask[where], colour[where] if getattr(colour, "shape", ())[:2] == (H, W) else colour
        mask = mask.clip(0, 1)
        self.colour[where] = self.colour[where] * (1 - mask[..., None]) + colour * mask[..., None]
        self.alpha[where] = self.alpha[where] * (1 - mask) + mask

    def shadow(self, mask, x=3, y=5, radius=5, strength=.6):
        where = box_of(mask, radius * 3 + max(abs(x), abs(y)))
        down, right = int(y * S), int(x * S)
        soft = np.roll(blur(mask[where], radius), (down, right), (0, 1))
        for part, step in ((soft, down), (soft.T, right)):  # nothing comes in from the other side
            if step:
                part[slice(None, step) if step > 0 else slice(step, None)] = 0
        self.put(rgb("#0a0508"), soft * strength, where)

    def glow(self, mask, colour, radius, strength):
        """Light added on top of what is there."""
        if strength <= 0:
            return
        where = box_of(mask, radius * 3)
        light = (blur(mask[where], radius) * strength).clip(0, 1)
        self.colour[where] = 1 - (1 - self.colour[where].clip(0, 1)) * (1 - colour * light[..., None])
        self.alpha[where] = 1 - (1 - self.alpha[where]) * (1 - light * .8)

    def metal(self, mask, bevel, tones, rng, soft=1.2, rough=.025, dark=1., power=2., drop=True):
        if drop:
            self.shadow(mask, 2, 4, 3.5, .65)
        where = box_of(mask, 2)
        field = height(mask[where], bevel, power)
        self.put(metal(tones, normals(field, soft), rng, rough, dark), mask[where], where)

    def engrave(self, mask, depth=.5):
        """Cut a line into whatever is there: dark upper edge, light lower edge."""
        where = box_of(mask, 4)
        m = mask[where]
        lit = np.roll(m, (S, S), (0, 1)) * (1 - m)
        self.colour[where] *= 1 - (m * depth)[..., None]
        self.colour[where] += (lit * depth * .35)[..., None]

    def trim(self, mask, at, width=1.6):
        """Engraved line that follows the outline of a shape."""
        where = box_of(mask, 4)
        depth = height(mask[where], 60, 1.)
        line = np.zeros_like(mask)
        line[where] = (depth > at) & (depth < at + width)
        self.engrave(line, .55)

    def image(self):
        data = np.dstack((self.colour.clip(0, self.alpha[..., None]), self.alpha)).clip(0, 1)
        half = data.reshape(H // S, S, W // S, S, 4).mean((1, 3))
        half[..., :3] /= np.maximum(half[..., 3:], 1e-4)
        return Image.fromarray((half.clip(0, 1) * 255 + .5).astype(np.uint8), "RGBA")


def gem(canvas, x, y, rx, ry, tones, sides=8, turn=0.):
    """Cut stone: a flat table, a crown of facets and light collected at the lower right."""
    top, left = y + BLEED, x + BLEED
    where = (slice(int((top - ry - 2) * S), int((top + ry + 2) * S)),
             slice(int((left - rx - 2) * S), int((left + rx + 2) * S)))
    yy, xx = np.mgrid[where].astype(np.float32)
    u, v = (xx / S - left) / rx, (yy / S - top) / ry
    angle = np.arctan2(v, u) + turn
    slice_ = 2 * pi / sides
    corner = np.abs((angle % slice_) - slice_ / 2)
    r = np.hypot(u, v) / (np.cos(slice_ / 2) / np.cos(corner))  # distance to the polygon edge, 1 = edge
    sector = np.floor(angle / slice_)
    split = np.where((angle % slice_) > slice_ / 2, 1, 0)
    middle = (sector + .25 + .5 * split) * slice_ - turn
    lit = -np.cos(middle) * .5 - np.sin(middle) * .75
    flicker = np.sin(sector * 12.9 + split * 4.1) * .18
    table, girdle = r < .56, r > .84
    level = np.where(girdle, .34 + lit * .45 + flicker, .44 + lit * .55 - flicker)
    level = np.where(table, .34 + (u * .5 + v * .75) * .9 + .1 * np.sin(sector * 7), level)
    deep, body, light = (rgb(c) for c in tones)
    level = level.clip(0, 1)[..., None]
    colour = np.where(level < .5, deep + (body - deep) * level * 2, body + (light - body) * (level - .5) * 2)
    edge = np.exp(-((r - .56) / .03) ** 2) * .4 + np.exp(-((r - .95) / .03) ** 2) * .25
    colour = colour + edge[..., None] * light
    star = np.exp(-(((u + .3) / .2) ** 2 + ((v + .36) / .1) ** 2)) * .95
    colour = colour + star[..., None]
    canvas.put(colour, ((1 - r) * rx * .7 + .5).clip(0, 1), where)


def leaf(canvas, x, y, length, angle, colour, width=.42, seed=0):
    """Painted leaf with a vein, a light and a dark half and a soft shadow."""
    reach = int((length + 8) * S)
    cx, cy = int((x + BLEED) * S), int((y + BLEED) * S)
    where = (slice(max(cy - reach, 0), min(cy + reach, H)), slice(max(cx - reach, 0), min(cx + reach, W)))
    yy, xx = np.mgrid[where].astype(np.float32) / S - BLEED
    c, s = cos(angle), sin(angle)

    def body(dx, dy):
        a, b = ((xx - x - dx) * c + (yy - y - dy) * s) / length, (-(xx - x - dx) * s + (yy - y - dy) * c) / length
        b = b + .12 * np.sin(a * pi)
        half = width / 2 * np.sin(pi * a.clip(0, 1) ** .8).clip(0, 1) ** .9
        return a, b, ((half - np.abs(b)) * length * 1.6 + .3).clip(0, 1) * ((a > 0) & (a < 1)), half
    canvas.put(rgb("#120a06"), blur(body(2.5, 4)[2], 2) * .55, where)
    a, b, mask, half = body(0, 0)
    side = np.where(b * (c * .6 + .8 * (c >= 0) - .4) < 0, 1., 0.)
    rel = np.abs(b) / np.maximum(half, 1e-3)
    tone = .72 + .34 * side + .16 * a - .22 * rel ** 3
    veins = (np.sin((a * 9 - np.abs(b) * 14) * pi) > .86) * .1
    tone = tone - veins + noise(np.random.default_rng(seed), a.shape, 9) * .07
    out = rgb(colour) * tone[..., None]
    out = out + (np.exp(-(b * length / .9) ** 2) * .28 * (a < .93))[..., None] * rgb("#fff0b8")
    canvas.put(out, mask, where)


def ball(canvas, x, y, radius, colour, drop=True):
    """Berry, bead or rivet."""
    m = int((radius + 6) * S)
    cx, cy = int((x + BLEED) * S), int((y + BLEED) * S)
    where = (slice(max(cy - m, 0), max(min(cy + m, H), 0)), slice(max(cx - m, 0), max(min(cx + m, W), 0)))
    yy, xx = np.mgrid[where].astype(np.float32) / S - BLEED
    u, v = (xx - x) / radius, (yy - y) / radius
    if drop:
        far = np.hypot(u - .25, v - .4)
        canvas.put(rgb("#0c0605"), ((1.5 - far) / .8).clip(0, 1) * .5, where)
    r = np.hypot(u, v)
    n = np.dstack((u, v, np.sqrt((1 - r * r).clip(0, 1))))
    tone = .35 + .85 * (n @ LIGHT).clip(0, 1) + .18 * np.exp(-((r - .82) / .15) ** 2) * (u + v > .2)
    out = rgb(colour) * tone[..., None] + ((n @ HALF).clip(0, 1) ** 45 * .9)[..., None]
    canvas.put(out, ((1 - r) * radius * S + .5).clip(0, 1), where)


def flower(canvas, x, y, radius, colour, turn=0.):
    for i in range(5):
        leaf(canvas, x, y, radius, turn + i * 2 * pi / 5, colour, .85, i)
    ball(canvas, x, y, radius * .3, "#e8a93a", False)


def sword(x, y, size, angle=-pi / 4):
    """Blade, guard and grip masks around a centre point."""
    c, s = cos(angle), sin(angle)

    def turn(*points):
        return [(x + (a * c - b * s) * size, y + (a * s + b * c) * size) for a, b in points]
    blade = polygon(*turn((-.28, -.13), (.7, -.13), (1, 0), (.7, .13), (-.28, .13)))
    grip = polygon(*turn((-.42, -.36), (-.26, -.36), (-.26, .36), (-.42, .36)))
    grip = np.maximum(grip, polygon(*turn((-.8, -.07), (-.4, -.07), (-.4, .07), (-.8, .07))))
    end = turn((-.88, 0))[0]
    return np.maximum(np.maximum(blade, grip), ellipse(*end, size * .13))


def shield(x, y, size):
    t = np.linspace(0, 1, 24)
    right = [(x + size * .78 * (1 - a ** 2.6), y - size * .5 + size * 1.45 * a) for a in t]
    left = [(2 * x - a, b) for a, b in right[::-1]]
    return polygon((x, y - size * .92), (x + size * .4, y - size * .72), (x + size * .78, y - size * .74), *right,
                   *left, (x - size * .78, y - size * .74), (x - size * .4, y - size * .72))


@lru_cache(1)
def outline():
    """Alpha of the finished card, and the light on its rounded edge."""
    large = Image.new("L", (SIZE[0] * S, SIZE[1] * S))
    ImageDraw.Draw(large).rounded_rectangle((0, 0, SIZE[0] * S - 1, SIZE[1] * S - 1), CORNER * S, fill=255)
    mask = np.asarray(large, np.float32) / 255
    light = (.42 + .88 * (normals(height(mask, 11)) @ LIGHT).clip(0, 1)) / (.42 + .88 * LIGHT[2])
    small = [x.reshape(SIZE[1], S, SIZE[0], S).mean((1, 3)) for x in (mask, light)]
    return Image.fromarray((small[0] * 255 + .5).astype(np.uint8)), small[1][..., None].astype(np.float32)


def cut(full, flat=False):
    """Finished 750 x 1050 RGBA card with rounded corners from a picture with bleed.

    flat is for frames made of large pixels: no light on the edge, and the corners are steps on the same grid.
    """
    alpha, light = outline()
    if flat:
        grid, light = max(GRIDS.values()), 1.
        steps = Image.new("L", (SIZE[0] // grid, SIZE[1] // grid))
        ImageDraw.Draw(steps).rounded_rectangle((0, 0, steps.width - 1, steps.height - 1), CORNER // grid, fill=255)
        alpha = steps.resize(SIZE, Image.Resampling.NEAREST)
    inner = np.asarray(full.convert("RGB").crop((BLEED, BLEED, BLEED + SIZE[0], BLEED + SIZE[1])), np.float32)
    card = Image.fromarray((inner * light).clip(0, 255).round().astype(np.uint8)).convert("RGBA")
    card.putalpha(alpha)
    return card


def wood(rng, colours, normal, ring=1.):
    """Painted wood: bent growth rings, fine fibres and visible brush dabs."""
    shape_ = normal.shape[:2]
    field = noise(rng, shape_, (620, 190)) * 1.1 + noise(rng, shape_, (300, 70)) * .3
    field = field + np.linspace(0, 3.2 * shape_[1] / W, shape_[1], dtype=np.float32)[None]
    phase = (field * 5.5 * ring) % 1  # every ring is soft on one side and sharp on the other
    rings = np.where(phase < .86, phase / .86, (1 - phase) / .14)
    fine = noise(rng, shape_, (200, 4)) * .5 + noise(rng, shape_, (70, 2.5)) * .5
    dabs = noise(rng, shape_, (90, 22))
    t = (.62 - .34 * rings + .2 * fine + .24 * dabs).clip(0, 1)[..., None]
    a, b, c = (rgb(x) for x in colours)
    colour = np.where(t < .5, a + (b - a) * t * 2, b + (c - b) * (t - .5) * 2)
    colour = colour * (1 + .14 * noise(rng, shape_, 420))[..., None]
    return matte(colour, normal, .1, 14)


def _arch(inset, rise=0):
    """Storybook window: straight sides that flow into a low arch."""
    left, top, right, bottom = 62 + inset, 58 + inset, 688 - inset, 616 - rise - inset
    middle, spring = (left + right) / 2, 212
    t = np.linspace(0, pi, 120)
    return polygon((left, bottom), *[(middle - (right - left) / 2 * np.sign(cos(a)) * abs(cos(a)) ** .8,
                                      spring - (spring - top) * sin(a) ** .8) for a in t], (right, bottom))


def _storybook_board(canvas, rng):
    grain = noise(rng, (H, W), (260, 5)) * .22 + noise(rng, (H, W), (120, 14)) * .3
    canvas.put(wood(rng, ("#57290f", "#94541f", "#cf8c42"), normals(grain)), np.ones((H, W), np.float32))
    groove = rounded(17, 17, 733, 1033, 24) - rounded(20, 20, 730, 1030, 21)
    canvas.engrave(groove, .6)


GREENS = ("#5d7f38", "#7c9a42", "#46692f", "#8fa84d")
WARM = ("#c9762b", "#b5502a", "#d79a35")


def _spray(canvas, x, y, angle, size, rng, count=7, colours=GREENS):
    """Bunch of leaves that fans out from one point."""
    for i in np.argsort(-np.abs(np.linspace(-1, 1, count))):
        turn = np.linspace(-1.15, 1.15, count)[i] + rng.normal(0, .08)
        length = size * (1 - .32 * abs(turn) / 1.15) * rng.uniform(.9, 1.1)
        leaf(canvas, x, y, length, angle + turn, colours[int(rng.integers(len(colours)))], .44, int(i))


def _vine(canvas, points, rng, size=24, gap=30, colours=GREENS):
    points = np.asarray(points, np.float32)
    stem = stroke(points, 4.5, 2.5)
    canvas.shadow(stem, 2, 3, 2, .6)
    where = box_of(stem, 2)
    canvas.put(matte(rgb("#6b5a2a"), normals(height(stem[where], 2.2))), stem[where], where)
    steps = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    for i, at in enumerate(np.arange(gap / 2, steps[-1], gap)):
        x, y = (np.interp(at, steps, points[:, k]) for k in (0, 1))
        ahead = [np.interp(at + 3, steps, points[:, k]) for k in (0, 1)]
        angle = np.arctan2(ahead[1] - y, ahead[0] - x) + (.85 if i % 2 else -.85)
        leaf(canvas, x, y, size * rng.uniform(.85, 1.15), angle, colours[int(rng.integers(len(colours)))], .5, i)


def _parchment(canvas, rng, left, top, right, bottom):
    t = np.linspace(0, 1, 160)
    rough = [np.interp(t, np.linspace(0, 1, 70), rng.normal(0, 1.5, 70)) for _ in range(4)]
    points = [*zip(left + (right - left) * t, top + rough[0]), *zip(right + rough[1], top + (bottom - top) * t),
              *zip(right - (right - left) * t, bottom + rough[2]), *zip(left + rough[3], bottom - (bottom - top) * t)]
    sheet = polygon(*points)
    canvas.shadow(sheet, 2, 5, 6, .7)
    where = box_of(sheet, 2)
    m = sheet[where]
    fibre = noise(rng, m.shape, 5) * .3 + noise(rng, m.shape, (3, 30)) * .3 + noise(rng, m.shape, 60) * .8
    colour = rgb("#f2dfb4") * (1 + .045 * fibre)[..., None]
    edge = 1 - (height(m, 26, 1.) / 26)
    colour = colour * (1 - edge ** 2.2 * .42)[..., None] + (rgb("#c08a45") - colour) * (edge ** 3 * .45)[..., None]
    canvas.put(matte(colour, normals(height(m, 3) + fibre * .5)), m, where)


def _banner(canvas, rng, colour, tones, rise):
    """Cloth name ribbon with folded ends."""
    cloth = rgb(colour)

    def piece(mask, dark, folds):
        canvas.shadow(mask, 2, 6, 6, .65)
        where = box_of(mask, 2)
        m = mask[where]
        x = np.linspace(-1, 1, m.shape[1], dtype=np.float32)[None]
        waves = folds * np.sin(x * 9 + .6) + .5 * noise(rng, m.shape, (80, 50))
        weave = noise(rng, m.shape, 2.5) * .1 + noise(rng, m.shape, (2, 40)) * .1
        shade = dark * (1 + .13 * waves + weave * .5)
        canvas.put(matte(cloth * shade[..., None], normals(height(m, 5) + weave + waves * 2), .1, 10), m, where)

    up = rise / 2
    tail = polygon((22, 640 - up), (112, 628 - up), (112, 704), (22, 716), (46, 678 - up / 2))
    piece(mirror(tail), .72, .4)
    fold = polygon((80, 702), (112, 702), (112, 720))
    piece(mirror(fold), .35, 0)
    t = np.linspace(0, 1, 60)
    low = 4 if rise else 0
    front = ([(80 + 590 * a, 612 - rise - 9 * sin(pi * a)) for a in t],
             [(670 - 590 * a, 702 + low - 9 * sin(pi * a)) for a in t])
    piece(polygon(*front[0], *front[1]), 1., 1.)
    for offset in (6 - rise, 85 + low):
        line = stroke([(83 + 584 * a, 611 + offset - 9 * sin(pi * a)) for a in t], 2.6)
        canvas.metal(line, 1.3, tones, rng, .8, drop=False)


def _stats(canvas, rng, tones, wells, icons, enamel):
    """Dark enamel wells with a relief sword and shield."""
    for well in wells:
        where = box_of(well, 2)
        m = well[where]
        depth = height(m, 14)
        colour = rgb(enamel) * (.5 + depth / 14 * .75)[..., None]
        canvas.put(matte(colour, normals(-depth * .5), .12, 20), m, where)
    for icon in icons:
        canvas.metal(icon, 3.2, tones, rng, .9, rough=.02)


def _storybook(rarity, rise):
    look = RARITIES[rarity]
    tones, stones = look["metal"], look["gem"]
    light = rgb(look["light"])
    rng = np.random.default_rng(11)
    canvas = Canvas()
    _storybook_board(canvas, rng)

    for x, flip in ((40, 1), (710, -1)):  # painted vines on the side rails
        y = np.linspace(985, 235, 160)
        _vine(canvas, np.stack([x + flip * 8 * np.sin(y / 34) - flip * 6, y], 1), rng, 31, 25)

    moulding, opening = _arch(-24, rise), _arch(0, rise)
    ring = moulding - _arch(-7, rise)
    canvas.shadow(moulding, 0, 4, 7, .7)
    where = box_of(ring, 2)
    carve = height(ring[where], 9)
    canvas.put(wood(rng, ("#6b3716", "#b06c2f", "#e4ab60"), normals(carve * 1.25), .5), ring[where], where)
    rim = _arch(-8, rise) - opening
    canvas.metal(rim, 4, tones, rng, 1.)
    where = box_of(opening)
    hole = opening[where]
    canvas.colour[where] *= 1 - hole[..., None]
    canvas.alpha[where] *= 1 - hole
    inner = (blur(1 - opening, 9)[where] * 1.5).clip(0, 1) * hole
    canvas.put(rgb("#1a0c06"), inner * .75, where)
    canvas.glow(rim, light, 14, look["glow"])
    canvas.glow(rim, light, 5, look["glow"] * .8)
    canvas.metal(rim, 4, tones, rng, 1., drop=False)

    for side in (1, -1):  # leaves, berries and flowers in the arch corners
        def at(x):
            return 375 + side * (x - 375)

        def turn(a):
            return a if side == 1 else pi - a
        _spray(canvas, at(58), 66, turn(.8), 104, rng, 11)
        _spray(canvas, at(56), 64, turn(.8), 66, rng, 7, WARM)
        for x, y in ((132, 72), (146, 62), (147, 80), (60, 138), (48, 150), (64, 156)):
            ball(canvas, at(x), y, 7.5, "#b3261e")
        flower(canvas, at(66), 76, 27, "#fbf0dc", .3 * side)
        flower(canvas, at(100), 52, 17, "#f3cfc0", .9 * side)

    if look["pips"] > 2:  # crest on top of the arch
        scroll = np.maximum(stroke(spiral(420, 45, 21, pi, 1.15), 8, 3), stroke([(375, 62), (400, 58), (425, 66)], 9, 4))
        if look["pips"] > 3:
            scroll = np.maximum.reduce([scroll, stroke(spiral(466, 52, 16, pi, 1.1, -1), 7, 3),
                                        stroke([(425, 66), (470, 68), (520, 88)], 5, 2)])
        canvas.metal(mirror(scroll), 4, tones, rng, .9)
        canvas.metal(ellipse(375, 48, 27), 6, tones, rng, 1.)
        canvas.glow(ellipse(375, 48, 21), light, 14, look["glow"])
        gem(canvas, 375, 48, 20, 20, stones, 6)
    _parchment(canvas, rng, 82, 690, 668, 902)
    _banner(canvas, rng, look["cloth"], tones, rise)

    for side in (1, -1):
        base = 375 + side * (84 - 375)
        _spray(canvas, base, 968, -1.0 if side == 1 else pi + 1.0, 66, rng, 7)
        _spray(canvas, base - side * 4, 974, -.7 if side == 1 else pi + .7, 38, rng, 4, WARM)
        for x, y in ((104, 948), (116, 960), (100, 964)):
            ball(canvas, 375 + side * (x - 375), y, 7, "#b3261e")
        flower(canvas, base, 976, 24, "#fbf0dc", .5 * side)

    plate = np.maximum(rounded(146, 914, 604, 1002, 40), ellipse(375, 958, 60))
    canvas.metal(plate, 8, tones, rng, 1.4)
    left_well, right_well = rounded(158, 926, 322, 990, 31), rounded(428, 926, 592, 990, 31)
    _stats(canvas, rng, tones, (left_well, right_well),
           (sword(196, 957, 33), shield(557, 957, 25)), "#2b1a16")
    if look["glow"]:  # fireflies along the rails, more for higher rarities
        sparks = np.random.default_rng(4)
        for i in range(int(look["glow"] * 26)):
            x, y = sparks.uniform(14, 52), sparks.uniform(210, 900)
            dot = ellipse(x if i % 2 else 750 - x, y, sparks.uniform(1.8, 3.4))
            canvas.glow(dot, light, 9, 5)
            canvas.glow(dot, light * .4 + .6, 1, 2)
    canvas.metal(ellipse(375, 958, 46) - ellipse(375, 958, 37), 4.5, tones, rng, 1., drop=False)
    canvas.glow(ellipse(375, 958, 42), light, 20, look["glow"])
    gem(canvas, 375, 958, 38, 38, stones, 8, .39)
    return canvas.image()


def _sign(kind, x, y, size):
    """Small neutral ornament: star, wave, moon, crystal or dots."""
    if kind == "star":
        t = np.linspace(0, 2 * pi, 16, endpoint=False)  # eight rays, so it never reads as a cross
        reach = size * np.tile((1., .42, .86, .42), 4)
        return polygon(*zip(x + reach * np.cos(t), y + reach * np.sin(t)))
    if kind == "wave":
        t = np.linspace(-1, 1, 30)
        return np.maximum.reduce([stroke(np.stack([x + t * size * .95, y + d + size * .2 * np.sin(t * 2 * pi)], 1), 2.6)
                                  for d in (-size * .5, 0, size * .5)])
    if kind == "moon":
        return (ellipse(x, y, size * .8) - ellipse(x + size * .36, y - size * .22, size * .68)).clip(0, 1)
    if kind == "crystal":
        a, b = size * .55, size
        lines = [[(x, y - b), (x + a, y - b * .4), (x + a, y + b * .4), (x, y + b), (x - a, y + b * .4),
                  (x - a, y - b * .4), (x, y - b)], [(x - a, y - b * .4), (x, y - b * .15), (x + a, y - b * .4)],
                 [(x, y - b * .15), (x, y + b)]]
        return np.maximum.reduce([stroke(p, 2) for p in lines])
    return np.maximum.reduce([ellipse(x, y + d * size, r * size) for d, r in ((-.68, .17), (0, .27), (.68, .17))])


SIGNS = ("star", "dots", "wave", "crystal", "dots", "moon", "wave")


def _octagon(inset, rise=0):
    left, top, right, bottom, cut = 56 + inset, 62 + inset, 694 - inset, 640 - rise - inset, 58 - inset * .42
    return polygon((left + cut, top), (right - cut, top), (right, top + cut), (right, bottom - cut),
                   (right - cut, bottom), (left + cut, bottom), (left, bottom - cut), (left, top + cut))


STEEL = ("#05060a", "#141722", "#272c3c", "#3d4459", "#69738f", "#b4bfd8")


def _arcane_board(canvas, rng):
    """Dark folded steel with flowing layers."""
    field = noise(rng, (H, W), (150, 330)) * 1.3 + noise(rng, (H, W), 95) * .55 + noise(rng, (H, W), 34) * .12
    layers = np.sin(field * 22)
    fine = noise(rng, (H, W), 3) * .06
    canvas.put(metal(STEEL, normals(layers * .3 + fine, 1.1), rng, .03, .78), np.ones((H, W), np.float32))
    canvas.colour *= (1 + .2 * layers.clip(-.6, .6))[..., None]


def _inlay(canvas, marks, colour, glow):
    """Signs filled with light. Without glow they stay visible as pale enamel."""
    canvas.engrave(marks, .8)
    canvas.glow(marks, colour, 7, .25 + .75 * glow)
    canvas.glow(marks, colour, 2.5, glow)
    where = box_of(marks, 1)
    canvas.put(colour * .72 + .22 + .06 * glow, marks[where] * .95, where)


def _arcane(rarity, rise):
    look = RARITIES[rarity]
    tones, stones, power = look["metal"], look["gem"], look["glow"]
    light = rgb(look["light"])
    rng = np.random.default_rng(23)
    canvas = Canvas()
    _arcane_board(canvas, rng)
    edge = rounded(13, 13, 737, 1037, 25) - rounded(18, 18, 732, 1032, 20)
    canvas.metal(edge, 2.5, tones, rng, .8)
    marks = np.zeros((H, W), np.float32)
    for i, y in enumerate(range(222, 588 - int(rise), 44)):
        sign = _sign(SIGNS[i % 7], 30, y, 12)
        marks = np.maximum(marks, mirror(sign))
    _inlay(canvas, marks, light, power)

    opening = _octagon(0, rise)
    canvas.metal(_octagon(-14, rise), 7, STEEL, rng, 1.2, .06, 1.25)
    rim = _octagon(-7, rise) - opening
    canvas.metal(rim, 3.5, tones, rng, .9)
    where = box_of(opening)
    hole = opening[where]
    canvas.colour[where] *= 1 - hole[..., None]
    canvas.alpha[where] *= 1 - hole
    canvas.put(rgb("#04050c"), (blur(1 - opening, 10)[where] * 1.5).clip(0, 1) * hole * .8, where)
    canvas.glow(rim, light, 14, power)
    canvas.glow(rim, light, 5, power * .7)
    canvas.metal(rim, 3.5, tones, rng, .9, drop=False)

    claw = polygon((28, 62), (62, 28), (190, 28), (150, 44), (124, 46), (112, 72), (92, 92), (66, 104), (46, 132),
                   (44, 150), (28, 190))
    canvas.metal(mirror(claw), 9, tones, rng, 1.2, power=1.3)
    inner = polygon((38, 68), (68, 38), (126, 38), (104, 62), (82, 82), (58, 96), (38, 130))
    canvas.metal(mirror(inner), 5, STEEL, rng, 1., drop=False)
    for x in (64, 686):
        gem(canvas, x, 64, 10, 10, stones, 4)

    text = polygon((78, 712), (672, 712), (690, 730), (690, 884), (668, 906), (82, 906), (60, 884), (60, 730))
    canvas.metal(text, 5, tones, rng, 1.)
    slate = polygon((84, 716), (666, 716), (684, 734), (684, 881), (664, 900), (86, 900), (66, 881), (66, 734))
    where = box_of(slate, 1)
    m = slate[where]
    depth = height(m, 18)
    colour = rgb("#1a1e30") * (.55 + .55 * depth / 18 + .09 * noise(rng, m.shape, 50))[..., None]
    canvas.put(matte(colour, normals(noise(rng, m.shape, 6) * .3 - depth * .3), .05), m, where)
    circles = np.maximum.reduce([ellipse(375, 808, r) - ellipse(375, 808, r - 1.6) for r in (74, 82, 150, 156, 232)]
                                + [_sign(SIGNS[i % 6], 375 + 116 * cos(a), 808 + 116 * sin(a), 12)
                                   for i, a in enumerate(np.linspace(0, 2 * pi, 13)[:-1])])
    canvas.put(light * .5 + .15, circles * slate * .16)

    foot = polygon((28, 1022), (28, 940), (44, 960), (52, 984), (80, 1000), (140, 1006), (176, 1022))
    canvas.metal(mirror(foot), 8, tones, rng, 1.1, power=1.3)
    canvas.trim(mirror(foot), 10)
    top, tip = 632 - rise, 676 - rise / 2
    blade = polygon((22, tip), (74, top), (676, top), (728, tip), (676, 720), (74, 720))
    canvas.metal(blade, 8, tones, rng, 1.1, power=1.4)
    plate = polygon((44, tip), (82, top + 10), (668, top + 10), (706, tip), (668, 710), (82, 710))
    canvas.metal(plate, 4, STEEL, rng, 1.2, .12, .8, drop=False)
    for x in (72, 678):
        gem(canvas, x, tip, 11, 14, stones, 4)

    wing = np.maximum.reduce([polygon((375 - 24, 40 + k * 9), (375 - 170 + k * 34, 22 + k * 17),
                                      (375 - 118 + k * 30, 34 + k * 17), (375 - 24, 62 + k * 10))
                              for k in range(min(look["pips"], 3))])
    canvas.metal(mirror(wing), 5, tones, rng, 1., power=1.3)
    setting = polygon((375, 12), (413, 58), (375, 116), (337, 58))
    canvas.metal(setting, 8, tones, rng, 1.1, power=1.3)
    canvas.glow(polygon((375, 26), (402, 59), (375, 102), (348, 59)), light, 15, power)
    gem(canvas, 375, 62, 29, 41, stones, 4)

    bar = polygon((96, 960), (170, 934), (580, 934), (654, 960), (580, 986), (170, 986))
    canvas.metal(bar, 7, STEEL, rng, 1.1, .1, 1.3)

    def hexagon(x, y, rx, ry):
        return polygon((x - rx, y), (x - rx + 26, y - ry), (x + rx - 26, y - ry), (x + rx, y), (x + rx - 26, y + ry),
                       (x - rx + 26, y + ry))
    canvas.metal(np.maximum(hexagon(247, 960, 98, 46), hexagon(503, 960, 98, 46)), 7, tones, rng, 1.1, power=1.4)
    _stats(canvas, rng, tones, (hexagon(247, 960, 87, 38), hexagon(503, 960, 87, 38)),
           (sword(203, 959, 33), shield(549, 959, 25)), "#191c2e")
    for i in range(look["pips"]):
        gem(canvas, 375 + (i - (look["pips"] - 1) / 2) * 15, 960, 6.5, 11, stones, 4)
    return canvas.image()


def _plate(canvas, plate, tones, rng, colour):
    """Raised plate in the middle of a back, for a QR code or a few words."""
    left, top, right, bottom = PLATES[plate]
    grow = 14 if plate == "qr" else 22
    canvas.metal(rounded(left - grow - 11, top - grow - 11, right + grow + 11, bottom + grow + 11, 26), 7, tones, rng, 1.)
    inside = rounded(left - grow, top - grow, right + grow, bottom + grow, 16)
    where = box_of(inside, 2)
    depth = height(inside[where], 10)
    colour = rgb(QR_COLOURS[1] if plate == "qr" else colour)
    grain = noise(rng, depth.shape, (60, 4)) * .04 * (plate != "qr")
    canvas.put(matte(colour * (.86 + .02 * depth + grain)[..., None], normals(-depth * .4)), inside[where], where)


def _first_back(style, plate):
    """Backs of the Storybook and Arcane frames."""
    look = RARITIES["Legendary"]
    tones, stones = look["metal"], RARITIES["Common" if style == "Storybook" else "Epic"]["gem"]
    light = rgb(RARITIES["Common" if style == "Storybook" else "Epic"]["light"])
    rng = np.random.default_rng(31)
    canvas = Canvas()

    def star(points, outer, inner, turn=0.):
        return polygon(*[(375 + (outer if i % 2 == 0 else inner) * sin(turn + i * pi / points),
                          525 - (outer if i % 2 == 0 else inner) * cos(turn + i * pi / points))
                         for i in range(points * 2)])

    def ring(outer, inner):
        return ellipse(375, 525, outer) - ellipse(375, 525, inner)
    if style == "Storybook":
        _storybook_board(canvas, rng)
        canvas.metal(rounded(40, 40, 710, 1010, 30) - rounded(47, 47, 703, 1003, 24), 3, tones, rng, .9)
        for x, y, sx, sy in ((62, 62, 1, 1), (688, 62, -1, 1), (62, 988, 1, -1), (688, 988, -1, -1)):
            angle = np.arctan2(sy, sx)
            _spray(canvas, x, y, angle, 130, rng, 11)
            _spray(canvas, x, y, angle, 74, rng, 7, WARM)
            flower(canvas, x + sx * 14, y + sy * 14, 34, "#fbf0dc", .4)
            for a, b in ((96, 34), (110, 44), (34, 96), (44, 110)):
                ball(canvas, x + sx * a, y + sy * b, 8, "#b3261e")
        canvas.metal(ring(262, 250), 5, tones, rng, 1.)
        turn = np.linspace(0, 2 * pi, 260)
        _vine(canvas, np.stack([375 + 222 * np.cos(turn), 525 + 222 * np.sin(turn)], 1), rng, 42, 24)
        for i in range(12):
            a = i * pi / 6
            ball(canvas, 375 + 222 * cos(a), 525 + 222 * sin(a), 8, "#b3261e")
        canvas.metal(ring(190, 178), 5, tones, rng, 1.)
        canvas.metal(star(8, 168, 62), 60, tones, rng, .8, power=1.)
        scroll = np.maximum.reduce([
            stroke(spiral(423, 182, 36, pi, 1.3), 11, 4), stroke([(375 + 53 * t, 206 + 10 * t * t) for t in np.linspace(0, 1, 20)], 11, 8),
            stroke(spiral(502, 176, 27, pi, 1.2, -1), 9, 3), stroke([(428 + 150 * t, 216 - 12 * sin(t * 2 * pi) - 14 * t) for t in np.linspace(0, 1, 40)], 8, 2),
            stroke([(375, 206), (386, 150), (375, 112)], 9, 3), stroke(spiral(405, 118, 17, pi, 1.1), 7, 3)])
        scroll = mirror(scroll)
        canvas.metal(np.maximum(scroll, scroll[::-1]), 5, tones, rng, .9)
        for y in (206, 844):
            canvas.metal(ellipse(375, y, 25), 6, tones, rng, 1.)
            gem(canvas, 375, y, 18, 18, stones, 6)
    else:
        _arcane_board(canvas, rng)
        canvas.metal(rounded(40, 40, 710, 1010, 26) - rounded(46, 46, 704, 1004, 20), 3, tones, rng, .9)
        marks = np.zeros((H, W), np.float32)
        for i in range(18):
            a = i * pi / 9
            marks = np.maximum(marks, _sign(SIGNS[i % 6], 375 + 226 * sin(a), 525 - 226 * cos(a), 16))
        marks = np.maximum.reduce([marks, ring(196, 193.5), ring(256, 253.5), ring(121, 119),
                                   ring(161, 159)]
                                  + [ellipse(375 + r * cos(a), 525 + r * sin(a), d)  # small planets on two orbits
                                     for r, a, d in ((160, .8, 9), (160, 2.5, 6), (160, 3.95, 9), (160, 5.6, 6),
                                                     (120, .35, 5), (120, 2., 7), (120, 3.5, 5), (120, 5.1, 7))])
        for y in (150, 178, 206):  # rays above and below the circle
            ray = stroke([(375 - 150 + (206 - y) * 1.5, y), (375 + 150 - (206 - y) * 1.5, y)], 2.4)
            marks = np.maximum.reduce([marks, ray, ray[::-1]])
        _inlay(canvas, marks, light, 1.)
        claw = polygon((52, 52), (240, 52), (190, 70), (150, 72), (118, 118), (72, 150), (70, 190), (52, 240))
        claw = mirror(claw)
        claw = np.maximum(claw, claw[::-1])
        canvas.metal(claw, 9, tones, rng, 1.2, power=1.3)
        canvas.trim(claw, 11)
        canvas.trim(claw, 17)
        for x, y in ((74, 74), (676, 74), (74, 976), (676, 976)):
            gem(canvas, x, y, 11, 11, stones, 4)
        canvas.metal(ring(276, 262), 6, tones, rng, 1.)
        canvas.metal(star(4, 150, 46), 44, tones, rng, .8, power=1.)
        for y in (150, 900):
            canvas.metal(polygon((375, y - 62), (402, y), (375, y + 62), (348, y)), 7, tones, rng, 1., power=1.3)
            canvas.glow(ellipse(375, y, 24), light, 16, .8)
            gem(canvas, 375, y, 18, 44, stones, 4)
    if plate:
        _plate(canvas, plate, tones, rng, "#3a2015" if style == "Storybook" else "#141828")
        return canvas.image()
    canvas.metal(ellipse(375, 525, 62), 8, tones, rng, 1.)
    canvas.glow(ellipse(375, 525, 48), light, 18, .9)
    gem(canvas, 375, 525, 48, 48, stones, 8, .39)
    return canvas.image()


# ---------------------------------------------------------------------------------------------------- shared tools

FRAMES, BACKS = {"Storybook": _storybook, "Arcane": _arcane}, {}  # filled next to each frame


def distance(mask):
    """Signed distance to the edge of a shape in card pixels, negative inside."""
    from scipy.ndimage import distance_transform_edt
    inside = mask > .5
    return ((distance_transform_edt(~inside) - distance_transform_edt(inside)) / S).astype(np.float32)


def band(field, near, far):
    """Soft edged ring between two distances."""
    return ((field - near) * S + .5).clip(0, 1) * ((far - field) * S + .5).clip(0, 1)


def grid():
    """Card coordinates of every painted pixel."""
    y, x = np.mgrid[:H, :W].astype(np.float32)
    return x / S - BLEED, y / S - BLEED


def ramp(t, *stops):
    """Colour gradient: t from 0 to 1 over any number of colours."""
    colours = np.stack([rgb(c) if isinstance(c, str) else c for c in stops])
    at = np.linspace(0, 1, len(stops))
    return np.dstack([np.interp(t, at, colours[:, c]) for c in range(3)]).astype(np.float32)


def layer(draw):
    """Colour and mask painted with plain pens. draw(pen, k) uses colours with coordinates multiplied through k()."""
    image = Image.new("RGBA", (W, H))
    draw(ImageDraw.Draw(image), lambda *points: [tuple((v + BLEED) * S for v in p) for p in points])
    data = np.asarray(image, np.float32) / 255
    return data[..., :3], data[..., 3]


def smooth(points, count=120, closed=False):
    """Soft curve through the given points."""
    from scipy.interpolate import CubicSpline
    points = np.asarray(points, np.float32)
    if closed:
        points = np.vstack([points, points[:1]])
    way = np.r_[0, np.cumsum(np.maximum(np.hypot(*np.diff(points, axis=0).T), 1e-3) ** .7)]
    curve = CubicSpline(way, points, bc_type="periodic" if closed else "natural")
    return curve(np.linspace(0, way[-1], count)).astype(np.float32)


class Limb:
    """Round bar along a curve: branch, rope, tube or cane. along is the way in card pixels, side goes from -1 to 1."""

    def __init__(self, points, start, end=None, swell=None):
        from scipy.ndimage import distance_transform_edt
        end = start if end is None else end
        points = np.asarray(points, np.float32) + BLEED
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
        self.length = float(way[-1])
        steps = np.arange(0, self.length + .25, .25)
        x, y = (np.interp(steps, way, points[:, i]) * S for i in (0, 1))
        radius = np.interp(steps, (0, self.length), (start / 2, end / 2)).astype(np.float32)
        if swell is not None:
            radius = radius * swell(steps / max(self.length, 1))
        m = int((radius.max() + 3) * S)
        self.where = tuple(slice(int(min(max(v.min() - m, 0), size - 1)), int(max(min(v.max() + m, size), 1)))
                           for v, size in ((y, H), (x, W)))
        top, left = self.where[0].start, self.where[1].start
        shape_ = (max(self.where[0].stop - top, 1), max(self.where[1].stop - left, 1))
        index = np.full(shape_, -1, np.int32)
        cy, cx = np.round(y).astype(int) - top, np.round(x).astype(int) - left
        good = (cy >= 0) & (cx >= 0) & (cy < shape_[0]) & (cx < shape_[1])
        index[cy[good], cx[good]] = np.flatnonzero(good)
        if not good.any():
            self.mask = np.zeros(shape_, np.float32)
            self.along = self.side = self.height = self.mask
            return
        far, (iy, ix) = distance_transform_edt(index < 0, return_indices=True)
        nearest = index[iy, ix]
        self.radius = radius[nearest]
        yy, xx = np.mgrid[:shape_[0], :shape_[1]].astype(np.float32)
        tx, ty = np.gradient(x) if len(x) > 1 else np.ones(1), np.gradient(y) if len(y) > 1 else np.zeros(1)
        cross = (tx[nearest] * (yy + top - y[nearest]) - ty[nearest] * (xx + left - x[nearest]))
        reach = np.hypot(yy + top - y[nearest], xx + left - x[nearest]).astype(np.float32) / S
        self.side = (np.sign(cross) * reach / np.maximum(self.radius, .1)).astype(np.float32).clip(-1.5, 1.5)
        self.along = steps[nearest].astype(np.float32)
        self.mask = ((self.radius - reach) * S + .5).clip(0, 1).astype(np.float32)
        self.height = self.radius * np.sqrt((1 - self.side ** 2).clip(0, 1))

    def full(self):
        out = np.zeros((H, W), np.float32)
        out[self.where] = self.mask
        return out

    def grain(self, rng, long, wide):
        """Noise that follows the curve: long is the size along it, wide the number of stripes across."""
        field = rng.random((int(self.length / long) + 3, 2 * wide + 3), np.float32) * 2 - 1
        from scipy.ndimage import map_coordinates
        across = (np.arcsin(self.side.clip(-1, 1)) / pi + .5) * 2 * wide
        return map_coordinates(field, [self.along / long, across], order=1, mode="nearest")


def limb(canvas, points, start, end, paint, drop=.55, swell=None):
    """Draw a round bar. paint(limb) gives its colour and small bumps on the surface."""
    bar = Limb(points, start, end, swell)
    if not bar.mask.any():
        return bar
    colour, bumps, gloss = paint(bar)
    if drop:
        canvas.shadow(bar.full(), 3, 5, 4, drop)
    normal = normals(bar.height + bumps, .9)
    canvas.put(matte(colour, normal, gloss, 24), bar.mask, bar.where)
    return bar


def tube(canvas, mask, colour, power, core=.75):
    """Neon tube: a white hot line that lights up what is around it."""
    canvas.shadow(mask, 1, 3, 2.5, .8)
    canvas.glow(mask, colour, 26, .9 * power)
    canvas.glow(mask, colour, 10, .9 * power)
    canvas.glow(mask, colour, 3.5, 1.1 * power)
    where = box_of(mask, 1)
    inner = blur(mask[where], .8)[..., None] ** 2
    canvas.put(colour * (.55 + .45 * power) + (1 - colour) * inner * core * (.35 + .65 * power), mask[where], where)


def hole(canvas, opening, dark="#04050c", depth=10., strength=.8):
    """Cut the window for the picture and leave a soft shadow at its edge."""
    where = box_of(opening)
    m = opening[where]
    canvas.colour[where] *= 1 - m[..., None]
    canvas.alpha[where] *= 1 - m
    canvas.put(rgb(dark), (blur(1 - opening, depth)[where] * 1.5).clip(0, 1) * m * strength, where)


def flat(canvas, mask, colour, bevel=3., grain=0., shine=.05, rng=None, soft=1.2, drop=True):
    """Painted plate with a rounded edge. colour is a colour or a field of colours as large as the card."""
    if drop:
        canvas.shadow(mask, 2, 5, 5, .6)
    where = box_of(mask, 2)
    field = height(mask[where], bevel)
    if grain:
        field = field + noise(rng, field.shape, 5) * grain
    colour = rgb(colour) if isinstance(colour, str) else colour if colour.ndim == 1 else colour[where]
    canvas.put(matte(colour * np.ones((*field.shape, 1), np.float32), normals(field, soft), shine), mask[where], where)


def union(*masks):
    return np.maximum.reduce(masks)


# ---------------------------------------------------------------------------------------------------- Cyber Neon

LAYOUTS["Cyber Neon"] = {
    "window": (40, 112, 710, 674), "name": (58, 34, 588, 96), "text": (74, 712, 676, 876), "attack": (128, 912, 282, 992),
    "defense": (468, 912, 622, 992), "name_colour": "#ffffff", "name_edge": "#0a0d18", "text_colour": "#e6f2ff",
    "number_colour": "#ffffff", "number_edge": "#05070d", "name_align": "left", "name_weight": 1, "name_glow": True,
    "name_sizes": (46, 40), "label": (175, 1012, 575, 1034), "label_colours": ("#070a12d8", "#b9cbe0")}
RISE["Cyber Neon"] = 32
TALL["Cyber Neon"] = {"window": (40, 144, 710, 674), "name": (58, 34, 588, 128)}
LOOKS["Cyber Neon"] = {
    "Common": {"light": "#6fd8bc", "second": "#5a7f94", "glow": .4, "backdrop": ("#3f7f86", "#1f4358", "#0b1626")},
    "Rare": {"light": "#29b8ff", "second": "#2affd5", "glow": .8, "backdrop": ("#3f8fd6", "#24408e", "#0c1236")},
    "Epic": {"light": "#ff3df0", "second": "#36d6ff", "glow": .9, "backdrop": ("#c052d8", "#53289a", "#140c3a")},
    "Legendary": {"light": "#ffb01f", "second": "#ff2e63", "glow": 1., "backdrop": ("#ffa04a", "#b8285e", "#260c36")}}
GRAPHITE = ("#030409", "#0c0f1a", "#1a2030", "#2c3548", "#566480", "#a8b8d6")


def _cyber_board(canvas, rng, a, b, power):
    """Dark machined plates with seams, a mesh and thin circuit lines."""
    x, y = grid()
    brushed = noise(rng, (H, W), (2.5, 160)) * .05 + noise(rng, (H, W), 200) * .05
    tone = ramp((y / 1050 + noise(rng, (H, W), 240) * .12).clip(0, 1), "#1b2133", "#10141f", "#181c2c")
    row = np.round(y / 7)
    mesh = np.hypot((x + 4 * (row % 2)) % 8 - 4, y - row * 7) < 2.3
    tone = tone * (1 - .45 * mesh * (noise(rng, (H, W), 170) > .05))[..., None]
    canvas.put(matte(tone, normals(brushed * 3), .06), np.ones((H, W), np.float32))
    seams = union(*(stroke(p, 2.2) for p in (
        [(-24, 688), (36, 688), (60, 712)], [(774, 250), (726, 250), (712, 236)], [(-24, 330), (20, 330), (34, 344)],
        [(774, 896), (724, 896), (700, 872)], [(300, -24), (300, 14), (316, 26)], [(120, 1074), (120, 1040), (140, 1022)],
        [(630, 1074), (630, 1040), (610, 1022)], [(774, 520), (712, 520)])))
    canvas.engrave(seams, .75)
    traces, nodes = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for side in (0, 1):
        for i, (top, bottom) in enumerate(((150, 300), (180, 420), (356, 560), (596, 676), (720, 890), (760, 860))):
            px = 9 + (i % 3) * 9
            line = [(px, top), (px, bottom - 14), (px + (6 if i % 2 else -6), bottom)]
            line = [(750 - u, v + 26) for u, v in line] if side else line
            traces = union(traces, stroke(line, 1.8))
            nodes = union(nodes, ellipse(*line[0], 3.6), ellipse(*line[-1], 3.6))
    canvas.engrave(traces, .7)
    canvas.put(b * .55 + .05, traces * (.35 + .4 * power))
    canvas.glow(nodes, b, 6, .8 * power)
    canvas.put(b * .8 + .15, nodes * (.5 + .4 * power))


def _skyline(rng, left, right, base, tall, crowns=False):
    """Towers with a few lit windows, as two masks. Crowns gives every tower a stepped or a slanted top."""
    boxes, lit = [], []
    x = left
    while x < right:
        w, h = rng.uniform(16, 44), rng.uniform(.25, 1) ** 1.4 * tall
        boxes.append((x, base - h, x + w, base))
        if crowns:
            top, inset, kind = base - h, 0, rng.integers(4)
            for step in range(kind):
                inset += w * rng.uniform(.07, .14)
                boxes.append((x + inset, top - rng.uniform(9, 20), x + w - inset, top))
                top = boxes[-1][1]
            boxes.append((x + w * .5 - 1, top - rng.uniform(12, 40), x + w * .5 + 1, top))
        elif rng.random() < .35:
            boxes.append((x + w * .45, base - h - rng.uniform(8, 26), x + w * .45 + 2, base - h))
        for wy in np.arange(base - h + 6, base - 4, 8):
            for wx in np.arange(x + 4, x + w - 5, 7):
                if rng.random() < .3:
                    lit.append((wx, wy, wx + 3, wy + 3.5))
        x += w + rng.uniform(-6, 3)

    def paint(items):
        def draw(pen, k):
            for a, b, c, d in items:
                pen.rectangle(k((a, b), (c, d)), fill=255)
        return shape(draw)
    return paint(boxes), paint(lit)


def _slant(left, top, right, bottom, lean):
    return polygon((left + lean, top), (right + lean, top), (right - lean, bottom), (left - lean, bottom))


def _bolt(x, y, size):
    return polygon(*[(x + a * size, y + b * size) for a, b in (
        (.28, -1), (-.62, .14), (-.08, .14), (-.3, 1), (.62, -.24), (.08, -.24))])


def _hexagon(x, y, size, turn=0.):
    return polygon(*[(x + size * cos(turn + i * pi / 3), y + size * sin(turn + i * pi / 3)) for i in range(6)])


def _cyber(rarity, rise):
    colours = look("Cyber Neon", rarity)
    a, b, power, pips = rgb(colours["light"]), rgb(colours["second"]), colours["glow"], colours["pips"]
    rng = np.random.default_rng(41)
    canvas = Canvas()
    _cyber_board(canvas, rng, a, b, power)
    x, y = grid()
    top = 114 + rise

    # window: two large diagonal cuts, a notch on the left and a step on the right
    opening = polygon((42, top), (604, top), (708, top + 104), (708, 520), (694, 534), (694, 632), (654, 672), (178, 672),
                      (42, 536), (42, 392), (54, 380), (54, 300), (42, 288))
    far = distance(opening)
    canvas.metal(band(far, 0, 17), 6, GRAPHITE, rng, 1., .05, 1.25)
    hole(canvas, opening)
    # hazard stripes in the lower left cut
    corner = polygon((30, 562), (30, 676), (144, 676)) * (far > 24)
    stripes = ((x + y) % 24 < 12) * corner
    flat(canvas, corner, "#141824", 3, drop=False)
    canvas.put(a * (.5 + .25 * power), stripes * .85)
    # neon: the main tube follows the window, the second one answers in two corners
    tube(canvas, band(far, 6.4, 10.2), a, power)
    accent = band(far, 22, 25) * union(polygon((560, 90), (774, 90), (774, top + 210), (560, top + 60)),
                                       polygon((60, 560), (220, 700), (400, 700), (400, 720), (20, 720)))
    tube(canvas, accent * (y < 700), b, power)
    if pips > 2:  # light along the card edge, all the way round for the highest rarity
        edge = distance(polygon((9, 34), (34, 9), (690, 9), (741, 60), (741, 1016), (716, 1041), (60, 1041), (9, 990)))
        line = band(edge, -3.2, 0)
        if pips < 4:
            line = line * union(polygon((560, -24), (774, -24), (774, 300), (740, 300)), polygon((-24, 760), (10, 760), (190, 1074), (-24, 1074)))
        tube(canvas, line, b if pips < 4 else a, power)

    # name plate with cut ends
    low = 100 + rise
    name = polygon((30, 28), (612, 28), (640, 56), (612, low), (52, low), (30, low - 22))
    canvas.metal(name, 5, GRAPHITE, rng, 1., .05, 1.15)
    inner = polygon((36, 34), (609, 34), (631, 56), (608, low - 6), (55, low - 6), (36, low - 25))
    where = box_of(inner, 1)
    glass = ramp(((y - 34) / (low - 40)).clip(0, 1), "#232c46", "#0c101d", "#111729")
    glass = glass + a * (.16 * power * np.exp(-((y - low + 8) / 16) ** 2))[..., None]
    canvas.put(glass[where], inner[where], where)
    tube(canvas, stroke([(56, low - 3), (606, low - 3)], 3.2), a, power)
    for i in range(4):  # rarity cells
        cell = _slant(654 + i * 19, 36, 665 + i * 19, 84, 4)
        flat(canvas, cell, "#10131e", 2, drop=False)
        if i < pips:
            canvas.glow(cell, a, 10, .8 * power)
            canvas.put(a * .8 + .2, _slant(655.5 + i * 19, 39, 663.5 + i * 19, 81, 3.6))

    # text screen with a sleeping city behind it
    screen = polygon((30, 692), (690, 692), (720, 722), (720, 866), (690, 896), (118, 896), (96, 884), (30, 884))
    canvas.metal(screen, 5, GRAPHITE, rng, 1., .05, 1.2)
    glass = polygon((37, 699), (687, 699), (713, 725), (713, 863), (687, 889), (120, 889), (98, 877), (37, 877))
    where = box_of(glass, 1)
    towers, lit = _skyline(np.random.default_rng(8), 30, 720, 892, 150)
    tone = ramp(((y - 700) / 190).clip(0, 1), "#0b0f1d", "#0e1428", "#182040")
    tone = tone + (a * .13 * power + b * .06)[None, None] * (((y - 700) / 190).clip(0, 1) ** 2)[..., None]
    tone = tone * (1 - .5 * towers * .9)[..., None] + b * (lit * .16)[..., None]
    tone = tone * (1 - .10 * (np.floor(y * S / 3) % 2))[..., None]
    tone = tone + .035 * ((x * .8 - y + 420) % 520 < 90)[..., None]
    canvas.put(tone[where], glass[where], where)
    edges = distance(glass)
    line = band(edges, -4.5, -2.3)
    canvas.put(a * .55, line * .55)
    marks = line * union(rounded(30, 692, 92, 732, 0), rounded(650, 848, 724, 896, 0), rounded(300, 692, 340, 706, 0))
    tube(canvas, union(marks, band(edges, -5, -1.8) * marks), a, power)

    # two leaning modules and a core between them
    for left, right, lean, icon in ((44, 300, 12, _bolt(94, 951, 31)), (450, 706, -12, None)):
        block = _slant(left, 906, right, 998, lean)
        canvas.metal(block, 6, GRAPHITE, rng, 1., .05, 1.35)
        well = _slant(left + 8, 913, right - 8, 991, lean * .86)
        flat(canvas, well, "#0c1120", 6, drop=False)
        canvas.glow(_slant(left + 8, 984, right - 8, 991, lean * .1) * well, a, 12, .35 * power)
        tube(canvas, _slant(left + 16, 993.5, right - 16, 997, 0), a, power)
        if icon is None:
            icon = (_hexagon(656, 952, 30, pi / 6) - _hexagon(656, 952, 21, pi / 6)).clip(0, 1)
            icon = union(icon, _hexagon(656, 952, 11, pi / 6))
        canvas.glow(icon, a, 12, .8 * power)
        canvas.put(a * .72 + .28, icon)
    link = polygon((312, 944), (438, 944), (438, 960), (312, 960))
    canvas.metal(link, 3, GRAPHITE, rng, 1.)
    canvas.metal(_hexagon(375, 952, 56), 7, GRAPHITE, rng, 1., .05, 1.5)
    flat(canvas, _hexagon(375, 952, 45), "#0a0e19", 5, drop=False)
    turn = np.arctan2(y - 952, x - 375)
    ring = band(np.hypot(x - 375, y - 952), 31, 36) * (np.abs((turn / (2 * pi / 12)) % 1 - .5) < .36)
    canvas.glow(ring, b, 7, .8 * power)
    canvas.put(b * .75 + .2, ring * (.55 + .4 * power))
    core = _hexagon(375, 952, 21, pi / 6)
    canvas.glow(core, a, 22, power)
    canvas.glow(core, a, 8, power)
    gem(canvas, 375, 952, 22, 22, ("#%02x%02x%02x" % tuple(int(v * 60) for v in a), colours["light"], "#ffffff"), 6, .52)
    return canvas.image()


FRAMES["Cyber Neon"] = _cyber


def _cyber_back(plate):
    a, b = rgb("#ff3df0"), rgb("#36d6ff")
    rng = np.random.default_rng(43)
    canvas = Canvas()
    _cyber_board(canvas, rng, a, b, .9)
    x, y = grid()
    border = polygon((40, 40), (620, 40), (710, 130), (710, 1010), (130, 1010), (40, 920))
    edge = distance(border)
    canvas.metal(band(edge, -12, 4), 5, GRAPHITE, rng, 1., .05, 1.3)
    inside = (edge < -12) * 1.
    # two cities that share one street, the lower one stands on its head
    city = ramp(((525 - y) / 480).clip(0, 1), "#ff5aa8", "#8a2c9c", "#34186c", "#120a34", "#0a0820")
    haze = noise(rng, (H, W), (30, 260)) * .12
    city = city * (1 + haze)[..., None]
    for seed, tall, tone, window, power in ((8, 330, "#43206e", b * .5 + a * .5, .55), (12, 250, "#21124a", b, .7), (25, 150, "#0b0a1e", a, .95)):
        towers, lit = _skyline(np.random.default_rng(seed), 36, 720, 526, tall, True)
        body = rgb(tone) * (1 + .5 * ((y - 525 + tall) / tall).clip(0, 1) * (tall > 200))[..., None]
        city = city * (1 - towers)[..., None] + body * towers[..., None]
        city = city + window * (lit * towers * power)[..., None]
    beams = np.zeros((H, W), np.float32)
    for bx, lean in ((150, -70), (580, 90), (430, 30)):
        beams = np.maximum(beams, polygon((bx - 3, 525), (bx + 3, 525), (bx + lean + 34, 40), (bx + lean - 34, 40)) * ((y - 40) / 485).clip(0, 1))
    city = city + (b * .5 + a * .3) * (blur(beams, 3) * .30)[..., None]
    city = np.where((y > 525)[..., None], city[::-1, ::-1], city)
    canvas.put(city, inside)
    tube(canvas, stroke([(52, 525), (698, 525)], 3.4) * inside, b, 1.)
    tube(canvas, band(edge, -6, -2.4), a, 1.)
    accent = band(edge, 9, 12) * union(polygon((520, 0), (774, 0), (774, 300)), polygon((-24, 760), (-24, 1074), (240, 1074)))
    tube(canvas, accent, b, 1.)
    if plate:
        left, top, right, bottom = PLATES[plate]
        g = 14 if plate == "qr" else 26
        box = polygon((left - g - 12, top - g - 12), (right + g - 10, top - g - 12), (right + g + 12, top - g + 10),
                      (right + g + 12, bottom + g + 12), (left - g + 10, bottom + g + 12), (left - g - 12, bottom + g - 10))
        canvas.metal(box, 6, GRAPHITE, rng, 1., .05, 1.4)
        tube(canvas, band(distance(box), -8, -4.6), b, 1.)
        flat(canvas, rounded(left - g + 4, top - g + 4, right + g - 4, bottom + g - 4, 4),
             QR_COLOURS[1] if plate == "qr" else "#0c1122", 2, drop=False)
        return canvas.image()
    canvas.metal(_hexagon(375, 525, 142), 9, GRAPHITE, rng, 1.1, .05, 1.5)
    flat(canvas, _hexagon(375, 525, 124), "#0a0d1a", 6, drop=False)
    tube(canvas, (_hexagon(375, 525, 116) - _hexagon(375, 525, 111.5)).clip(0, 1), a, 1.)
    radius, turn = np.hypot(x - 375, y - 525), np.arctan2(y - 525, x - 375)
    ring = band(radius, 78, 86) * (np.abs((turn / (2 * pi / 24)) % 1 - .5) < .34)
    canvas.glow(ring, b, 8, .9)
    canvas.put(b * .8 + .2, ring)
    tube(canvas, _bolt(375, 525, 66), b, 1., 1.)
    return canvas.image()


BACKS["Cyber Neon"] = _cyber_back


# ---------------------------------------------------------------------------------------------------- Pixel Quest
# Everything here is counted in dots: one dot is 3 x 3 card pixels, the card is 250 x 350 dots and the bleed 8.

LAYOUTS["Pixel Quest"] = {
    "window": (51, 126, 699, 654), "name": (84, 645, 666, 708), "text": (63, 741, 687, 942), "attack": (81, 36, 192, 90),
    "defense": (558, 36, 669, 90), "name_colour": "#ffffff", "name_edge": "#1a1026", "text_colour": "#f6f0e2",
    "number_colour": "#ffffff", "number_edge": "#1a1026", "label": (150, 1008, 600, 1032),
    "label_colours": ("#1a1026", "#ffe9b8")}
RISE["Pixel Quest"] = 39
TALL["Pixel Quest"] = {"window": (51, 126, 699, 615), "name": (75, 603, 675, 708)}
LOOKS["Pixel Quest"] = {
    "Common": {"light": "#8fe06a", "backdrop": ("#bfeaf5", "#6cc0e8", "#3f86c8"),
               "sky": ("#3f86c8", "#5aa6dc", "#86c8ee", "#bfeaf5", "#e8f8f0"),
               "frame": ("#2a1a16", "#5a3a24", "#8c5e34", "#bd8a4c", "#e6bd7a"),
               "brick": ("#4a4652", "#6d6a78", "#8e8c98", "#b2b0b8"), "tab": ("#2c5a2a", "#3f7f36", "#5fa648"),
               "earth": ("#3a2418", "#5e3b22", "#7f5430", "#a07444"), "turf": ("#2c5a2a", "#4a9038", "#86c850")},
    "Rare": {"light": "#5ad0ff", "backdrop": ("#a8e4ff", "#4c94e0", "#24408e"),
             "sky": ("#141f55", "#1f3a86", "#2f62b8", "#4c9ce0", "#90dcf8"),
             "frame": ("#121a38", "#2e4a7c", "#5a86bc", "#9cc6e8", "#e6f8ff"),
             "brick": ("#1e2c56", "#304a80", "#4a6ca8", "#7098cc"), "tab": ("#173a7a", "#2458a8", "#3f86d8"),
             "earth": ("#141c40", "#22366c", "#345494", "#5480c0"), "turf": ("#1c6a8c", "#38b0d0", "#a8f4f4")},
    "Epic": {"light": "#d878ff", "backdrop": ("#f0b8f8", "#9450cc", "#3a2078"),
             "sky": ("#150a30", "#2c1458", "#522488", "#8a3cb4", "#d868c8"),
             "frame": ("#1e0c34", "#4c2478", "#8444b4", "#c084e4", "#f6d4ff"),
             "brick": ("#26163e", "#40285e", "#5e3e84", "#8460ac"), "tab": ("#4a1a78", "#7030a8", "#a04cd4"),
             "earth": ("#1c1030", "#34204e", "#523474", "#7850a0"), "turf": ("#6a2090", "#b43cc0", "#ff8cdc")},
    "Legendary": {"light": "#ffd84a", "backdrop": ("#fff0a0", "#f8a03c", "#b03a30"),
                  "sky": ("#6a1c3c", "#b03a3c", "#e8703a", "#f8b04a", "#fff0a0"),
                  "frame": ("#3a1406", "#8a4208", "#d08a14", "#f8cc3c", "#fffac0"),
                  "brick": ("#3c1420", "#64242c", "#8e3a34", "#bc5c44"), "tab": ("#7a1420", "#b02428", "#dc4a38"),
                  "earth": ("#30101c", "#5a1c20", "#8c3020", "#c05828"), "turf": ("#c04a10", "#f89020", "#ffe860")}}

BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32
SWORD = """
.............ooo
............obwo
...........obwao
..........obwao.
.........obwao..
........obwao...
.......obwao....
.oo...obwao.....
oggo.obwao......
.oygobwao.......
..oyggao........
...oygo.........
..obyygo........
.obroogyo.......
obro..ogo.......
ooo....o........"""
SHIELD = """
......oo......
..oooowwoooo..
owwwwwaawwwwwo
owrrrraarrrrao
owrrrraarrrdao
owrrryyyyrrdao
owrryyggyyrdao
owrrrggggrddao
owrrrraarrddao
.owrrraarrdao.
.owrrraarddao.
..owrraarddo..
...owraadao...
....owaaao....
.....owao.....
......oo......"""
STAR = """
.....o.....
....oyo....
....oyo....
ooooyyyoooo
oyyyywyyygo
.oyywyyygo.
..oyyyygo..
..oyyygggo.
.oyygoogggo
.oggo..oggo
..oo....oo."""
CLOUD = """
..........wwwww.............
.......wwwwwwwwww...........
......wwwwwwwwwwwww.www.....
...wwwwwwwwwwwwwwwwwwwwww...
..wwwwwwwwwwwwwwwwwwwwwwww..
.wwwwwwwbwwwwwwwwwbwwwwwwww.
wwwwbbwwwbbwwwbbbbbbwwwwbwww
bbbbbbbbbbbbbbbbbbbbbbbbbbbb
..bbbbbbbbbbbbbbbbbbbbbbbb.."""
TORCH = """
....y....
...yy....
..yywy...
..ywwyy..
.yywwwy..
.gywwyg..
..gyyg...
.ooooooo.
..obbao..
..obbao..
...obo...
...obo...
...obo...
...obo...
....o...."""
BUSH = """
......ooooo.........
....oolllhhoo.ooo...
...ollhhllllhollho..
..ollllrrllllhllllo.
.ollhllrrllllllrrlho
.olllllllllhlllrrllo
odlllrrlllllllllllld
odllllrrllllllllldd.
oddlllllldddllllddo.
.odddllddddddddddo.."""
CRYSTALS = """
........oo..........
.......owao.........
.......owbao....oo..
...oo.owwbao...owao.
..owaoowbbaao.owbao.
..owbaowbbaao.owbaao
.owwbaowbbaaoowwbaao
.owbbaowbbaaoowbbaao
.owbbaowbbaaoowbbaao
.owbbaowbbaaoowbbaao"""
CRYSTAL = """
....oo...
...owao..
..owbao..
..owbao..
.owwbaao.
.owbbaao.
.owbbaao.
.owbbaao.
.owbbaao.
..owbao..
..owaao..
...owo...
....o...."""
KEY = """
...oooo.....
..oyyyyo....
.oywooygo...
.oyo..ogo...
.oyo..ogo...
.oygooggo...
..oygggo....
...oygo.....
...oygo.....
...oygooo...
...oygyygo..
...oygooo...
...oygyygo..
...oyoooo...
....oo......"""
COIN = """
...oooooo...
..oywwyygo..
.oywyyyyggo.
oywyyggyyggo
oyyygooyyygo
oyyygoyyyygo
oyyyyooyyygo
oyyygooyyygo
oyygyyyyyggo
.oyyyyyyggo.
..ogyyggoo..
...oooooo..."""
SCROLL = """
.oooooooooo..
owwwwwwwwwbo.
obooooooobbo.
.owwwwwwwwo..
.owaaaaawwo..
.owwwwwwwwo..
.owaaaawwwo..
.owwwwwwwwo..
.owaaaaawwo..
.owwwwwwwwo..
owwwwwwwwwoo.
obbbbbbbbbwbo
.ooooooooooo."""
POTION = """
...oooo...
...obbo...
....oo....
...owao...
..owaaao..
.owrrrrao.
owrrwrrrdo
orrrrrrrdo
orrrrrrddo
.orrrrddo.
..oooooo.."""


class Dots:
    """Picture made of dots, always hard edged. Coordinates start at the real corner of the card."""

    def __init__(self):
        self.rows, self.columns = (SIZE[1] + 2 * BLEED) // 3, (SIZE[0] + 2 * BLEED) // 3
        self.colour = np.zeros((self.rows, self.columns, 4), np.uint8)
        self.y, self.x = np.mgrid[:self.rows, :self.columns] - 8

    def put(self, mask, colour):
        """colour: one colour, or a field from dither()."""
        if isinstance(colour, str):
            colour = np.broadcast_to((rgb(colour) * 255 + .5).astype(np.uint8), (self.rows, self.columns, 3))
        self.colour[mask, :3] = colour[mask]
        self.colour[mask, 3] = 255

    def box(self, left, top, right, bottom, cut=0):
        """Mask of a rectangle whose corners go in steps of one, two or more dots."""
        inside = (self.x >= left) & (self.x < right) & (self.y >= top) & (self.y < bottom)
        dx = np.minimum(self.x - left, right - 1 - self.x)
        dy = np.minimum(self.y - top, bottom - 1 - self.y)
        return inside & (dx // 3 + dy // 3 >= cut)

    def dither(self, t, colours, amount=1.):
        """Colour steps with a checkered change between them."""
        steps = np.stack([(rgb(c) * 255 + .5).astype(np.uint8) for c in colours])
        noise_ = np.tile(BAYER, (self.rows // 4 + 1, self.columns // 4 + 1))[:self.rows, :self.columns]
        level = t.clip(0, 1) * (len(steps) - 1) + (noise_ - .5) * amount
        return steps[np.round(level).astype(int).clip(0, len(steps) - 1)]

    def sprite(self, text, x, y, colours, flip=False):
        for j, line in enumerate(text.strip("\n").split("\n")):
            for i, letter in enumerate(line[::-1] if flip else line):
                at = (y + j + 8, x + i + 8)
                if letter in colours and 0 <= at[0] < self.rows and 0 <= at[1] < self.columns:
                    self.colour[at] = (*(rgb(colours[letter]) * 255 + .5).astype(np.uint8), 255)

    def bevel(self, left, top, right, bottom, cut, tones, width=5):
        """Raised frame border: dark outline, light upper left, dark lower right."""
        dark, low, middle, high, top_light = tones
        self.put(self.box(left, top, right, bottom, cut), dark)
        for i, (up, down) in enumerate(((top_light, low), (high, middle), (middle, middle), (high, low))[:width - 1], 1):
            ring = self.box(left + i, top + i, right - i, bottom - i, cut)
            lower = (self.x - left) * (bottom - top) + (self.y - top) * (right - left) > (right - left) * (bottom - top)
            side = np.minimum(self.x - left, self.y - top) > np.minimum(right - 1 - self.x, bottom - 1 - self.y)
            self.put(ring, up)
            self.put(ring & (side | lower & side), down)
        self.put(self.box(left + width, top + width, right - width, bottom - width, cut), dark)

    def image(self, scale=3):
        return Image.fromarray(self.colour.repeat(scale, 0).repeat(scale, 1), "RGBA")


def _bricks(dots, mask, tones, rng, wide=12, tall=7):
    row = (dots.y + 70) // tall
    shift = dots.x + 120 + (row % 2) * (wide // 2)
    column, u, v = shift // wide, shift % wide, (dots.y + 70) % tall
    tint = rng.integers(0, 3, (200, 60))[row % 200, column % 60]
    level = 1 + (tint == 2) - 0 * u
    level = np.where((v == 0) | (u == 0), level + 1, level)
    level = np.where((v == tall - 2) | (u == wide - 2), level - 1, level)
    level = np.where((v == tall - 1) | (u == wide - 1), 0, level).clip(0, len(tones) - 1)
    speck = rng.random(level.shape) < .04
    level = np.where(speck & (level > 0), level - 1, level)
    dots.put(mask, np.stack([(rgb(c) * 255 + .5).astype(np.uint8) for c in tones])[level])


def _scene(dots, tones, rng, night):
    """Sky with clouds or stars, hills, brick pillars and the ground of the level."""
    x, y = dots.x, dots.y
    dots.put(np.ones_like(x, bool), dots.dither((y + 8) / 66., tones["sky"]))
    if night:
        for _ in range(46):
            sx, sy = int(rng.integers(-8, 258)), int(rng.integers(-8, 44))
            dots.put((x == sx) & (y == sy), "#ffffff")
            if rng.random() < .25:
                dots.put((abs(x - sx) + abs(y - sy) == 1), tones["sky"][3])
    clouds = {"w": tones["sky"][4], "b": tones["sky"][3]}
    for cx, cy in ((-14, 30), (92, 0), (150, 28), (226, 2)):
        dots.sprite(CLOUD, cx, cy, clouds)
    _bricks(dots, dots.box(12, 200, 238, 330), tones["brick"][:3], rng)
    for left in (-8, 238):
        _bricks(dots, dots.box(left, 44, left + 20, 330), tones["brick"], rng)
        inner = left + 19 if left < 0 else left
        dots.put(dots.box(inner, 44, inner + 1, 330), tones["frame"][0])
        for k in range(3):  # battlements
            dots.put(dots.box(left + 7 * k, 37, left + 7 * k + 5, 45), tones["brick"][2])
            dots.put(dots.box(left + 7 * k, 37, left + 7 * k + 5, 38), tones["brick"][3])
        dots.put(dots.box(left, 44, left + 20, 46), tones["brick"][3])
        dots.put(dots.box(left, 46, left + 20, 47), tones["brick"][0])
    _ground(dots, 326, tones, rng)


def _ground(dots, top, tones, rng):
    x, y = dots.x, dots.y
    edge = top + np.round(1.2 * np.sin(x / 5.) + .8 * np.sin(x / 2.3 + 1)).astype(int)
    depth = y - edge
    earth = noise(rng, depth.shape, (5, 9)) * .5 + .45 - depth / 60
    dots.put(depth >= 0, dots.dither(earth, tones["earth"], .5))
    stones = noise(rng, depth.shape, 6) > .42
    dots.put((depth > 8) & stones, tones["earth"][3])
    dots.put((depth > 8) & stones & ~np.roll(stones, -1, 0), tones["earth"][0])
    fringe = 4 + (np.abs((x * 7919) % 13 - 6) // 2)
    dots.put((depth >= 0) & (depth < fringe), tones["turf"][1])
    dots.put((depth >= fringe - 1) & (depth < fringe), tones["turf"][0])
    dots.put((depth >= 0) & (depth < 2), tones["turf"][2])
    dots.put(((x * 31) % 11 == 3) & (depth >= -2) & (depth < 1), tones["turf"][2])
    dots.put(((x * 17) % 13 == 5) & (depth >= -3) & (depth < 1), tones["turf"][1])


def _slot(dots, left, top, right, bottom, tones):
    dots.bevel(left, top, right, bottom, 1, tones, 4)
    inside = dots.box(left + 4, top + 4, right - 4, bottom - 4, 1)
    dots.put(inside, dots.dither((dots.y - top) / (bottom - top), ("#1a1026", "#2a1c40", "#3c2a58"), .8))


METALS = {"o": "#1a1026", "w": "#ffffff", "a": "#8894ac", "b": "#c8d4e4", "y": "#ffe07a", "g": "#d08a14", "r": "#d83a3a",
          "d": "#8c1c30"}


def _pixel(rarity, rise):
    tones, pips = look("Pixel Quest", rarity), look("Pixel Quest", rarity)["pips"]
    rng = np.random.default_rng(51)
    dots = Dots()
    _scene(dots, tones, rng, rarity in ("Rare", "Epic"))
    x, y, up = dots.x, dots.y, rise // 3
    metal_, tab = tones["frame"], tones["tab"]

    # top row: attack, stars for the rarity, defense
    _slot(dots, 6, 7, 70, 35, metal_)
    _slot(dots, 180, 7, 244, 35, metal_)
    dots.sprite(SWORD, 10, 13, METALS)
    dots.sprite(SHIELD, 226, 13, METALS | {"r": tab[2], "d": tab[1]})
    dots.bevel(76, 9, 174, 33, 2, metal_, 3)
    dots.put(dots.box(79, 12, 171, 30, 1), "#1a1026")
    for i in range(4):
        star = {"o": "#1a1026", "y": "#f8c83c", "w": "#fffbd0", "g": "#c87818"} if i < pips else {
            "o": "#1a1026", "y": "#3a2c50", "w": "#3a2c50", "g": "#2c2040"}
        dots.sprite(STAR, 84 + i * 24 - (i > 0) * 0, 15, star)

    # picture: thick border with stepped corners and studs
    bottom = 218 - up
    dots.bevel(10, 36, 240, bottom + 7, 3, metal_, 6)
    window = dots.box(17, 42, 233, bottom, 2)
    dots.put(dots.box(16, 41, 234, bottom + 1, 2), metal_[0])
    dots.colour[window] = 0
    for cx, cy in ((13, 39), (229, 39), (13, bottom - 4), (229, bottom - 4)):
        _stud(dots, cx, cy, tones)

    # dialog box and name tab
    dots.bevel(9, 232, 241, 324, 2, metal_, 5)
    field = dots.box(14, 237, 236, 319, 1)
    dots.put(field, dots.dither((y - 237) / 82., ("#2c2150", "#241a44", "#1a1236"), .9))
    dots.put(dots.box(14, 237, 236, 238, 0) & field, "#4a3c78")
    for cx, cy in ((16, 239), (232, 239), (16, 315), (232, 315)):
        dots.put(dots.box(cx, cy, cx + 2, cy + 2), tones["light"])
    for k in range(6):  # the small arrow that waits for a button sits on the edge of the box
        dots.put(dots.box(119 + k, 315 + k, 133 - k, 317 + k), "#1a1026")
    for k in range(5):
        dots.put(dots.box(121 + k, 316 + k, 131 - k, 317 + k), tones["light"])
    top = 212 - up
    dots.bevel(18, top, 232, 240, 2, metal_, 4)
    dots.put(dots.box(22, top + 4, 228, 236, 1), dots.dither((y - top - 4) / (28. + up), tab[::-1], .9))
    dots.put(dots.box(23, top + 5, 227, top + 6), tones["light"])
    for left in (13, 225):  # clasps at both ends of the tab
        _stud(dots, left, (top + 240) // 2 - 6, tones, 12)

    # life on the ground
    if rarity == "Common":
        for fx, c in ((2, "#ffd84a"), (228, "#f06a5a")):
            dots.sprite(BUSH, fx, 319, {"r": c, "o": "#1c3a1e", "l": "#4a9038", "h": "#86c850", "d": "#2c5a2a"}, fx > 100)
    else:
        glass = {"o": metal_[0], "w": metal_[4], "b": metal_[3], "a": metal_[1]}
        for fx in (2, 228):
            dots.sprite(CRYSTALS, fx, 319, glass, fx > 100)
    flame = {"o": "#1a1026", "a": "#5a3a24", "b": "#8c5e34", "g": "#f07020", "y": "#ffb830", "w": "#fff4b0"}
    for left in (-1, 242):
        for ty in (92, 252):
            _torchlight(dots, left + 4, ty + 4)
            dots.sprite(TORCH, left, ty, flame)
    return dots.image()


def _stud(dots, left, top, tones, size=9):
    """Square rivet with a coloured stone."""
    dark, low, middle, high, light = tones["frame"]
    dots.put(dots.box(left, top, left + size, top + size), dark)
    dots.put(dots.box(left + 1, top + 1, left + size - 1, top + size - 1), low)
    dots.put(dots.box(left + 1, top + 1, left + size - 2, top + size - 2), high)
    dots.put(dots.box(left + 2, top + 2, left + size - 2, top + size - 2), dark)
    dots.put(dots.box(left + 3, top + 3, left + size - 3, top + size - 3), tones["light"])
    dots.put(dots.box(left + 3, top + 3, left + 5, top + 4), "#ffffff")


def _torchlight(dots, x, y):
    """Warm light on the wall around a torch, in two hard steps."""
    far = np.hypot(dots.x - x, dots.y - y) + (np.tile(BAYER, (100, 80))[:dots.rows, :dots.columns] - .5) * 5
    wall = (dots.x < 12) | (dots.x >= 238)
    for reach, gain in ((19, 1.25), (12, 1.3)):
        lit = (far < reach) & wall
        dots.colour[lit, :3] = (dots.colour[lit, :3] * np.array([gain, gain * .94, gain * .8]) + [14, 6, 0]).clip(0, 255)


FRAMES["Pixel Quest"] = _pixel


def _pixel_back(plate):
    tones = look("Pixel Quest", "Rare")
    gold = look("Pixel Quest", "Legendary")["frame"]
    rng = np.random.default_rng(52)
    dots = Dots()
    x, y = dots.x, dots.y
    _bricks(dots, np.ones_like(x, bool), ("#1a1838", "#282650", "#34326a", "#464684"), rng, 16, 9)
    # an inventory: a ring of item slots around the treasure
    dots.bevel(5, 5, 245, 345, 2, gold, 5)
    dots.put(dots.box(10, 10, 240, 340, 1), "#16122c")
    red, blue = METALS | {"r": "#e84a5c", "d": "#981c38"}, METALS | {"r": "#3f86d8", "d": "#24508e"}
    pink = METALS | {"r": "#d85ae8", "d": "#7a1c98"}
    green = {"o": "#1a1026", "w": "#d8fff0", "b": "#5ae0a0", "a": "#1c8c68"}
    paper = {"o": "#1a1026", "w": "#f8ecc8", "b": "#c89a5c", "a": "#a8744a"}
    flame = {"o": "#1a1026", "a": "#5a3a24", "b": "#8c5e34", "g": "#f07020", "y": "#ffb830", "w": "#fff4b0"}
    star = {"o": "#1a1026", "y": "#f8c83c", "w": "#fffbd0", "g": "#c87818"}
    items = ((SWORD, METALS), (POTION, red), (COIN, METALS), (SHIELD, blue), (SCROLL, paper), (CRYSTAL, green), (KEY, METALS),
             (POTION, blue), (STAR, star), (SHIELD, red), (TORCH, flame), (POTION, pink))
    places = [(12 + 32.4 * i, 12) for i in range(7)] + [(206, 12 + 33 * j) for j in range(1, 9)]
    places += [(12 + 32.4 * i, 308) for i in range(6, -1, -1)] + [(12, 12 + 33 * j) for j in range(8, 0, -1)]
    for i, (left, top) in enumerate(places):
        left, top = int(round(left)), int(round(top)) if top < 300 else 308
        dots.bevel(left, top, left + 32, top + 30, 1, ("#0c0a1c", "#241c4a", "#3a2e74", "#5a4aa8", "#8878dc"), 3)
        dots.put(dots.box(left + 3, top + 3, left + 29, top + 27, 0), dots.dither((y - top) / 30., ("#2c2260", "#221a4c", "#18123a")))
        text, colours = items[i % len(items)]
        lines = text.strip("\n").split("\n")
        dots.sprite(text, left + 16 - len(lines[0]) // 2, top + 15 - len(lines) // 2, colours)
    dots.bevel(45, 43, 205, 307, 3, gold, 5)
    inside = dots.box(50, 48, 200, 302, 2)
    far = np.hypot(x - 124.5, (y - 174.5) * .82)
    dots.put(inside, dots.dither(1 - far / 150, ("#141030", "#241a58", "#3c2a8c", "#6440c0", "#a868e8"), 1.))
    rays = (np.floor(np.arctan2(y - 174.5, x - 124.5) / (2 * pi) * 24) % 2 == 0) & (far > 50)
    dots.colour[inside & rays, :3] = (dots.colour[inside & rays, :3] * .82).astype(np.uint8)
    for cx, cy in ((124, 66), (76, 80), (172, 80), (76, 268), (172, 268), (124, 282)):
        dots.sprite(STAR, cx - 5, cy - 5, star)
    for cx, cy in ((46, 44), (194, 44), (46, 296), (194, 296)):
        _stud(dots, cx, cy, tones | {"frame": gold}, 11)
    if plate:
        left, top, right, bottom = (v // 3 for v in PLATES[plate])
        g = 5 if plate == "qr" else 9
        dots.bevel(left - g - 6, top - g - 6, right + g + 6, bottom + g + 6, 2, gold, 6)
        dots.put(dots.box(left - g, top - g, right + g, bottom + g, 1),
                 QR_COLOURS[1] if plate == "qr" else dots.dither((y - top) / 50., ("#3c2a70", "#2c2054", "#1e1640")))
        return dots.image()
    # large cut stone in a stepped ring
    u, v = np.abs(x - 124.5), y - 174.5
    ring = np.maximum(u, np.abs(v)) + np.minimum(u, np.abs(v)) * .45
    ring = np.floor(ring / 2) * 2
    for reach, tone in ((62, gold[0]), (60, gold[1]), (58, gold[3]), (54, gold[2]), (50, gold[0]), (48, "#1e1640")):
        dots.put(ring <= reach, tone)
    dots.put((ring > 52) & (ring <= 58) & (x + y < 299) & (ring > 56), gold[4])
    crown, body = (v >= -30) & (v < -12) & (u < 34 + (v + 12) * .9), (v >= -12) & (u < 34 - (v + 12) * .72) & (v < 36)
    stone = crown | body
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        dots.put(np.roll(stone, (dy, dx), (0, 1)), "#0c1030")
    level = np.where(crown, .72 - (x - 124.5) / 90 + .2 * (u < 16), .52 - (x - 124.5) / 70 - v / 160)
    level = np.where(body & (u < 14 - (v + 12) * .28), level + .18, level)
    dots.put(stone, dots.dither(level, ("#10306c", "#1c5cb0", "#2f94e4", "#6cd0f8", "#d0fbff"), .55))
    dots.put(stone & (v == -12), "#e8ffff")
    dots.put(crown & (v == -30), "#e8ffff")
    for a, b in ((-20, -26), (-19, -25), (-21, -25), (-20, -24), (-20, -25)):
        dots.put((x == 124 + a) & (y == 175 + b), "#ffffff")
    return dots.image()


BACKS["Pixel Quest"] = _pixel_back


# ---------------------------------------------------------------------------------------------------- Gothic Horror

LAYOUTS["Gothic Horror"] = {
    "window": (93, 56, 657, 640), "name": (124, 640, 626, 702), "text": (92, 736, 658, 876), "attack": (58, 948, 158, 1000),
    "defense": (592, 948, 692, 1000), "name_colour": "#f3ead6", "name_edge": "#0b0709", "text_colour": "#efe6d4",
    "number_colour": "#fff6e4", "number_edge": "#0b0709", "name_weight": 1, "name_sizes": (46, 40),
    "label": (190, 1014, 560, 1036), "label_colours": ("#0b0709e0", "#d8cbb4")}
RISE["Gothic Horror"] = 28
TALL["Gothic Horror"] = {"window": (93, 56, 657, 612), "name": (120, 612, 630, 704)}
LOOKS["Gothic Horror"] = {
    "Common": {"metal": ("#060507", "#1b1a1e", "#3b393f", "#625f66", "#96929a", "#dcd8de"), "light": "#a6e05a",
               "velvet": "#2a3224", "stone": "#59605a", "glow": .55, "rose": "#7d8a78",
               "glass": ("#2f5a24", "#7fb53a", "#d8e88a", "#3f7a52"), "backdrop": ("#aebd9c", "#5c6e58", "#20281f")},
    "Rare": {"metal": ("#0a0d14", "#2c3442", "#5f6b80", "#9aa7bc", "#d5dfec", "#ffffff"), "light": "#62b4ff",
             "velvet": "#18294a", "stone": "#4e5a6c", "glow": .75, "rose": "#3f78c8",
             "glass": ("#163a86", "#2f86dc", "#a4dcff", "#2ab0a8"), "backdrop": ("#a8c0dc", "#48648c", "#141d36")},
    "Epic": {"metal": ("#0e0716", "#2f2140", "#5e4a78", "#927fac", "#cdbfe0", "#ffffff"), "light": "#c060ff",
             "velvet": "#371a4a", "stone": "#544a64", "glow": .9, "rose": "#8a35c0",
             "glass": ("#4a1478", "#9a3ad8", "#f0a8ff", "#d8387c"), "backdrop": ("#ccaae0", "#6c4490", "#1e1034")},
    "Legendary": {"metal": ("#1c0a04", "#5a3010", "#a06c22", "#cf9f48", "#f0d590", "#fff6d8"), "light": "#ff4a2a",
                  "velvet": "#560d16", "stone": "#5c4a48", "glow": 1., "rose": "#b8101e",
                  "glass": ("#8c0c14", "#e0341c", "#ffc24a", "#b81850"), "backdrop": ("#e8a080", "#96302c", "#2c0c14")}}


def _curve(p, q, sag, count=14):
    """Points from p to q that hang to one side, for wings, drapes and arches."""
    t = np.linspace(0, 1, count)[:-1]
    (px, py), (qx, qy) = p, q
    nx, ny = -(qy - py), qx - px
    size = max(np.hypot(nx, ny), 1e-6)
    lift = 4 * t * (1 - t) * sag
    return [(px + (qx - px) * a + nx / size * c, py + (qy - py) * a + ny / size * c) for a, c in zip(t, lift)]


def _pointed(inset, left=95, right=655, top=58, spring=404):
    """Right half of a pointed arch, from the wall up to the tip. A larger inset gives a parallel arch inside it."""
    half, tall, middle = (right - left) / 2, spring - top, (left + right) / 2
    d = (tall ** 2 - half ** 2) / (2 * half)
    radius = half + d - inset
    t = np.linspace(0, np.arccos(d / radius), 60)
    return [(middle - d + radius * cos(a), spring - radius * sin(a)) for a in t]


def _lancet(inset, rise=0, bottom=640, **size):
    """Pointed gothic arch."""
    arc = _pointed(inset, **size)
    return polygon((arc[0][0], bottom - rise - inset), *arc, *[(750 - x, y) for x, y in arc[::-1]], (750 - arc[0][0], bottom - rise - inset))


def _masonry(canvas, rng, colour, tall=70, wide=118):
    """Old wall of large cut stones."""
    x, y = grid()
    y = y + noise(rng, (H, W), 160) * 5
    x = x + noise(rng, (H, W), 160) * 5
    row = np.floor((y + 40) / tall).astype(int)
    shift = x + 400 + (row % 2) * wide * .5 + (row % 3) * 13
    column = np.floor(shift / wide).astype(int)
    edge = np.minimum.reduce([shift % wide, wide - shift % wide, (y + 40) % tall, tall - (y + 40) % tall])
    chips = noise(rng, (H, W), 9) * 1.6 + noise(rng, (H, W), 26) * 2
    block = (edge + chips).clip(0, 9)
    tint = rng.uniform(.74, 1.12, (40, 40))[row % 40, column % 40].astype(np.float32)
    rough = noise(rng, (H, W), 3) * .35 + noise(rng, (H, W), 12) * .8
    tone = rgb(colour) * (tint * (1 + .10 * noise(rng, (H, W), 5) + .16 * noise(rng, (H, W), 60)) *
                          (.35 + .65 * (block / 5).clip(0, 1)))[..., None]
    canvas.put(matte(tone, normals(block * .7 + rough), .04), np.ones((H, W), np.float32))


def _rose_window(canvas, x, y, radius, glass, tones, rng, light, power, petals=6):
    """Small round window: stone ring, lead lines and coloured glass lit from behind."""
    gx, gy = grid()
    u, v = gx - x, gy - y
    r, turn = np.hypot(u, v) / radius, np.arctan2(v, u)
    canvas.metal(ellipse(x, y, radius + 9) - ellipse(x, y, radius - 1), 4.5, tones, rng, 1.)
    inside = ellipse(x, y, radius)
    where = box_of(inside, 1)
    r, turn = r[where], turn[where]
    slice_ = 2 * pi / petals
    near = np.abs((turn / slice_ + .5) % 1 - .5) * slice_ * r  # way to the middle of a petal
    leaf_ = np.hypot(near, (r - .60)) < .30
    tone = np.stack([rgb(c) for c in glass])
    index = np.where(r < .24, 2, np.where(leaf_, np.where(np.floor(turn / slice_ + .5) % 2 == 0, 1, 3), 0))
    colour = tone[index] * (1.15 - .5 * r + .12 * noise(rng, r.shape, 7))[..., None]
    colour = colour * (.5 + .6 * power) + .12 * power * np.exp(-(r / .5) ** 2)[..., None]
    lead = union(np.exp(-((np.hypot(near, r - .60) - .30) * radius / 1.5) ** 2), np.exp(-((r - .24) * radius / 1.5) ** 2),
                 np.exp(-((np.abs((turn / slice_) % 1 - .5) - .0) * slice_ * r * radius / 1.4) ** 2) * (r > .24) * ~leaf_)
    canvas.put(colour * (1 - .92 * lead.clip(0, 1))[..., None], inside[where], where)
    canvas.glow(inside, light, 16, .45 * power)


def rose(canvas, x, y, radius, colour, turn=0.):
    """Open rose: rings of rounded petals, the edges catch the light."""
    base = rgb(colour)
    canvas.shadow(ellipse(x, y, radius * .92), 3, 5, 4, .7)
    m = int((radius * 1.25 + 3) * S)
    cx, cy = int((x + BLEED) * S), int((y + BLEED) * S)
    where = (slice(max(cy - m, 0), min(cy + m, H)), slice(max(cx - m, 0), min(cx + m, W)))
    yy, xx = np.mgrid[where].astype(np.float32) / S - BLEED
    for level, (reach, count) in enumerate(((1., 6), (.78, 5), (.56, 5), (.36, 4), (.18, 3))):
        for i in range(count):
            a = turn + level * .8 + i * 2 * pi / count
            u, v = xx - x - cos(a) * radius * reach * .48, yy - y - sin(a) * radius * reach * .48
            out, side = u * cos(a) + v * sin(a), -u * sin(a) + v * cos(a)
            size = radius * reach * .56
            r = np.hypot(out * 1.05, side * .82) / size
            rim = np.exp(-((r - .9) / .1) ** 2) * (out > -size * .3)
            tone = .34 + .42 * ((out / size + 1) / 2).clip(0, 1) + .5 * rim * (.6 - .4 * sin(a + .6)) - .05 * level
            tone = tone * (1 - .16 * (sin(a) > .3))
            canvas.put(base * tone[..., None] + (rim * .10)[..., None], ((1 - r) * size * S + .5).clip(0, 1), where)
            canvas.colour[where] *= (1 - .35 * np.exp(-((r - 1.04) / .06) ** 2))[..., None]


def _briar(canvas, points, rng, width=9., tone="#2a221f", thorns=26):
    """Dark thorn branch."""
    points = np.asarray(points, np.float32)
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    spikes = []
    for i, at in enumerate(np.arange(thorns * .6, way[-1] - 8, thorns)):
        x, y = (np.interp(at, way, points[:, k]) for k in (0, 1))
        ahead = [np.interp(at + 3, way, points[:, k]) for k in (0, 1)]
        a = np.arctan2(ahead[1] - y, ahead[0] - x)
        b = a + (1.25 if i % 2 else -1.25)
        size = width * rng.uniform(1.3, 1.7)
        spikes.append(polygon((x + 4 * cos(a), y + 4 * sin(a)), (x + size * cos(b), y + size * sin(b)),
                              (x - 4 * cos(a), y - 4 * sin(a))))
    if spikes:
        flat(canvas, union(*spikes), "#5a4a40", 2.5)
    limb(canvas, points, width, width * .5, lambda bar: (
        rgb(tone) * (1.1 + .5 * bar.grain(rng, 26, 5))[..., None], bar.grain(rng, 22, 5) * 1.1, .12))


def _damask(x, y, wide=58., tall=78.):
    """Old wallpaper: pointed ovals, each with a flower that has a stem and curled leaves."""
    out = np.zeros(x.shape, np.float32)
    for shift in (0, .5):
        u = ((x / wide + shift + .5) % 1 - .5) * wide
        v = ((y / tall + shift + .5) % 1 - .5) * tall
        r, a = np.hypot(u, v + 6), np.arctan2(u, -(v + 6))
        petals = 11.5 * (.62 + .38 * np.abs(np.cos(a * 2.5))) * (np.abs(a) < 2.3)
        out = np.maximum(out, ((petals - r) * 1.2 + .5).clip(0, 1))
        out = np.maximum(out, ((1.3 - np.abs(u)) * 2 + .5).clip(0, 1) * ((v > 0) & (v < 27)))
        for lift, size in ((13, 9), (22, 6)):
            curl = np.hypot((np.abs(u) - size * .72) / size * 1.25, (v - lift + np.abs(u) * .55) / size * 2.1)
            out = np.maximum(out, ((1 - curl) * size * .6 + .5).clip(0, 1))
        out = np.maximum(out, ((2.6 - np.hypot(u, v - 31)) * 1.2 + .5).clip(0, 1))
    edge = np.abs(np.abs((x / wide + .5) % 1 - .5) - .25 - .22 * np.cos(2 * pi * y / tall)) * wide
    other = np.abs(np.abs((x / wide) % 1 - .5) - .25 + .22 * np.cos(2 * pi * y / tall)) * wide
    return np.maximum(out, .55 * ((1.1 - np.minimum(edge, other)) + .5).clip(0, 1)).astype(np.float32)


def _candle(canvas, x, base, tall, lit, light, rng):
    wax = np.maximum(rounded(x - 11, base - tall, x + 11, base, 5), ellipse(x, base - tall + 2, 11, 5))
    for dx, low in ((-9, .55), (-3, .3), (6, .7), (9.5, .4)):
        wax = np.maximum(wax, stroke([(x + dx, base - tall + 3), (x + dx, base - tall + tall * low)], 6, 7.5))
    gx, gy = grid()
    tone = rgb("#d9c9a4") * (.72 + .4 * np.exp(-((gy - base + tall) / 18).clip(0, 9) ** 2) * lit)[..., None]
    flat(canvas, wax, tone.astype(np.float32), 9, soft=1.4)
    canvas.put(rgb("#1a1210"), stroke([(x, base - tall - 1), (x + 1, base - tall - 9)], 2.2))
    if not lit:
        smoke = smooth([(x + 1, base - tall - 12), (x + 5, base - tall - 20), (x - 1, base - tall - 29)], 20)
        canvas.put(rgb("#c8c4cc"), stroke(smoke, 2.4, .8) * .28)
        return
    top = base - tall - 6
    flame = polygon(*_curve((x, top - 30), (x, top + 4), -9), *_curve((x, top + 4), (x, top - 30), -9))
    canvas.glow(ellipse(x, top - 10, 13), rgb("#ff9a30"), 24, .9)
    canvas.glow(ellipse(x, top - 10, 9), light, 34, .5)
    canvas.put(rgb("#ff9a22"), flame)
    canvas.put(rgb("#ffe27a"), blur(polygon(*_curve((x, top - 21), (x, top + 3), -6), *_curve((x, top + 3), (x, top - 21), -6)), .8))
    canvas.put(rgb("#fffbe4"), blur(ellipse(x, top - 5, 2.8, 5.5), .8))


def _wing(canvas, side, top, rng, light, power):
    """Bat wing behind the end of the name plate."""
    def at(*points):
        return [(x if side > 0 else 750 - x, y) for x, y in points]
    root, wrist = (606, top + 22), (690, top - 52)
    tips = [(746, top + 30), (724, top + 90), (674, top + 108), (616, top + 88)]
    outline_ = [*_curve(root, wrist, 7), *_curve(wrist, tips[0], -9), *_curve(tips[0], tips[1], 13),
                *_curve(tips[1], tips[2], 13), *_curve(tips[2], tips[3], 11), tips[3]]
    skin = polygon(*at(*outline_))
    canvas.shadow(skin, 3, 7, 7, .75)
    where = box_of(skin, 2)
    gx, gy = grid()
    folds = np.zeros((H, W), np.float32)
    for tip in tips[:3]:
        folds = np.maximum(folds, blur(stroke(at(wrist, tip), 11, 5), 3))
    veins = noise(rng, folds[where].shape, (9, 9)) * .5 + noise(rng, folds[where].shape, 3) * .3
    tone = rgb("#54363e") * (.62 + .60 * folds[where] + .12 * veins)[..., None]
    edge = np.exp(-(distance_transform(skin[where]) / 6) ** 2)
    tone = tone + light * (edge * (.12 + .30 * power))[..., None]
    canvas.put(matte(tone, normals(folds[where] * 6 + veins), .10, 16), skin[where], where)
    for tip in tips[:3]:
        limb(canvas, np.asarray(at(*_curve(wrist, tip, -4), tip)), 7, 2.5, lambda bar: (rgb("#54404a"), 0, .2), .5)
    limb(canvas, np.asarray(at(*_curve(root, wrist, 7), wrist)), 8, 8, lambda bar: (rgb("#5e4852"), 0, .2), .5)
    flat(canvas, polygon(*at(*_curve((682, top - 52), (702, top - 80), 6), *_curve((702, top - 80), (698, top - 47), 4))),
         "#e4d6bc", 4)


def distance_transform(mask):
    from scipy.ndimage import distance_transform_edt
    return (distance_transform_edt(np.pad(mask > .5, 1))[1:-1, 1:-1] / S).astype(np.float32)


def _coffin(x, y, half, up, down):
    """Six sided box: narrow head, wide shoulders, narrow foot."""
    return polygon((x - half * .56, y - up), (x + half * .56, y - up), (x + half, y - up * .42), (x + half * .62, y + down),
                   (x - half * .62, y + down), (x - half, y - up * .42))


def _dagger(x, y, size):
    blade = polygon((x - size * .13, y - size * .22), (x + size * .13, y - size * .22), (x + size * .1, y + size * .62),
                    (x, y + size), (x - size * .1, y + size * .62))
    guard = polygon(*_curve((x - size * .5, y - size * .36), (x + size * .5, y - size * .36), size * .12),
                    (x + size * .5, y - size * .36), (x + size * .3, y - size * .18), (x - size * .3, y - size * .18))
    return union(blade, guard, rounded(x - size * .07, y - size * .8, x + size * .07, y - size * .2, 2),
                 ellipse(x, y - size * .84, size * .13))


def _ward(x, y, size):
    """Shield with bat wing edges."""
    right = [*_curve((x, y - size * .62), (x + size * .82, y - size * .86), size * .16),
             *_curve((x + size * .82, y - size * .86), (x + size * .66, y + size * .1), size * .10),
             *_curve((x + size * .66, y + size * .1), (x, y + size), -size * .14), (x, y + size)]
    return polygon(*right, *[(2 * x - a, b) for a, b in right[::-1]])


def _gothic(rarity, rise):
    colours = look("Gothic Horror", rarity)
    tones, stones, light = colours["metal"], colours["gem"], rgb(colours["light"])
    power, pips = colours["glow"], colours["pips"]
    rng = np.random.default_rng(61)
    canvas = Canvas()
    _masonry(canvas, rng, colours["stone"])
    x, y = grid()
    canvas.colour *= (.62 + .3 * np.exp(-((x - 375) / 420) ** 2 - ((y - 420) / 520) ** 2))[..., None]
    low = 640 - rise

    for side in (1, -1):  # coloured glass in the corners beside the arch
        cx = 375 - side * 283
        carved = union(*(ellipse(cx + 47 * cos(a), 106 + 47 * sin(a), 27) for a in np.arange(6) * pi / 3 + pi / 6), ellipse(cx, 106, 58))
        flat(canvas, carved, (rgb(colours["stone"]) * 1.2).astype(np.float32), 8, .7, .05, rng)
        _rose_window(canvas, cx, 106, 47, colours["glass"], tones, rng, light, power)

    # arch: outer stone roll, deep groove, inner stone roll, metal rim
    opening = _lancet(0, rise)
    far = distance(opening)
    stone_ = rgb(colours["stone"]) * 1.35
    rolls = band(far, 5, 34) * (y < low + 6)
    canvas.shadow(rolls, 0, 5, 9, .85)
    where = box_of(rolls, 2)
    f = far[where]
    round_ = np.sqrt((1 - ((f - 26.5) / 8.5) ** 2).clip(0, 1)) * 8.5 + np.sqrt((1 - ((f - 11.5) / 5.5) ** 2).clip(0, 1)) * 5.5
    pits = noise(rng, f.shape, 3) * .4 + noise(rng, f.shape, 11) * .8
    canvas.put(matte(stone_ * (.55 + .045 * round_ + .07 * pits)[..., None], normals(round_ + pits), .06), rolls[where], where)
    outer = _pointed(-31)
    for i in range(8, 52, 7):  # stone buds that climb the arch
        (ax, ay), (bx, by) = outer[i], outer[i + 1]
        a = np.arctan2(by - ay, bx - ax)
        c, s = cos(a), sin(a)
        for side in (1, -1):
            def at(u, v):
                return 375 + side * (ax + u * c - v * s - 375), ay + u * s + v * c
            bud = smooth([at(-9, -2), at(-1, 8), at(9, 15), at(17, 12), at(17, 5)], 30)
            limb(canvas, bud, 17, 9, lambda bar: (stone_ * 1.02, bar.grain(rng, 12, 4) * .8, .08), .6)
            ball(canvas, *at(16, 6), 5.6, "#%02x%02x%02x" % tuple(int(255 * v) for v in (stone_ * 1.05).clip(0, 1)))
    canvas.metal(band(far, -.5, 7), 3.6, tones, rng, .9)
    hole(canvas, opening, "#060307", 13, .9)
    canvas.glow(band(far, 0, 7), light, 12, power * .7)
    canvas.metal(band(far, -.5, 7), 3.6, tones, rng, .9, drop=False)

    for side in (1, -1):  # clustered columns
        def at(v):
            return 375 + side * (v - 375)
        for cx, wide in ((36, 20), (74, 16), (54, 26)):
            limb(canvas, [(at(cx), 372), (at(cx), low + 40)], wide, wide, lambda bar: (
                stone_ * (.95 + .10 * bar.grain(rng, 14, 6))[..., None], bar.grain(rng, 8, 7) * .7, .06), .7)
        for top_, bottom_, grow in ((352, 362, 5), (362, 374, 0), (low - 6, low + 6, 2)):
            left, right = sorted((at(22 - grow), at(86 + grow)))
            flat(canvas, rounded(left, top_, right, bottom_, 4), (stone_ * 1.05).astype(np.float32), 5, .6, .06, rng)
        spire = polygon((at(32), 354), (at(37), 262), (at(54), 232), (at(71), 262), (at(76), 354))
        flat(canvas, spire, (stone_ * .9).astype(np.float32), 13, .7, .05, rng)
        flat(canvas, polygon((at(47), 344), (at(47), 288), (at(54), 270), (at(61), 288), (at(61), 344)), "#0b080c", 2, drop=False)
        canvas.metal(union(ellipse(at(54), 228, 6), stroke([(at(54), 226), (at(54), 212)], 4, 1)), 3, tones, rng, .8)

    # thorns with roses, more of them for higher rarities
    for side in (1, -1):
        def way(*points):
            return smooth([(375 + side * (a - 375), b) for a, b in points], 90)
        _briar(canvas, way((26, 720), (44, 640), (88, 590), (60, 520), (28, 462), (58, 408), (92, 392)), rng, 10)
        _briar(canvas, way((70, 700), (112, 648), (98, 560), (112, 500), (94, 452)), rng, 7)
    if pips > 1:
        for side in (1, -1):
            spots = ((66, 588, 25), (32, 470, 17), (98, 636, 19), (88, 400, 15))[:pips]
            for cx, cy, r in spots:
                cx, cy = 375 + side * (cx - 375), cy - (rise if cy > 500 else 0)
                for turn in (.4, 2.4, 4.3):
                    leaf(canvas, cx, cy, r * 1.55, turn if side > 0 else pi - turn, "#2f3f2c", .5, int(cx))
                rose(canvas, cx, cy, r, colours["rose"], cx)

    # crest
    canvas.metal(union(polygon((375, -2), (384, 26), (375, 40), (366, 26)), mirror(stroke(spiral(402, 40, 15, pi, 1.1), 7, 3)),
                       mirror(stroke([(375, 56), (392, 52), (418, 54)], 8, 3))), 4, tones, rng, .9)
    canvas.metal(polygon((375, 24), (396, 50), (375, 84), (354, 50)), 6, tones, rng, 1., power=1.4)
    canvas.glow(polygon((375, 34), (388, 51), (375, 74), (362, 51)), light, 14, power)
    gem(canvas, 375, 52, 14, 21, stones, 4)

    # text cloth with an iron border
    def drape(inset):
        a, b, c, d, n = 58 + inset, 700 + inset, 692 - inset, 894 - inset, 26
        return polygon(*_curve((a + n, b), (a, b + n), -8), (a, b + n), (a, d - n), *_curve((a, d - n), (a + n, d), -8), (a + n, d),
                       (c - n, d), *_curve((c - n, d), (c, d - n), -8), (c, d - n), (c, b + n),
                       *_curve((c, b + n), (c - n, b), -8), (c - n, b))
    canvas.metal(drape(0), 5, tones, rng, 1., .06)
    cloth = drape(8)
    where = box_of(cloth, 1)
    m = cloth[where]
    gx, gy = x[where], y[where]
    pattern = _damask(gx - 375, gy - 806)
    depth = height(m, 24)
    calm = 1 - .45 * np.exp(-((gx - 375) / 250) ** 4 - ((gy - 806) / 74) ** 4)
    nap = noise(rng, m.shape, 2.) * .06 + noise(rng, m.shape, (60, 120)) * .10
    tone = rgb(colours["velvet"]) * (.66 + .42 * depth / 24 + .30 * pattern * calm + nap)[..., None]
    canvas.put(matte(tone, normals(pattern * calm * .8 - depth * .25), .06), m, where)
    for cx in (72, 678):
        for cy in (716, 880):
            ball(canvas, cx, cy, 6, "#6a5a4c" if pips < 4 else "#c89a44")

    # name plate with bat wings
    top = 634 - rise
    for side in (1, -1):
        _wing(canvas, side, top + rise * .4, rng, light, power)
    span = 708 - top
    plate = polygon(*_curve((84, top + 10), (112, top), -5), *_curve((112, top), (638, top), 5), *_curve((638, top), (666, top + 10), -5),
                    *_curve((666, top + 10), (690, top + span / 2), 8), *_curve((690, top + span / 2), (666, 700), 8),
                    *_curve((666, 700), (638, 708), -5), *_curve((638, 708), (112, 708), 5), *_curve((112, 708), (84, 700), -5),
                    *_curve((84, 700), (60, top + span / 2), 8), *_curve((60, top + span / 2), (84, top + 10), 8))
    canvas.metal(plate, 6, tones, rng, 1.)
    far = distance(plate)
    inner = band(far, -400, -7)
    where = box_of(inner, 1)
    depth = height(inner[where], 12)
    iron = rgb("#1a1518") * (.7 + .5 * depth / 12 + .10 * noise(rng, depth.shape, 40) + .06 * noise(rng, depth.shape, (2, 30)))[..., None]
    canvas.put(matte(iron, normals(-depth * .4 + noise(rng, depth.shape, 4) * .2), .10), inner[where], where)
    for cx in (80, 670):
        canvas.glow(ellipse(cx, top + span / 2, 7), light, 9, power)
        gem(canvas, cx, top + span / 2, 9, 13, stones, 4)

    # coffins for the numbers
    for cx, icon in ((108, _dagger(108, 919, 25)), (642, _ward(642, 916, 23))):
        box = _coffin(cx, 946, 66, 62, 74)
        flat(canvas, box, "#2c1e1a", 7, .4, .08, rng)
        canvas.metal((box - _coffin(cx, 946, 58.5, 55.5, 67.5)).clip(0, 1), 3.4, tones, rng, .9, drop=False)
        lid = _coffin(cx, 946, 57, 54, 66)
        where = box_of(lid, 1)
        depth = height(lid[where], 16)
        planks = noise(rng, depth.shape, (110, 5)) * .5 + noise(rng, depth.shape, (60, 14)) * .4
        tone = rgb("#40291f") * (.62 + .5 * depth / 16 + .22 * planks)[..., None]
        canvas.put(matte(tone, normals(planks * .8 - depth * .3), .06), lid[where], where)
        canvas.metal(icon, 3.2, tones if pips > 1 else ("#1c1a1e", "#5a575e", "#9a969e", "#c8c4cc", "#eeeaf0", "#ffffff"), rng, .8, rough=.02)

    # candles: every rarity step lights one more
    tray = union(rounded(196, 992, 554, 1002, 5), mirror(stroke(spiral(556, 984, 17, pi / 2, 1.1, -1), 7, 3)))
    canvas.metal(union(tray, polygon((330, 1000), (420, 1000), (398, 1012), (352, 1012))), 4, tones, rng, .9)
    for i, (cx, tall) in enumerate(((236, 44), (328, 60), (422, 52), (514, 40))):
        canvas.metal(rounded(cx - 17, 985, cx + 17, 994, 4), 3, tones, rng, .8)
        _candle(canvas, cx, 987, tall, i < pips, light, rng)
    return canvas.image()


FRAMES["Gothic Horror"] = _gothic


def _great_window(canvas, x, y, radius, tones, rng, light):
    """Large rose window: tracery with sixteen pointed panes, a ring of small circles and a flower in the middle."""
    gx, gy = grid()
    where = box_of(ellipse(x, y, radius + 24), 1)
    u, v = (gx - x)[where], (gy - y)[where]
    r, turn = np.hypot(u, v), np.arctan2(v, u)

    def pane(count, shift=0.):
        """Number of the pane, way to its middle line."""
        step = 2 * pi / count
        k = turn / step + shift
        return np.floor(k + .5).astype(int) % count, ((k + .5) % 1 - .5) * step

    shapes, tints = [], []
    n, a = pane(8)
    shapes.append(radius * .115 - np.hypot(r * np.cos(a) - radius * .235, r * np.sin(a) * 1.1))
    tints.append((n % 2, ("#f08a10", "#d8400e")))
    n, a = pane(16)
    out, side = r * np.cos(a), np.abs(r * np.sin(a))
    wide = np.tan(pi / 16) * out - radius * .014
    tip = radius * .185 - np.hypot(out - radius * .62, side + radius * .055)  # pointed head
    body = np.minimum(np.minimum(wide - side, out - radius * .375), radius * .13 - side)
    shapes.append(np.where(out > radius * .62, np.minimum(tip, wide - side), body))
    tints.append((n % 4, ("#a00818", "#4a0f86", "#b8101c", "#1c1c9a")))
    n, a = pane(16, .5)
    out, side = r * np.cos(a), np.abs(r * np.sin(a))
    shapes.append(radius * .098 - np.hypot(out - radius * .868, side))
    tints.append((n % 2, ("#c85a08", "#8a0a2a")))
    shapes.append(np.minimum(radius * .035 - np.hypot(out - radius * .705, side), out))
    tints.append((n * 0, ("#e09a20",)))
    shapes.append(radius * .10 - r)
    tints.append((n * 0, ("#ffd878",)))
    glass, colour = np.zeros(r.shape, np.float32), np.zeros((*r.shape, 3), np.float32)
    mottled = noise(rng, r.shape, 9) * .16 + noise(rng, r.shape, 3) * .06
    for shape_, (index, colours) in zip(shapes, tints):
        m = (shape_ * S + .5).clip(0, 1)
        tone = np.stack([rgb(c) for c in colours])[index]
        tone = tone * (1.02 + mottled * 1.6 + .6 * (shape_ / (radius * .1)).clip(0, 1) - .6 * np.exp(-(shape_ / 4) ** 2))[..., None]
        glass = np.maximum(glass, m)
        colour = colour * (1 - m[..., None]) + tone * m[..., None]
    disc = ellipse(x, y, radius)
    canvas.shadow(disc, 0, 6, 12, .9)
    canvas.put(colour, disc[where], where)
    stone_ = (disc[where] - glass).clip(0, 1)
    depth = height(stone_, 4)
    grain = noise(rng, r.shape, 3) * .3 + noise(rng, r.shape, 14) * .5
    canvas.put(matte(rgb("#5a4c56") * (.62 + .13 * depth + .08 * grain)[..., None], normals(depth * 1.3 + grain * .4), .08), stone_, where)
    canvas.metal(ellipse(x, y, radius + 12) - ellipse(x, y, radius - 2), 7, tones, rng, 1.)
    canvas.metal(ellipse(x, y, radius * .385) - ellipse(x, y, radius * .36), 3, tones, rng, 1., drop=False)


def _bat(x, y, size, tilt=0.):
    """Small flying bat."""
    c, s = cos(tilt), sin(tilt)
    half = [(0, -.10), (.07, -.24), (.11, -.10), *_curve((.11, -.10), (.55, -.36), -.10), *_curve((.55, -.36), (1, .02), -.10),
            *_curve((1, .02), (.66, .10), .07), *_curve((.66, .10), (.36, .16), .08), *_curve((.36, .16), (0, .34), .06), (0, .34)]
    points = half + [(-a, b) for a, b in half[::-1]]
    return polygon(*[(x + (a * c - b * s) * size, y + (a * s + b * c) * size) for a, b in points])


def _gothic_back(plate):
    colours = look("Gothic Horror", "Legendary")
    tones, light = colours["metal"], rgb("#ff4a2a")
    rng = np.random.default_rng(63)
    canvas = Canvas()
    _masonry(canvas, rng, "#4a4450")
    canvas.colour *= .62
    x, y = grid()
    # two tall windows, one upside down, share one night sky
    shape_ = _lancet(0, 0, left=96, right=654, top=44, spring=430)
    shape_ = np.maximum(shape_, shape_[::-1])
    far = distance(shape_)
    stone_ = rgb("#6a5f68")
    rolls = band(far, 5, 36)
    canvas.shadow(rolls, 0, 5, 9, .85)
    where = box_of(rolls, 2)
    f = far[where]
    round_ = np.sqrt((1 - ((f - 27.5) / 8.5) ** 2).clip(0, 1)) * 8.5 + np.sqrt((1 - ((f - 12.5) / 6) ** 2).clip(0, 1)) * 6
    pits = noise(rng, f.shape, 3) * .4 + noise(rng, f.shape, 11) * .8
    canvas.put(matte(stone_ * (.55 + .05 * round_ + .07 * pits)[..., None], normals(round_ + pits), .06), rolls[where], where)
    middle = np.hypot(x - 375, y - 525)
    clouds = noise(rng, (H, W), (60, 220)) * .5 + noise(rng, (H, W), (24, 90)) * .35
    sky = ramp((middle / 560 + clouds * .16).clip(0, 1), "#e0482c", "#a82a30", "#5e1a40", "#26102e", "#0e0716")
    canvas.put(sky, shape_)
    inner = (blur(1 - shape_, 14) * 1.5).clip(0, 1) * shape_
    canvas.put(rgb("#060307"), inner * .85)
    canvas.metal(band(far, -.5, 7), 3.6, tones, rng, .9)
    canvas.glow(ellipse(375, 525, 200), rgb("#ff7a40"), 46, .5)
    bats = union(*[_bat(*b) for b in ((262, 262, 58, .22), (500, 226, 44, -.25), (384, 150, 32, .1), (560, 330, 26, -.2),
                                     (488, 788, 58, pi + .22), (250, 824, 44, pi - .25), (366, 900, 32, pi + .1),
                                     (190, 720, 26, pi - .2))])
    canvas.put(rgb("#0a0409"), bats)
    _great_window(canvas, 375, 525, 192, tones, rng, light)
    for sy in (1, -1):
        for side in (1, -1):
            def way(*points):
                return smooth([(375 + side * (a - 375), 525 + sy * (b - 525)) for a, b in points], 110)
            _briar(canvas, way((20, 560), (70, 500), (112, 420), (66, 330), (40, 240), (92, 150), (180, 96)), rng, 11)
            _briar(canvas, way((60, 470), (30, 400), (88, 300), (70, 210), (28, 130), (60, 50)), rng, 8)
            for cx, cy, r in ((66, 66, 40), (112, 108, 24), (48, 330, 24), (150, 52, 21)):
                cx, cy = 375 + side * (cx - 375), 525 + sy * (cy - 525)
                for turn in (.4, 1.9, 3.3, 4.9):
                    leaf(canvas, cx, cy, r * 1.5, turn, "#2f3f2c", .5, int(cx))
                rose(canvas, cx, cy, r, "#b8101e", cx)
    if plate:
        _plate(canvas, plate, tones, rng, "#2a1016")
    return canvas.image()


BACKS["Gothic Horror"] = _gothic_back


# ---------------------------------------------------------------------------------------------------- Ocean Depths

LAYOUTS["Ocean Depths"] = {
    "window": (73, 56, 677, 632), "name": (126, 640, 624, 704), "text": (112, 742, 638, 890), "attack": (88, 926, 184, 990),
    "defense": (566, 926, 662, 990), "name_colour": "#fffdf2", "name_edge": "#06222e", "text_colour": "#0d3242",
    "number_colour": "#ffffff", "number_edge": "#04202c", "name_sizes": (48, 41),
    "label": (190, 1016, 560, 1038), "label_colours": ("#04202cd0", "#d6f4f0")}
RISE["Ocean Depths"] = 28
TALL["Ocean Depths"] = {"window": (73, 56, 677, 632), "name": (122, 612, 628, 706)}
LOOKS["Ocean Depths"] = {
    "Common": {"metal": ("#140f0a", "#3e2c1c", "#7c5a38", "#a98456", "#d8bc88", "#fff0cc"), "light": "#7cf0c8",
               "glow": .35, "enamel": "#1d6a5c", "coral": ("#d98a5a", "#c8a24e", "#8aa85a"),
               "sea": ("#5cc4b0", "#1f7d7c", "#0c4450", "#05212c"), "backdrop": ("#b8efe0", "#48aaa4", "#14555e")},
    "Rare": {"metal": ("#0a121c", "#2c4258", "#64829c", "#a0bcd0", "#dcecf6", "#ffffff"), "light": "#58c8ff",
             "glow": .6, "enamel": "#15568c", "coral": ("#3f9ae0", "#58d0d8", "#7a78e0"),
             "sea": ("#58b8e8", "#1c6cae", "#0a3568", "#041a38"), "backdrop": ("#b8e4fa", "#4896d0", "#123e78")},
    "Epic": {"metal": ("#150a24", "#443060", "#806aa4", "#b8a4d4", "#ead8f6", "#ffffff"), "light": "#d07aff",
             "glow": .85, "enamel": "#5a2a8c", "coral": ("#e058b8", "#a050e0", "#ff8ac0"),
             "sea": ("#a08ae8", "#5a3cb0", "#2a1a68", "#120a34"), "backdrop": ("#e4c8fa", "#8860cc", "#2c1a68")},
    "Legendary": {"metal": ("#2a1203", "#7a4309", "#c38518", "#edbb3f", "#ffe68e", "#fffbe0"), "light": "#ffd060",
                  "glow": 1., "enamel": "#a83420", "coral": ("#ff5a3c", "#ff9a3c", "#ff7a7a"),
                  "sea": ("#58d8d0", "#148a98", "#0a4664", "#052238"), "backdrop": ("#fff0c0", "#58c0b8", "#0e5468")}}


def _deep_sea(canvas, rng, tones, light, power):
    """Water that gets darker towards the ground, with sun rays, moving light and a sandy floor."""
    x, y = grid()
    sway = noise(rng, (H, W), (260, 420)) * .10 + noise(rng, (H, W), 60) * .02
    colour = ramp(((y + 24) / 1098 + sway).clip(0, 1), *tones)
    turn = np.arctan2(x - 250, y + 260)
    rays = np.interp(turn * 90, np.arange(-90, 91, 3), rng.random(61) ** 2)
    colour = colour + (rgb(tones[0]) * .5 + .3) * (blur(rays.astype(np.float32), 5) * np.exp(-(y + 24) / 420) * .55)[..., None]
    web = np.zeros((H, W), np.float32)
    for cell, weight in ((52, .6), (30, .4)):  # caustics: bright seams where two waves meet
        a, b = noise(rng, (H, W), cell), noise(rng, (H, W), cell)
        web += weight * np.exp(-(np.abs(a + b * .5) / .07) ** 1.2)
    colour = colour + rgb(tones[0]) * (web * .34 * np.exp(-(y + 24) / 700))[..., None]
    floor = 984 + 14 * np.sin(x / 120. + .6) + 9 * np.sin(x / 47.)
    wave = np.sin((y - floor) / 3.4 + np.sin(x / 38.) * 2.4 + x / 90.)
    sand = rgb("#d8c08a") * .55 + rgb(tones[1]) * .45
    sand = sand * (.62 + .10 * wave + .06 * noise(rng, (H, W), 2) + .14 * noise(rng, (H, W), 60))[..., None]
    canvas.put(colour, np.ones((H, W), np.float32))
    canvas.put(sand, ((y - floor) / 5).clip(0, 1))


def _bubble(canvas, x, y, radius, light, strength=1.):
    m = int((radius + 3) * S)
    cx, cy = int((x + BLEED) * S), int((y + BLEED) * S)
    where = (slice(max(cy - m, 0), max(min(cy + m, H), 0)), slice(max(cx - m, 0), max(min(cx + m, W), 0)))
    yy, xx = np.mgrid[where].astype(np.float32) / S - BLEED
    u, v = (xx - x) / radius, (yy - y) / radius
    r = np.hypot(u, v)
    rim = np.exp(-((r - .9) / .1) ** 2) * (.6 + .4 * (u * .5 + v * .7)) + .12 * (r < 1)
    spot = np.exp(-(((u + .38) / .2) ** 2 + ((v + .42) / .14) ** 2)) + .5 * np.exp(-(((u - .4) / .22) ** 2 + ((v - .46) / .1) ** 2))
    canvas.put(light * .4 + .6, ((rim * .75 + spot) * strength).clip(0, 1) * ((1 - r) * radius * S + .5).clip(0, 1), where)


def _weed(canvas, x, base, tall, lean, colour, rng, width=17.):
    """Kelp: a swinging stem with long leaves and small air bladders."""
    t = np.linspace(0, 1, 60)
    points = np.stack([x + lean * t ** 1.4 + 11 * np.sin(t * tall / 90 + x), base - tall * t], 1)
    limb(canvas, points, 6, 3, lambda bar: (rgb(colour) * .85, 0, .1), .45)
    way = np.linspace(0, 1, max(int(tall / 27), 2))[1:]
    for i, at in enumerate(way):
        px, py = (np.interp(at, t, points[:, k]) for k in (0, 1))
        side = 1 if i % 2 else -1
        size = width * 2.7 * (1.05 - .45 * at) * rng.uniform(.85, 1.15)
        angle = -pi / 2 + side * (.75 - .25 * at) + rng.normal(0, .12)
        tone = "#%02x%02x%02x" % tuple(int(255 * v) for v in (rgb(colour) * (.82 + .45 * at)).clip(0, 1))
        leaf(canvas, px + side * 3, py - 3, size, angle, tone, .30, abs(int(px)) + i)
        ball(canvas, px + side * 4, py - 3, 3.4, tone, False)


def _coral(canvas, x, y, size, angle, colour, rng, depth=0):
    """Branching coral with pale tips and small pores."""
    if size < 12 or depth > 4:
        return
    bend = rng.uniform(-.25, .25)
    end = (x + size * cos(angle + bend), y + size * sin(angle + bend))
    points = smooth([(x, y), (x + size * .5 * cos(angle), y + size * .5 * sin(angle)), end], 20)
    wide = max(17 - depth * 3.2, 6) * (size / 60) ** .35

    def paint(bar):
        t = bar.along / max(bar.length, 1)
        pores = noise(rng, bar.mask.shape, 3.2)
        return rgb(colour) * (.62 + .14 * depth + .22 * t + .16 * pores)[..., None], pores * 1.2, .16
    limb(canvas, points, wide, wide * .8, paint, .5)
    for i, turn in enumerate((-.62, .5) if depth % 2 else (-.5, .05, .62)):
        _coral(canvas, *end, size * rng.uniform(.6, .78), angle + turn + rng.uniform(-.12, .12), colour, rng, depth + 1)
    if (size * .7 < 12 or depth == 4) and -BLEED < end[0] < SIZE[0] + BLEED:
        ball(canvas, *end, wide * .5, "#fff0dc", False)


def _fan_shell(canvas, x, y, radius, colour, tones, rng):
    """Scallop: ribs that spread from the hinge at the bottom."""
    gx, gy = grid()
    u, v = gx - x, gy - (y + radius * .78)
    r, a = np.hypot(u, v), np.arctan2(u, -v)
    ribs = 9
    reach = radius * (1.62 + .055 * np.abs(np.cos(a * ribs / 1.25 * 1.)) - .16 * (a / 1.25) ** 2)
    mask = ((reach - r) * S + .5).clip(0, 1) * ((1.25 - np.abs(a)) * r * S + .5).clip(0, 1)
    ears = polygon((x - radius * .42, y + radius * .92), (x - radius * .5, y + radius * .52), (x, y + radius * .62),
                   (x + radius * .5, y + radius * .52), (x + radius * .42, y + radius * .92))
    flat(canvas, ears, rgb(colour) * .8, 6, .5, .1, rng)
    canvas.shadow(mask, 3, 6, 6, .7)
    where = box_of(mask, 2)
    r, a, reach = r[where], a[where], reach[where]
    rib = np.abs(np.cos(a * ribs / 1.25))
    rings = np.sin((r / reach) ** 1.6 * 34)
    t = (r / reach).clip(0, 1)
    tone = ramp(t, "#fff4e4", colour, "#fff0dc", colour, "#fffaf0") * (.66 + .34 * rib + .05 * rings)[..., None]
    dome = 14 * np.sqrt((1 - (2 * t - 1).clip(-1, 1) ** 2).clip(0, 1))
    canvas.put(matte(tone, normals(rib * 5 + rings * .5 + dome, 1.4), .22, 20), mask[where], where)


def _pearl(canvas, x, y, radius, tint="#fdf4ff"):
    canvas.shadow(ellipse(x, y, radius), 2, 4, 3, .6)
    m = int((radius + 2) * S)
    cx, cy = int((x + BLEED) * S), int((y + BLEED) * S)
    where = (slice(cy - m, cy + m), slice(cx - m, cx + m))
    yy, xx = np.mgrid[where].astype(np.float32) / S - BLEED
    u, v = (xx - x) / radius, (yy - y) / radius
    r = np.hypot(u, v)
    n = np.dstack((u, v, np.sqrt((1 - r * r).clip(0, 1))))
    shade = .58 + .5 * (n @ LIGHT).clip(0, 1) + .22 * np.exp(-((r - .84) / .12) ** 2) * ((u + v) * 1.6).clip(0, 1)
    sheen = np.dstack([np.cos(r * 3.4 + u * 1.2 + k) for k in (0, 2.1, 4.2)]) * .06
    colour = rgb(tint) * shade[..., None] + sheen + ((n @ HALF).clip(0, 1) ** 70)[..., None]
    canvas.put(colour, ((1 - r) * radius * S + .5).clip(0, 1), where)


def _trident(x, y, size):
    def arm(side):
        return union(stroke(smooth([(x, y + size * .02), (x + side * size * .34, y - size * .08), (x + side * size * .42, y - size * .66)], 30),
                            size * .16), polygon((x + side * size * .27, y - size * .56), (x + side * size * .43, y - size),
                                                 (x + side * size * .58, y - size * .56)))
    return union(arm(1), arm(-1), rounded(x - size * .075, y - size * .7, x + size * .075, y + size, 2),
                 polygon((x - size * .16, y - size * .6), (x, y - size * 1.1), (x + size * .16, y - size * .6)),
                 ellipse(x, y + size * .06, size * .13))


def _seashield(x, y, size):
    """Shield with two waves."""
    t = np.linspace(-1, 1, 40)
    waves = [stroke(np.stack([x + t * size, y + d * size + size * .13 * np.sin(t * 2.4 * pi)], 1), size * .14) for d in (-.22, .18)]
    return (shield(x, y, size) - union(*waves)).clip(0, 1)


def _swell(left, right, top, bottom, wave, count=3, phase=0.):
    """Panel with a wavy upper and lower edge."""
    t = np.linspace(0, 1, 90)
    up = [(left + (right - left) * a, top + wave * np.sin(a * count * 2 * pi + phase)) for a in t]
    low = [(left + (right - left) * a, bottom + wave * np.sin(a * count * 2 * pi + phase)) for a in t[::-1]]
    return up, low


def _ocean(rarity, rise):
    colours = look("Ocean Depths", rarity)
    tones, stones, light = colours["metal"], colours["gem"], rgb(colours["light"])
    power, pips, corals = colours["glow"], colours["pips"], colours["coral"]
    rng = np.random.default_rng(71)
    canvas = Canvas()
    _deep_sea(canvas, rng, colours["sea"], light, power)
    x, y = grid()

    kelp = ("#4f8a3a", "#3a7440", "#7a9a3c") if rarity != "Epic" else ("#5a4a9c", "#7a3c90", "#3f5a9c")
    for side in (1, -1):  # kelp forest at both sides
        for i, (cx, base, tall, lean) in enumerate(((4, 1000, 830, 12), (40, 1016, 560, -10), (18, 1020, 400, 16))):
            _weed(canvas, 375 + side * (cx - 375), base, tall * rng.uniform(.94, 1.06), side * lean, kelp[i % 3], rng, 19)
    for i in range(38):
        bx = rng.uniform(4, 746)
        _bubble(canvas, bx, rng.uniform(6, 880), rng.uniform(2.5, 9), light, .9)

    # porthole
    centre, rx, ry = (375, 344), 302, 288
    opening = ellipse(*centre, rx, ry)
    radius = np.hypot((x - 375) / rx, (y - 344) / ry)
    far = (radius - 1) * 295
    canvas.metal(band(far, 0, 42), 7, tones, rng, 1.3, .05)
    turn = np.arctan2((y - 344) / ry, (x - 375) / rx)
    groove = band(far, 10, 31)
    where = box_of(groove, 1)
    rope = np.sin(turn[where] * 74 + (far[where] - 20) / 21 * 2.6)
    f = (far[where] - 20.5) / 10.5
    tone = rgb(colours["enamel"]) * (.62 + .30 * np.sqrt((1 - f ** 2).clip(0, 1)) + .16 * (rope > -.2))[..., None]
    canvas.put(matte(tone, normals(np.sqrt((1 - f ** 2).clip(0, 1)) * 6 + (rope.clip(-.6, .6)) * 1.3), .16, 20), groove[where], where)
    canvas.metal(union(band(far, 8.5, 11.5), band(far, 30, 33)), 1.6, tones, rng, .8, drop=False)
    hole(canvas, opening, "#02141c", 12, .9)
    canvas.glow(band(far, -1, 4), light, 12, power * .8)
    canvas.metal(band(far, -.5, 5), 2.6, tones, rng, .8, drop=False)
    glass = np.exp(-((np.hypot(x - 375 + 26, y - 344 + 30) - 262) / 7) ** 2) * ((turn > -2.6) & (turn < -1.9)) * opening
    canvas.put(np.ones(3, np.float32), blur(glass, 2.5) * .34)
    for i in range(12):
        a = i * pi / 6 + pi / 12
        px, py = 375 + (rx + 21) * cos(a), 344 + (ry + 21) * sin(a)
        canvas.metal(ellipse(px, py, 13), 5, tones, rng, .9)
        canvas.metal(ellipse(px, py, 7), 5, tones, rng, .8, drop=False)
        canvas.engrave(stroke([(px - 5 * cos(a + .6), py - 5 * sin(a + .6)), (px + 5 * cos(a + .6), py + 5 * sin(a + .6))], 1.8), .7)

    # corals grow from the lower corners
    for side in (1, -1):
        for i, (cx, base, size, lean) in enumerate(((20, 720, 50, .15), (4, 650, 40, .35), (40, 900, 40, .12))):
            _coral(canvas, 375 + side * (cx - 375), base, size, -pi / 2 + side * lean, corals[i], rng)

    # text on mother-of-pearl
    up, low = _swell(70, 680, 722, 902, 5, 2)
    pearl = polygon(*up, (688, 740), (688, 884), *low, (62, 884), (62, 740))
    canvas.metal(pearl, 5, tones, rng, 1.)
    up, low = _swell(78, 672, 730, 894, 5, 2)
    inner = polygon(*up, (680, 744), (680, 880), *low, (70, 880), (70, 744))
    where = box_of(inner, 1)
    m = inner[where]
    flow = noise(rng, m.shape, (50, 150)) * 1.2 + noise(rng, m.shape, 26) * .4 + (x[where] + y[where] * .7) / 260
    sheen = np.dstack([.5 + .5 * np.cos(flow * 5 + k) for k in (0, 2.1, 4.2)])
    depth = height(m, 20)
    lively = np.exp(-(distance_transform(m) / 34) ** 2)  # calm behind the text
    base = rgb("#f3efe6") * .95 + (sheen - .5) * (.05 + .11 * lively)[..., None]
    ridges = np.sin(flow * 26) * (.02 + .10 * lively)
    canvas.put(matte(base * (.80 + .16 * depth / 20)[..., None], normals(ridges - depth * .15), .06), m, where)

    # name on an enamel wave with curling ends
    top = 634 - rise
    up, low = _swell(70, 680, top, 712, 6, 1, pi)
    for side in (1, -1):
        def way(*points):
            return smooth([(375 + side * (a - 375), b) for a, b in points], 60)
        middle = (top + 712) / 2
        curl = union(stroke(way((92, 706), (48, 702), (22, middle + 12), (24, middle - 18), (46, middle - 28), (62, middle - 12), (52, middle + 2)), 20, 7),
                     stroke(way((96, 712), (58, 716), (30, 708), (12, 690)), 10, 2))
        canvas.metal(curl, 7, tones, rng, 1.1)
    plate = polygon(*up, *low)
    canvas.metal(plate, 6, tones, rng, 1.)
    far = distance(plate)
    inner = band(far, -400, -7)
    where = box_of(inner, 1)
    depth = height(inner[where], 16)
    flow = np.sin(y[where] / 5.2 + 1.8 * np.sin(x[where] / 46.) + noise(rng, depth.shape, (30, 120)) * 1.6)
    tone = rgb(colours["enamel"]) * (.62 + .45 * depth / 16 + .10 * flow)[..., None]
    canvas.put(matte(tone, normals(depth * .35 + flow * .35), .20, 30), inner[where], where)

    # scallops for the numbers, a trident and a turtle shell beside them
    for cx, side in ((136, 1), (614, -1)):
        _fan_shell(canvas, cx, 950, 58, corals[0], tones, rng)
        well = ellipse(cx, 958, 50, 36)
        canvas.metal(well, 4, tones, rng, .9)
        flat(canvas, ellipse(cx, 958, 45, 31), "#0a3444" if rarity != "Epic" else "#241450", 9, drop=False)
        icon = _trident(252, 962, 35) if side > 0 else _seashield(499, 960, 32)
        canvas.metal(icon, 3.4, tones, rng, .9, rough=.02)
    # clam with one pearl for every rarity step
    for i in range(4):
        px, py = 375 + (i - 1.5) * 42, 968 - (6 if i in (1, 2) else 0)
        canvas.metal(ellipse(px, py, 19, 19), 5, tones, rng, .9)
        flat(canvas, ellipse(px, py, 14.5), "#05202c", 4, drop=False)
        if i < pips:
            canvas.glow(ellipse(px, py, 12), light, 13, .7 * power)
            _pearl(canvas, px, py, 13)
    if pips > 2:  # shell crown on top of the porthole
        _fan_shell(canvas, 375, 30, 30, corals[0], tones, rng)
        canvas.metal(ellipse(375, 50, 15), 4, tones, rng, .9)
        _pearl(canvas, 375, 50, 11 if pips < 4 else 12, "#fff4d8" if pips > 3 else "#fdf0ff")
    for i in range(9):
        _bubble(canvas, rng.uniform(210, 540), rng.uniform(900, 940), rng.uniform(2, 6), light, .8)
    return canvas.image()


FRAMES["Ocean Depths"] = _ocean


def _ocean_back(plate):
    colours = look("Ocean Depths", "Legendary")
    tones, light, corals = colours["metal"], rgb("#58e8e0"), colours["coral"]
    rng = np.random.default_rng(73)
    canvas = Canvas()
    _deep_sea(canvas, rng, ("#48c8c8", "#127a90", "#0a4468", "#052040"), light, 1.)
    x, y = grid()
    for side in (1, -1):
        for i, (cx, base, tall, lean) in enumerate(((8, 1010, 900, 26), (52, 1030, 640, -14), (100, 1034, 340, 24))):
            _weed(canvas, 375 + side * (cx - 375), base, tall, side * lean, ("#4f8a3a", "#3a7440", "#7a9a3c")[i % 3], rng, 25)
    school = np.zeros((H, W), np.float32)
    for fx, fy, size in ((150, 96, 30), (218, 70, 24), (206, 128, 27), (280, 104, 22), (292, 150, 20), (352, 82, 19), (352, 128, 17), (410, 108, 15)):
        body = polygon(*_curve((fx - size, fy), (fx + size * .7, fy), -size * .34), *_curve((fx + size * .7, fy), (fx - size, fy), -size * .34))
        school = union(school, body, polygon((fx + size * .5, fy), (fx + size * 1.1, fy - size * .34), (fx + size * .94, fy), (fx + size * 1.1, fy + size * .34)))
    canvas.put(rgb("#0b5a70"), school * .62)
    for side in (1, -1):
        for i, (cx, base, size, lean) in enumerate(((84, 1016, 96, .12), (214, 1030, 74, -.12), (12, 900, 66, .45), (320, 1036, 46, .1))):
            _coral(canvas, 375 + side * (cx - 375), base, size, -pi / 2 + side * lean, corals[i % 3], rng)
    for i in range(60):
        _bubble(canvas, rng.uniform(10, 740), rng.uniform(10, 980), rng.uniform(3, 15), light, .9)
    # compass wheel of tentacle-like waves around a great shell
    ring = np.hypot(x - 375, y - 525)
    canvas.shadow(ellipse(375, 525, 268), 0, 8, 14, .6)
    canvas.metal(band(ring, 226, 266), 8, tones, rng, 1.3, .05)
    turn = np.arctan2(y - 525, x - 375)
    f = (ring - 246) / 12
    rope = np.sin(turn * 60 + f * 1.4)
    tone = rgb("#0e5a74") * (.6 + .32 * np.sqrt((1 - f ** 2).clip(0, 1)) + .16 * (rope > -.2))[..., None]
    canvas.put(matte(tone, normals(np.sqrt((1 - f ** 2).clip(0, 1)) * 6 + rope.clip(-.6, .6) * 1.3), .16, 20), band(ring, 234, 258))
    canvas.put(ramp((ring / 226).clip(0, 1), "#2aa0b0", "#0e5a78", "#062c48"), band(ring, -9, 226))
    canvas.put(rgb("#02141c"), (blur(1 - band(ring, -9, 226), 12) * 1.4).clip(0, 1) * band(ring, -9, 226) * .7)
    for i in range(8):
        a = i * pi / 4 + pi / 8
        px, py = 375 + 246 * cos(a), 525 + 246 * sin(a)
        canvas.metal(ellipse(px, py, 19), 6, tones, rng, .9)
        _pearl(canvas, px, py, 12)
    arms = np.zeros((H, W), np.float32)
    for i in range(8):  # curling waves
        a = i * pi / 4
        points = [(375 + r * cos(a + t), 525 + r * sin(a + t)) for r, t in ((60, 0), (110, .1), (160, .34), (196, .66), (184, .92), (160, .88), (166, .74))]
        arms = np.maximum(arms, stroke(smooth(points, 60), 24, 5))
    canvas.metal(arms, 9, tones, rng, 1.2)
    if plate:
        _plate(canvas, plate, tones, rng, "#0a3c50")
        return canvas.image()
    _fan_shell(canvas, 375, 515, 92, corals[0], tones, rng)
    canvas.metal(ellipse(375, 545, 42), 7, tones, rng, 1.)
    canvas.glow(ellipse(375, 545, 32), rgb("#fff0d0"), 20, .7)
    _pearl(canvas, 375, 545, 33)
    return canvas.image()


BACKS["Ocean Depths"] = _ocean_back


# ---------------------------------------------------------------------------------------------------- Wild Forest

LAYOUTS["Wild Forest"] = {
    "window": (42, 44, 708, 640), "name": (116, 640, 634, 702), "text": (106, 736, 644, 884), "attack": (66, 924, 166, 990),
    "defense": (584, 924, 684, 990), "name_colour": "#fff3d2", "name_edge": "#22140a", "text_colour": "#2b2a1c",
    "number_colour": "#fff8e2", "number_edge": "#22140a", "name_weight": 1, "name_sizes": (46, 40),
    "label": (190, 1014, 560, 1036), "label_colours": ("#10180cd8", "#dfe6c0")}
RISE["Wild Forest"] = 28
TALL["Wild Forest"] = {"window": (42, 44, 708, 640), "name": (112, 612, 638, 704)}
LOOKS["Wild Forest"] = {
    "Common": {"light": "#b8e04a", "glow": .35, "moss": "#6f9a2e", "leaves": ("#5f8a30", "#7aa23a", "#47702c"), "cap": "#a8683a",
               "mist": ("#b8d088", "#4f7a3c", "#1c3a22", "#0c1c12"), "antler": ("#8a7a5c", "#d8c8a0"),
               "backdrop": ("#e4eeb8", "#8fb868", "#3c6a3c")},
    "Rare": {"light": "#4ae0ff", "glow": .8, "moss": "#3f8a6a", "leaves": ("#2f7a6a", "#48988a", "#235c5c"), "cap": "#2f9ad8",
             "mist": ("#98d8d8", "#2f7484", "#123c50", "#081c2a"), "antler": ("#6a8090", "#d0e4ec"),
             "backdrop": ("#c8f0f0", "#5cb0b8", "#1c5468")},
    "Epic": {"light": "#e070ff", "glow": .9, "moss": "#6a5a9c", "leaves": ("#6a4a90", "#8a5cb0", "#4c3674"), "cap": "#c040d0",
             "mist": ("#d0a8e0", "#6a4490", "#30204e", "#160c28"), "antler": ("#7a6a94", "#eadcf8"),
             "backdrop": ("#f0d4f4", "#a878c4", "#46286c")},
    "Legendary": {"light": "#ffc23a", "glow": 1., "moss": "#a08a2a", "leaves": ("#d08a20", "#e8a830", "#b8541c"), "cap": "#d8341c",
                  "mist": ("#ffe89a", "#a08a34", "#35421c", "#131a0c"), "antler": ("#b87a18", "#ffe48a"),
                  "backdrop": ("#fff0b8", "#f0b050", "#a85424")}}
BARK = ("#1e1610", "#574332", "#9c8262")


def _thicket(canvas, rng, mist, light, power, middle=(375, 330)):
    """Misty forest: layers of trunks, the far ones pale and the near ones dark."""
    x, y = grid()
    far = np.hypot((x - middle[0]) / 520, (y - middle[1]) / 640) + noise(rng, (H, W), 180) * .10
    canvas.put(ramp(far.clip(0, 1), *mist), np.ones((H, W), np.float32))
    fog = noise(rng, (H, W), (70, 330)) * .5 + noise(rng, (H, W), (30, 150)) * .25
    for depth, (count, wide, soft) in enumerate(((15, 15, 3.4), (9, 26, 1.8), (5, 40, .9))):
        trunks = np.zeros((H, W), np.float32)
        for i in range(count):
            cx = (i + rng.uniform(.15, .85)) * 800 / count - 25
            part = (slice(None), slice(max(int((cx - 135 + BLEED) * S), 0), max(int((cx + 135 + BLEED) * S), 1)))
            gx, gy = x[part], y[part]
            bend = noise(rng, (H, 2), (300, 9))[:, :1] * 26 + (gy - 525) * rng.uniform(-.05, .05)
            half = wide * rng.uniform(.35, .6) * (1 + .5 * ((gy - 700) / 350).clip(0, 1) ** 2)
            trunk = ((half - np.abs(gx - cx - bend)) * S).clip(0, 1)
            for _ in range(2):  # a bare branch
                by, side = rng.uniform(40, 1000), rng.choice((-1, 1))
                rows = slice(max(int((by - 95 + BLEED) * S), 0), int((by + 30 + BLEED) * S))
                reach, lift = (gx[rows] - cx) * side, gy[rows] - by
                branch = ((half[rows] * .3 * (1 - reach / 130).clip(0, 1) - np.abs(lift + reach * .55 + 14 * np.sin(reach / 24.))) * S).clip(0, 1)
                trunk[rows] = np.maximum(trunk[rows], branch * (reach > 0))
            trunks[part] = np.maximum(trunks[part], trunk)
        tone = rgb(mist[2]) * (1. - .28 * depth) + rgb(mist[1]) * (.42 - .20 * depth)
        canvas.put(tone, blur(trunks, soft) * (.55 + .15 * depth) * (.86 + .3 * fog).clip(0, 1))
        canvas.put(rgb(mist[1]) * .8 + rgb(mist[0]) * .1, ((fog + .12) * (1.15 - far) * .55).clip(0, .5))
    canvas.put(rgb(mist[3]), ((far - .5) * 1.1).clip(0, .8))


def _bark(rng, moss=None, amount=.0, tones=BARK, age=1.):
    """Paint for limbs: deep furrows along the branch, moss where it faces the sky."""
    def paint(bar):
        ridge = bar.grain(rng, 46, 5) * .6 + bar.grain(rng, 20, 9) * .4
        furrow = np.abs(ridge)
        t = (.30 + 1.5 * furrow + .12 * bar.grain(rng, 9, 6)).clip(0, 1)
        colour = ramp(t, *tones)
        bumps = furrow * np.minimum(bar.radius * .5, 7) * age
        if moss is not None:
            up = -normals(bar.height, 1.5)[..., 1]
            wet = noise(rng, bar.mask.shape, 26) * .5 + noise(rng, bar.mask.shape, 7) * .3
            cover = ((up * .9 + wet + amount - .62) * 5).clip(0, 1)
            fluff = noise(rng, bar.mask.shape, 2.6)
            green = rgb(moss) * (.72 + .42 * fluff + .3 * up)[..., None]
            colour = colour * (1 - cover[..., None]) + green * cover[..., None]
            bumps = bumps * (1 - cover) + cover * (2.2 + 1.8 * fluff)
        return colour, bumps, .05
    return paint


def _hollow(theta, grow=0., rise=0):
    """Edge of the picture: an uneven hollow between the branches."""
    wobble = 9 * np.sin(3 * theta + .7) + 6 * np.sin(5 * theta + 2.1) + 4 * np.sin(8 * theta)
    c, s = np.cos(theta), np.sin(theta)
    round_ = (np.abs(c / (308 + grow)) ** 2.7 + np.abs(s / (278 + grow)) ** 2.7) ** (-1 / 2.7)
    return 375 + (round_ + wobble) * c, 340 + (round_ + wobble) * s


def _mushroom(canvas, x, base, tall, wide, colour, light, power, rng, lean=0.):
    stem = smooth([(x, base), (x + lean * .4, base - tall * .5), (x + lean, base - tall)], 24)
    limb(canvas, stem, wide * .34, wide * .22, lambda bar: (rgb("#e2d6b8") * (.8 + .16 * bar.grain(rng, 20, 7))[..., None], bar.grain(rng, 14, 6) * .5, .05), .5)
    cx, cy = x + lean, base - tall
    under = ellipse(cx, cy + 1, wide * .5, wide * .15)
    flat(canvas, under, "#b8a27a", 4)
    canvas.glow(under, light, 9, .9 * power)
    t = np.linspace(pi, 2 * pi, 40)
    cap = polygon(*[(cx + wide * .56 * cos(a), cy + 3 + wide * .52 * sin(a) * (1 if a < pi else 1)) for a in t],
                  *_curve((cx + wide * .56, cy + 3), (cx - wide * .56, cy + 3), -wide * .10))
    where = box_of(cap, 2)
    canvas.shadow(cap, 1, 3, 3, .5)
    depth = height(cap[where], wide * .42)
    gx, gy = (v[where] for v in grid())
    v = ((gy - cy + wide * .5) / (wide * .5)).clip(0, 1)
    tone = rgb(colour) * (1.12 - .45 * v)[..., None] + light * (.35 * power * v ** 3)[..., None]
    dots = np.zeros_like(v)
    for u, w, r in ((-.28, .42, .07), (.02, .24, .085), (.27, .46, .065), (-.08, .60, .05), (.14, .66, .045), (-.42, .70, .045)):
        dots = np.maximum(dots, ((r * wide - np.hypot(gx - cx - u * wide, (gy - cy + wide * .5 - w * wide * .5) * 1.25)) * S + .5).clip(0, 1))
    tone = tone * (1 - dots[..., None]) + rgb("#fff2dc") * dots[..., None]
    canvas.put(matte(tone, normals(depth * 1.1 + dots * 1.2), .28, 26), cap[where], where)


def _fern(canvas, x, y, length, angle, colour, seed=0, curl=.5):
    t = np.linspace(0, 1, 26)
    a = angle + curl * t ** 1.5
    step = length / 25
    px, py = x + np.cumsum(np.cos(a)) * step, y + np.cumsum(np.sin(a)) * step
    canvas.put(rgb(colour) * .6, stroke(np.stack([px, py], 1), 3, 1.2))
    dark = "#%02x%02x%02x" % tuple(int(215 * v) for v in rgb(colour))
    for i in range(1, 26, 2):
        u = i / 25
        size = length * .40 * (1 - u) ** .8 * min(1, .55 + 3 * u) + 4
        for side in (1, -1):
            leaf(canvas, px[i], py[i], size, a[i] + side * (1.22 - .35 * u), colour if side > 0 else dark, .24, seed + i)


def _eyes(canvas, x, y, size, light, gap=1.9, tilt=.2):
    """Somebody is watching."""
    for side in (-1, 1):
        cx = x + side * size * gap / 2
        shape_ = polygon(*_curve((cx - size * .62, y + side * tilt * size), (cx + size * .62, y - side * tilt * size), -size * .36),
                         *_curve((cx + size * .62, y - side * tilt * size), (cx - size * .62, y + side * tilt * size), -size * .42))
        canvas.glow(shape_, light, size * .8, .9)
        canvas.put(light * .75 + .25, shape_)
        canvas.put(rgb("#0c0a08"), ellipse(cx, y, size * .10, size * .34) * shape_)


def _slice(canvas, x, y, radius, rng):
    """Cut trunk with rings, cracks and a rim of bark."""
    gx, gy = grid()
    turn = np.arctan2(gy - y, gx - x)
    edge = radius * (1 + .035 * np.sin(turn * 5 + x) + .02 * np.sin(turn * 11 + 1) + .015 * np.sin(turn * 23))
    r = np.hypot(gx - x, gy - y)
    outer = ((edge - r) * S + .5).clip(0, 1)
    canvas.shadow(outer, 3, 6, 6, .7)
    where = box_of(outer, 2)
    r, edge, turn = r[where], edge[where], turn[where]
    rough = noise(rng, r.shape, 4) * .5 + np.sin(turn * 46 + noise(rng, r.shape, 16) * 3) * .5
    canvas.put(matte(ramp((.4 + .3 * rough).clip(0, 1), *BARK), normals(height(outer[where], 7) + rough * 1.4), .05), outer[where], where)
    inside = ((edge - 8 - r) * S + .5).clip(0, 1)
    rings = (r + noise(rng, r.shape, 34) * 5) / edge
    phase = (rings * 9) % 1
    crack = np.zeros_like(r)
    for a in (.7, 2.5, 4.6):
        off = np.abs((turn - a + pi) % (2 * pi) - pi) * r
        crack = np.maximum(crack, np.exp(-(off / (.4 + 2.2 * (rings - .35).clip(0, 1))) ** 2) * (rings > .42))
    tone = rgb("#b98a50") * (1.04 - .30 * phase ** 3 - .20 * rings - .22 * np.exp(-(rings / .45) ** 2) + .05 * noise(rng, r.shape, 3))[..., None]
    tone = tone * (1 - .7 * crack)[..., None]
    canvas.put(matte(tone, normals(-phase ** 3 * .8 - crack * 2), .05), inside, where)


def _claws(x, y, size):
    """Three claws."""
    out = []
    for i, (dx, tall) in enumerate(((-.62, .84), (0, 1.), (.62, .84))):
        cx = x + dx * size
        out.append(polygon(*_curve((cx + size * .27, y - size * .62 * tall), (cx - size * .24, y + size * tall), -size * .20),
                           *_curve((cx - size * .24, y + size * tall), (cx - size * .27, y - size * .62 * tall), size * .10)))
        out.append(ellipse(cx, y - size * .64 * tall, size * .28, size * .24))
    return union(*out)


def _oakshield(x, y, size):
    """Round shield with the ribs of a leaf."""
    vein = [stroke([(x, y - size * .62), (x, y + size * .7)], size * .11)]
    for k in (-.3, .04, .38):
        for side in (1, -1):
            vein.append(stroke([(x, y + size * (k + .16)), (x + side * size * (.52 - abs(k) * .3), y + size * (k - .16))], size * .09))
    body = polygon(*_curve((x, y - size), (x, y + size * 1.06), -size * .84), *_curve((x, y + size * 1.06), (x, y - size), -size * .84))
    return (body - union(*vein)).clip(0, 1)


def _antlers(canvas, tones, rng, light, power):
    def paint(bar):
        grain = bar.grain(rng, 34, 5)
        t = (.35 + .5 * bar.along / max(bar.length, 1) + .25 * grain).clip(0, 1)
        return ramp(t, *tones), grain * .8, .30
    for side in (1, -1):
        def way(*points):
            return smooth([(375 + side * a, b) for a, b in points], 60)
        beam = way((14, 74), (60, 60), (118, 58), (176, 44), (222, 16))
        tines = (way((70, 60), (74, 34), (92, 12)), way((122, 58), (132, 32), (156, 8)), way((172, 46), (204, 54), (236, 50)),
                 way((38, 66), (30, 44), (36, 24)))
        if power:
            canvas.glow(stroke(beam, 16, 6), light, 16, .5 * power)
        for tine in tines:
            limb(canvas, tine, 17, 4, paint, .5)
        limb(canvas, beam, 28, 6, paint, .5)


def _forest(rarity, rise):
    colours = look("Wild Forest", rarity)
    light, power, pips, moss = rgb(colours["light"]), colours["glow"], colours["pips"], colours["moss"]
    tones, stones, leaves = colours["metal"], colours["gem"], colours["leaves"]
    rng = np.random.default_rng(81)
    canvas = Canvas()
    _thicket(canvas, rng, colours["mist"], light, power)
    x, y = grid()
    for side in (1, -1):  # ferns in the corners
        def at(v):
            return 375 + side * (v - 375)

        def turn(a):
            return a if side > 0 else pi - a
        for i, (fx, fy, size, a) in enumerate(((-24, 150, 150, -.75), (-20, 60, 190, .12), (-22, 210, 110, -.9), (-20, 830, 130, -.95),
                                               (-20, 900, 120, -.35), (-14, 1050, 180, -1.15), (30, 1070, 170, -.75))):
            _fern(canvas, at(fx), fy, size, turn(a), leaves[i % 3], i, .7 * side)

    # hollow for the picture, then the branches that grow around it
    theta = np.linspace(0, 2 * pi, 260)
    opening = polygon(*zip(*_hollow(theta)))
    canvas.put(rgb(colours["mist"][3]) * .55, (blur(opening, 15) * 2.4).clip(0, 1) * .94)  # deep shade between the branches
    hole(canvas, opening, "#0a0c06", 14, .95)
    ways = ((-2.9, 4.6, 17, 7, 3, 0., 40, 16), (.3, 4.2, 26, 9, 4, 1.6, 34, 12), (2.2, 4.4, 8, 8, 5, 3., 28, 10),
            (-1.2, 3.6, 20, 11, 3, 4.4, 32, 11), (3.6, 3.4, 13, 10, 6, 2.2, 24, 9), (1.2, 3.0, 30, 9, 5, .4, 22, 8))
    for i, (start, turn_, grow, swing, waves, phase, wide, end) in enumerate(ways):
        t = np.linspace(start, start + turn_, 170)
        u = np.linspace(0, 1, 170)
        away = grow + swing * np.sin(waves * t + phase) + 26 * (u.clip(.86, 1) - .86) / .14 + 20 * (.10 - u.clip(0, .10)) / .10
        points = np.stack(_hollow(t, 0), 1)
        middle = np.array([375, 340])
        out = points - middle
        points = points + out / np.linalg.norm(out, axis=1, keepdims=True) * away[:, None]
        limb(canvas, points, wide, end, _bark(rng, moss, .05 + .05 * (i % 2)), .7, lambda a: (.55 + .45 * np.minimum(a * 9, 1)) * (
            1 + .13 * np.sin(a * 23 + i) + .07 * np.sin(a * 61)))
    for i in range(20):  # young leaves on the branches
        a = rng.uniform(-pi, pi)
        if .9 < a < 2.2:
            continue
        px, py = _hollow(np.array([a]), rng.uniform(14, 40))
        leaf(canvas, px[0], py[0], rng.uniform(20, 34), a + rng.uniform(-1, 1), leaves[i % 3], .46, i)
    if pips > 2:
        _antlers(canvas, colours["antler"], rng, light, power)
    for side in (1, -1):
        for mx, base, tall, wide, lean in ((74, 634, 46, 50, -8), (40, 640, 30, 38, -6), (110, 640, 26, 30, 5)):
            _mushroom(canvas, 375 + side * (mx - 375), base, tall, wide, colours["cap"], light, power, rng, side * lean)
    if pips < 3:
        for mx, base, tall, wide, lean in ((352, 66, 20, 26, -5), (386, 68, 32, 38, 3)):
            _mushroom(canvas, mx, base, tall, wide, colours["cap"], light, power, rng, lean)
    _eyes(canvas, 30, 432, 14, light)
    _eyes(canvas, 722, 330, 12, light, tilt=-.2)
    if pips > 1:
        _eyes(canvas, 722, 758, 13, light)

    # birch bark for the text
    t = np.linspace(0, 1, 170)
    ragged = [np.interp(t, np.linspace(0, 1, 60), rng.normal(0, 1.7, 60)) + 3 * np.sin(t * 9 + k) for k in range(2)]
    left, top, right, bottom = 78, 714, 672, 902
    sheet = polygon(*zip(left + (right - left) * t, top + ragged[0]), *_curve((right, top), (right - 2, bottom), -7),
                    *zip(right - (right - left) * t, bottom + ragged[1]), *_curve((left, bottom), (left + 2, top), -7))
    canvas.shadow(sheet, 3, 8, 8, .75)
    where = box_of(sheet, 2)
    m = sheet[where]
    gx, gy = x[where], y[where]
    paper = noise(rng, m.shape, (3, 90)) * .5 + noise(rng, m.shape, (24, 200)) * .5
    edges = np.exp(-(distance_transform(m) / 40) ** 2)
    paper = paper * (.35 + .65 * edges)
    colour = ramp((.6 + .5 * paper).clip(0, 1), "#d9cdb4", "#efe8d8", "#fbf8ee")
    marks = np.zeros_like(m)
    for _ in range(64):
        mx, my, size = rng.uniform(left, right), rng.uniform(top + 8, bottom - 8), rng.uniform(6, 34)
        edge = min(mx - left, right - mx) < 46 or min(my - top, bottom - my) < 20
        marks = np.maximum(marks, np.exp(-((gx - mx) / size) ** 4 - ((gy - my) / rng.uniform(1., 2.2)) ** 2) * (.85 if edge else .07))
    colour = colour * (1 - .78 * marks)[..., None] + rgb("#3a2a20") * (.12 * marks)[..., None]
    curl = np.exp(-((gx - left) / 13) ** 2) + np.exp(-((right - gx) / 13) ** 2)
    lip = np.exp(-(distance_transform(m) / 3.2) ** 2)
    colour = colour * (1 - .34 * curl)[..., None] * (1 - .5 * lip)[..., None] + rgb("#a8683a") * (.45 * lip)[..., None]
    canvas.put(matte(colour, normals(height(m, 4) + paper * .8 + curl * 4), .04), m, where)
    for px in (98, 652):
        for py in (730, 886):
            limb(canvas, [(px - 7, py - 3), (px + 7, py + 3)], 9, 7, _bark(rng), .6)

    # half a log for the name
    top, low = 632 - rise, 710
    middle, half = (top + low) / 2, (low - top) / 2
    log = smooth([(40, middle + 3), (200, middle - 2), (375, middle + 1), (560, middle - 2), (710, middle + 2)], 80)
    limb(canvas, log, half * 2 + 4, half * 2, _bark(rng, moss, .10), .75, lambda a: 1 + .03 * np.sin(a * 26) + .02 * np.sin(a * 57))
    t = np.linspace(0, 1, 60)
    up = [(96 + 558 * a, top + 9 + 2.4 * np.sin(a * 17) + 14 * abs(2 * a - 1) ** 12) for a in t]
    down = [(96 + 558 * a, low - 8 + 2.2 * np.sin(a * 13 + 2) - 14 * abs(2 * a - 1) ** 12) for a in t[::-1]]
    face = polygon(*up, *down)
    where = box_of(face, 2)
    grain = noise(rng, face[where].shape, (4, 220)) * .6 + noise(rng, face[where].shape, (9, 120)) * .5
    lines = np.sin((y[where] - middle + noise(rng, face[where].shape, (40, 260)) * 12) / 2.3)
    tone = ramp((.42 + .32 * grain + .10 * lines).clip(0, 1), "#4a2a14", "#7c4c24", "#a8713a")
    canvas.engrave(face, .55)
    canvas.put(matte(tone, normals(-height(face[where], 7) * .8 + grain), .05), face[where], where)
    for side in (1, -1):
        ex = 375 + side * 335
        end = ellipse(ex, middle + 2, 15, half + 2)
        canvas.shadow(end, 2, 3, 3, .5)
        where = box_of(end, 2)
        r = np.hypot((x[where] - ex) / 15, (y[where] - middle - 2) / (half + 2))
        ring = (r * 6 + noise(rng, r.shape, 20) * .5) % 1
        canvas.put(matte(ramp(r.clip(0, 1) ** 8, "#c79a5c", "#3a281a") * (1 - .3 * ring ** 3)[..., None], normals(-ring * .5), .04), end[where], where)

    # numbers on cut trunks
    for cx, icon in ((116, _claws(232, 957, 31)), (634, _oakshield(518, 957, 31))):
        _slice(canvas, cx, 957, 61, rng)
        canvas.metal(icon, 4, ("#1c140c", "#4c3c28", "#8a7450", "#bda67c", "#ead9b2", "#fffbe8") if pips < 3 else tones, rng, 1., rough=.03)
    root = smooth([(276, 970), (306, 985), (346, 979), (375, 985), (410, 979), (446, 985), (474, 970)], 80)
    limb(canvas, root, 13, 13, _bark(rng, moss, .15), .6, lambda a: 1 - .6 * np.abs(2 * a - 1) ** 3)
    for i in range(4):  # drops of amber
        px, py = 375 + (i - 1.5) * 40, 950 + (3 if i in (0, 3) else 0)
        ring = ellipse(px, py, 17, 21)
        limb(canvas, [(px + 15 * cos(a), py + 19 * sin(a)) for a in np.linspace(-1.5, 4.9, 50)], 7, 5, _bark(rng), .5)
        if i < pips:
            drop = ellipse(px, py + 1, 11.5, 15)
            canvas.glow(drop, light, 14, .4 + .6 * power)
            gem(canvas, px, py + 1, 12, 16, stones if pips != 1 else ("#4a2a04", "#d89a24", "#fff0a0"), 10)
        else:
            canvas.put(rgb("#120c08"), ellipse(px, py + 1, 11.5, 15) * ring * .9)
    for i in range(int(10 + 26 * power)):  # fireflies
        px, py = rng.uniform(6, 60), rng.uniform(80, 1000)
        dot = ellipse(px if i % 2 else 750 - px, py, rng.uniform(1.6, 3.2))
        canvas.glow(dot, light, 8, 4)
        canvas.glow(dot, light * .4 + .6, 1, 2)
    return canvas.image()


FRAMES["Wild Forest"] = _forest


def _forest_back(plate):
    colours = look("Wild Forest", "Common")
    light, moss, leaves = rgb("#c8f05a"), colours["moss"], colours["leaves"]
    rng = np.random.default_rng(83)
    canvas = Canvas()
    _thicket(canvas, rng, ("#d8e89a", "#4f7a3c", "#1c3a22", "#0a1810"), light, 1., (375, 525))
    x, y = grid()
    # one old tree whose branches and roots mirror each other around a glowing heart; the roots reach into dark soil
    soil = ((y - 640 - noise(rng, (H, W), 60) * 26) / 90).clip(0, 1)
    earth = noise(rng, (H, W), 4) * .10 + noise(rng, (H, W), 26) * .14
    canvas.put(ramp(((y - 600) / 500).clip(0, 1), "#3a3a1e", "#2c2214", "#120c08") * (1 + earth)[..., None], (soil * .93).astype(np.float32))
    for _ in range(60):  # small stones
        px, py, size = rng.uniform(0, 750), rng.uniform(750, 1050), rng.uniform(4, 15)
        knock = 1 + rng.uniform(-.2, .2, 9)
        stone_ = [(px + size * k * cos(a), py + size * k * .68 * sin(a)) for k, a in zip(knock, np.arange(9) * 2 * pi / 9)]
        flat(canvas, polygon(*smooth(stone_ + stone_[:1], 40)), rng.choice(("#4c463a", "#5e5444", "#3e3e36")), size * .7, .3, .02, rng)
    for sy in (1, -1):
        for side in (1, -1):
            def way(*points):
                return smooth([(375 + side * a, 525 - sy * b) for a, b in points], 90)
            for points, start, end in (
                    (((40, 110), (70, 200), (130, 280), (240, 330), (330, 420)), 46, 9), (((90, 235), (110, 330), (190, 420), (210, 500)), 28, 6),
                    (((20, 130), (34, 260), (20, 360), (70, 450), (60, 540)), 34, 6), (((170, 300), (250, 280), (330, 300), (390, 270)), 22, 5),
                    (((150, 60), (230, 130), (290, 150), (350, 220), (400, 210)), 30, 6), (((36, 300), (90, 370), (110, 470)), 18, 5)):
                line = way(*points)
                limb(canvas, line, start, end, _bark(rng, moss, .05 if sy > 0 else 0), .65, lambda a: 1 + .12 * np.sin(a * 19) + .06 * np.sin(a * 47))
                for i in rng.permutation(np.arange(26, 88, 3))[:15 if sy > 0 else 0]:  # leaves grow from the branches
                    (px, py), (qx, qy) = line[i], line[i + 1]
                    lean = np.arctan2(qy - py, qx - px) + rng.choice((-1, 1)) * rng.uniform(.35, 1.3)
                    leaf(canvas, px, py, rng.uniform(26, 50), lean, leaves[rng.integers(3)], .5, int(i))
        if sy < 0:  # a few mushrooms where the roots meet the light
            for px, py, size in ((58, 712, 50), (98, 728, 34), (694, 716, 46), (654, 732, 30), (226, 748, 28), (524, 746, 32)):
                _mushroom(canvas, px, py, size, size * .86, "#c8482a", light, .5, rng, (px - 375) * .02)
    turn = np.linspace(0, 2 * pi, 200)
    for k, (reach, wide) in enumerate(((176, 44), (158, 34), (190, 26))):
        points = np.stack([375 + (reach + 11 * np.sin(turn * (5 + k) + k * 2)) * np.cos(turn), 525 + (reach + 11 * np.sin(turn * (5 + k) + k * 2)) * np.sin(turn)], 1)
        limb(canvas, points, wide, wide, _bark(rng, moss, .02), .7, lambda a: 1 + .12 * np.sin(a * 31 + k))
    inside = ellipse(375, 525, 146)
    r = np.hypot(x - 375, y - 525)
    canvas.put(ramp((r / 150).clip(0, 1), "#f4ffb0", "#a8d048", "#3a6a24", "#10200c"), ((140 + 5 * np.sin(np.arctan2(y - 525, x - 375) * 7) - r) * S).clip(0, 1) * inside)
    if plate:
        _plate(canvas, plate, ("#1c140c", "#4c3c28", "#8a7450", "#bda67c", "#ead9b2", "#fffbe8"), rng, "#3a2616")
    else:
        paw = union(ellipse(375, 556, 43, 35), ellipse(320, 512, 15, 21), ellipse(354, 484, 16, 24), ellipse(396, 484, 16, 24), ellipse(430, 512, 15, 21),
                    *(polygon((px - 6, py), (px, py - 23), (px + 6, py)) for px, py in ((316, 494), (353, 462), (397, 462), (434, 494))))
        canvas.metal(paw, 13, ("#1c140c", "#4c3c28", "#8a7450", "#c8b084", "#f2e4c0", "#fffbe8"), rng, 1.4, .03)
    for px, py, size in ((52, 610, 15), (694, 470, 13), (92, 452, 11)):
        _eyes(canvas, px, py, size, light)
    for i in range(46):
        dot = ellipse(rng.uniform(10, 740), rng.uniform(10, 1040), rng.uniform(1.6, 3.4))
        canvas.glow(dot, light, 9, 4)
        canvas.glow(dot, light * .4 + .6, 1, 2)
    return canvas.image()


BACKS["Wild Forest"] = _forest_back


# ---------------------------------------------------------------------------------------------------- Winter Holiday

LAYOUTS["Winter Holiday"] = {
    "window": (70, 62, 680, 640), "name": (112, 639, 638, 707), "text": (104, 742, 646, 880), "attack": (64, 924, 164, 988),
    "defense": (586, 924, 686, 988), "name_colour": "#ffffff", "name_edge": "#2a0f18", "text_colour": "#3a2430",
    "number_colour": "#ffffff", "number_edge": "#2a0f18", "name_weight": 1, "name_sizes": (62, 52),
    "label": (190, 1014, 560, 1036), "label_colours": ("#fffaf2f0", "#6a2434")}
RISE["Winter Holiday"] = 30
TALL["Winter Holiday"] = {"window": (70, 62, 680, 640), "name": (108, 610, 642, 710)}
LOOKS["Winter Holiday"] = {
    "Common": {"yarn": ("#2f6b46", "#f4efe2", "#b8323a"), "cane": ("#d22a34", "#fff8f0"), "scarf": ("#a8242e", "#f6ecdc"),
               "ball": "#c8242e", "light": "#ffe6a0", "glow": .4, "backdrop": ("#eef6f4", "#a8d0c8", "#4c8c80")},
    "Rare": {"yarn": ("#23508c", "#eef6ff", "#6cc0e8"), "cane": ("#2f8ad8", "#f6fbff"), "scarf": ("#1d3f78", "#dff0ff"),
             "ball": "#2470d0", "light": "#a8e4ff", "glow": .65, "backdrop": ("#f0faff", "#a4d0f0", "#4680c0")},
    "Epic": {"yarn": ("#5a2f86", "#f8eeff", "#e070c0"), "cane": ("#b03ad0", "#fff4ff"), "scarf": ("#46206e", "#f4dcff"),
             "ball": "#a030d0", "light": "#ffb8f8", "glow": .85, "backdrop": ("#fbf0ff", "#d4b0ea", "#8058b0")},
    "Legendary": {"yarn": ("#a01c28", "#fff6e2", "#e8b23c"), "cane": ("#e0a020", "#fffae8"), "scarf": ("#1e5a3c", "#ffe9b0"),
                  "ball": "#e0a01c", "light": "#ffd870", "glow": 1., "backdrop": ("#fffbe8", "#f8d08c", "#d07848")}}
SNOW = ("#8fb0d4", "#d8e8f6", "#ffffff")
BULBS = ("#ff4a3c", "#ffc83c", "#4ad070", "#4aa8ff", "#ff7ad0")


def _knit(canvas, rng, colours, motif, mask=None, wide=15., tall=13., where=None):
    """Stockinette: every stitch is a V of two soft yarns. motif(column, row) gives the number of the colour."""
    x, y = grid()
    if where is None:
        where = (slice(None), slice(None))
    x, y = x[where] - 375 + wide / 2, y[where]
    x = x + noise(rng, x.shape, 130) * 1.6
    y = y + noise(rng, x.shape, 130) * 1.6
    column = np.floor(x / wide).astype(int)
    u = x / wide - column - .5
    drop = y + (.5 - np.abs(u)) * -wide * .78
    row = np.floor(drop / tall).astype(int)
    v = drop / tall - row
    leg = (np.abs(u) - .25) / .25
    body = np.sqrt((1 - leg ** 2).clip(0, 1)) * np.sin(pi * v.clip(0, 1)) ** .45
    strand = np.sin((v * 2.2 + leg * np.sign(u) * .9) * pi * 2)
    index = motif(column, row)
    tone = np.stack([rgb(c) for c in colours])[index]
    fuzz = noise(rng, x.shape, 1.6) * .06
    tone = tone * (.48 + .56 * body + .07 * strand * body + fuzz + .05 * noise(rng, x.shape, 200))[..., None]
    paint = matte(tone, normals(body * 3.4 + strand * .35 * body, 1.), .03, 10)
    canvas.put(paint, np.ones(x.shape, np.float32) if mask is None else mask[where], where)


def _nordic(column, row):
    """Pattern of the pullover: zigzags, dots and small stars, the same on both sides."""
    c, r = np.abs(column), row % 26
    out = np.zeros(c.shape, int)
    zig = np.abs((c + 100) % 6 - 3)
    out = np.where((r == zig) | (r == 14 - zig), 1, out)
    out = np.where((r == 7) & (c % 6 == 0), 2, out)
    a, b = np.abs((c + 3) % 6 - 3), np.abs(r - 20)
    out = np.where((r > 15) & (r < 25) & ((a == b) & (a < 3) | (a == 0) & (b < 4) | (b == 0) & (a < 3)), 1, out)
    return np.where((r > 15) & (a == 0) & (b == 0), 2, out)


def _snowflake(x, y, size, turn=0., wide=.09, twigs=((.45, .30), (.72, .20))):
    lines = []
    for i in range(6):
        a = turn + i * pi / 3 + pi / 2
        c, s = cos(a), sin(a)
        lines.append(stroke([(x, y), (x + size * c, y + size * s)], size * wide * 1.15, size * wide))
        for at, reach in twigs:
            for side in (1, -1):
                b = a + side * pi / 3
                lines.append(stroke([(x + size * at * c, y + size * at * s),
                                     (x + size * (at * c + reach * cos(b)), y + size * (at * s + reach * sin(b)))], size * wide * .9, size * wide * .7))
    hexagon = [(x + size * .24 * cos(i * pi / 3 + turn), y + size * .24 * sin(i * pi / 3 + turn)) for i in range(7)]
    return union(*lines, stroke(hexagon, size * wide * .8))


def _snow(canvas, mask, rng, thick=16.):
    """Heavy, soft snow with blue shade and a few sparkles."""
    canvas.shadow(mask, 1, 6, 6, .55)
    where = box_of(mask, 2)
    m = mask[where]
    depth = height(m, thick, 2.2)
    lumps = noise(rng, m.shape, 34) * 2.2 + noise(rng, m.shape, 5) * .35
    n = normals(depth * 1.1 + lumps * (depth / thick), 2.2)
    lit = (.30 + .85 * (n @ LIGHT).clip(0, 1)).clip(0, 1)
    colour = ramp(lit, "#6f93c0", "#b4cfea", "#eef6fd", "#ffffff")
    sparkle = (rng.random(m.shape) > .9985) * 1.
    colour = colour + blur(sparkle.astype(np.float32), .5)[..., None] * 1.6
    canvas.put(colour, m, where)


def _icicles(canvas, spots, light):
    for x, y, tall, wide in spots:
        ice = polygon((x - wide / 2, y - 4), (x + wide / 2, y - 4), *_curve((x + wide / 2, y), (x, y + tall), wide * .16),
                      *_curve((x, y + tall), (x - wide / 2, y), wide * .16))
        where = box_of(ice, 2)
        m = ice[where]
        depth = height(m, wide / 2)
        gx, gy = (v[where] for v in grid())
        n = normals(depth * 1.2)
        colour = ramp(((gy - y) / tall).clip(0, 1), "#eaf6ff", "#a8d4f4", "#d8f0ff") * (.55 + .55 * (n @ LIGHT).clip(0, 1))[..., None]
        colour = colour + (np.exp(-((gx - x + wide * .16) / (wide * .10)) ** 2) * .5 * (gy < y + tall * .75))[..., None]
        canvas.put(colour, m * (.62 + .30 * np.exp(-((depth / 2.4) ** 2))), where)


def _cane(canvas, points, wide, colours, pitch=44.):
    """Candy cane with a thick and a thin stripe that wind around it."""
    def paint(bar):
        twist = (bar.along / pitch + np.arcsin(bar.side.clip(-1, 1)) / pi * .55) % 1
        stripe = band(twist * pitch, 3, 3 + pitch * .42) + band(twist * pitch, pitch * .62, pitch * .72)
        tone = rgb(colours[1]) * (1 - stripe[..., None]) + rgb(colours[0]) * stripe[..., None]
        return tone * (1 - .10 * np.abs(bar.side) ** 3)[..., None], stripe * .5, .55
    limb(canvas, points, wide, wide, paint, .6)


def _fir(canvas, points, rng, reach=26., snow=.35, colours=("#143c28", "#235a36", "#3c7c48", "#6aa860")):
    """Fir twig: many needles, dark ones first, with a little snow."""
    points = np.asarray(points, np.float32)
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]

    def paint(pen, k):
        for level, colour in enumerate(colours):
            for at in np.arange(0, way[-1], 1.5):
                for side in (1, -1):
                    if rng.random() < .25 + .1 * level:
                        continue
                    x, y = (np.interp(at, way, points[:, i]) for i in (0, 1))
                    x2, y2 = (np.interp(min(at + 3, way[-1] + 3), np.r_[way, way[-1] + 3],
                                        np.r_[points[:, i], 2 * points[-1, i] - points[-2, i]]) for i in (0, 1))
                    a = np.arctan2(y2 - y, x2 - x) + side * rng.uniform(.5, .95)
                    size = reach * rng.uniform(.6, 1.05) * (1 - .12 * level) * (.45 + .55 * min(1, (way[-1] - at) / reach / 1.4 + .3))
                    pen.line(k((x, y), (x + size * cos(a), y + size * sin(a))), fill=colour, width=int(5 - level * .8))
    colour, mask = layer(paint)
    canvas.shadow(mask, 2, 5, 4, .5)
    canvas.put(colour, mask)
    limb(canvas, points, 5, 3, lambda bar: (rgb("#5a3a22"), 0, 0), 0)
    if snow:
        lumps = np.zeros((H, W), np.float32)
        for at in np.arange(8, way[-1], 13):
            if rng.random() < snow:
                x, y = (np.interp(at, way, points[:, i]) for i in (0, 1))
                lumps = union(lumps, ellipse(x + rng.uniform(-6, 6), y - 3, rng.uniform(7, 13), rng.uniform(4, 6)))
        if lumps.any():
            _snow(canvas, lumps, rng, 5)


def _bauble(canvas, x, y, radius, colour, light, rng, sign=None):
    """Glass ball with a cap, a window reflection and a frosted ornament."""
    canvas.metal(union(rounded(x - radius * .24, y - radius * 1.2, x + radius * .24, y - radius * .88, 4)), 4,
                 RARITIES["Legendary"]["metal"], rng, .8)
    canvas.metal((ellipse(x, y - radius * 1.32, radius * .16) - ellipse(x, y - radius * 1.32, radius * .09)).clip(0, 1), 2,
                 RARITIES["Legendary"]["metal"], rng, .7)
    canvas.shadow(ellipse(x, y, radius), 4, 8, 8, .65)
    m = int((radius + 3) * S)
    cx, cy = int((x + BLEED) * S), int((y + BLEED) * S)
    where = (slice(cy - m, min(cy + m, H)), slice(max(cx - m, 0), min(cx + m, W)))
    yy, xx = np.mgrid[where].astype(np.float32) / S - BLEED
    u, v = (xx - x) / radius, (yy - y) / radius
    r = np.hypot(u, v)
    n = np.dstack((u, v, np.sqrt((1 - r * r).clip(0, 1))))
    base = rgb(colour)
    tone = base * (.26 + .92 * (n @ LIGHT).clip(0, 1) ** 1.1)[..., None]
    tone = tone + (base * .6 + .25) * (np.exp(-((np.hypot(u - .12, v - .16) - .80) / .09) ** 2) * ((u + v - .1) * 1.4).clip(0, 1) * .8)[..., None]
    shine_ = np.exp(-(((u + .42) / .20) ** 2 + ((v + .52) / .13) ** 2) ** 2) * .85
    tone = tone + shine_[..., None]
    canvas.put(tone, ((1 - r) * radius * S + .5).clip(0, 1), where)


def _bow(canvas, x, y, size, colour, rng):
    for side in (1, -1):
        tail = polygon((x, y), (x + side * size * .55, y + size * .95), (x + side * size * .30, y + size * .86), (x + side * size * .12, y + size * 1.02))
        flat(canvas, tail, rgb(colour) * .8, 4)
        loop = polygon(*smooth([(x, y - size * .10), (x + side * size * .5, y - size * .46), (x + side * size * .98, y - size * .26),
                                (x + side * size * .92, y + size * .26), (x + side * size * .42, y + size * .22), (x, y + size * .10)], 50))
        flat(canvas, loop, colour, size * .22, shine=.18)
        fold = polygon(*smooth([(x + side * size * .18, y - size * .04), (x + side * size * .52, y - size * .20), (x + side * size * .74, y - size * .04),
                                (x + side * size * .5, y + size * .08)], 40))
        flat(canvas, fold, rgb(colour) * .5, 3, drop=False)
    flat(canvas, ellipse(x, y, size * .19, size * .23), rgb(colour) * 1.1, 5, shine=.2)


def _bell(canvas, x, y, size, lit, rng):
    t = np.linspace(0, 1, 20)
    right = [(x + size * (.20 + .34 * a ** .5 + .30 * a ** 5), y - size * .7 + size * 1.2 * a) for a in t]
    body = polygon(*right, *[(2 * x - a, b) for a, b in right[::-1]])
    tones = RARITIES["Legendary"]["metal"] if lit else ("#1c1a20", "#3c3a44", "#5e5c68", "#807e8a", "#a4a2ae", "#c8c6d0")
    canvas.metal(ellipse(x, y + size * .56, size * .20), 3, tones, rng, .8)
    canvas.metal(body, size * .5, tones, rng, 1.)
    canvas.metal(rounded(x - size * .86, y + size * .36, x + size * .86, y + size * .56, 3), 2.4, tones, rng, .8, drop=False)
    canvas.metal((ellipse(x, y - size * .84, size * .22) - ellipse(x, y - size * .84, size * .11)).clip(0, 1), 2, tones, rng, .7)


def _star(x, y, size, inner=.46, turn=0.):
    return polygon(*[(x + (size if i % 2 == 0 else size * inner) * sin(turn + i * pi / 5),
                      y - (size if i % 2 == 0 else size * inner) * cos(turn + i * pi / 5)) for i in range(10)])


def _bulbs(canvas, points, rng, power, count):
    points = np.asarray(points, np.float32)
    canvas.shadow(stroke(points, 3), 2, 4, 2.5, .5)
    canvas.put(rgb("#16301f"), stroke(points, 3))
    way = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    for i, at in enumerate((np.arange(count) + .5) / count * way[-1]):
        x, y = (np.interp(at, way, points[:, k]) for k in (0, 1))
        colour = BULBS[i % len(BULBS)]
        canvas.put(rgb("#16301f"), rounded(x - 3.6, y - 1, x + 3.6, y + 6, 2))
        drop = polygon(*smooth([(x - 4.5, y + 5), (x - 7.5, y + 13), (x, y + 24), (x + 7.5, y + 13), (x + 4.5, y + 5)], 40))
        canvas.glow(drop, rgb(colour), 15, .55 + .5 * power)
        flat(canvas, drop, colour, 7, shine=.6, drop=False)
        canvas.glow(ellipse(x, y + 12, 3), rgb("#ffffff"), 3, .8)


def _gable(inset, rise=0, left=70, right=680, top=62, eave=222, bottom=640):
    """Window under a pitched roof."""
    slope = (eave - top) / ((right - left) / 2)
    a, b = left + inset, right - inset
    up = inset * (1 + slope ** 2) ** .5
    return polygon((a, bottom - rise - inset), (a, eave + up - slope * inset), (375, top + up), (b, eave + up - slope * inset), (b, bottom - rise - inset))


def _drift(rng, left, right, level, swell, low=1080):
    t = np.linspace(0, 1, 80)
    waves = level - swell * (.5 + .5 * np.sin(t * 9 + rng.uniform(0, 6))) - swell * .5 * np.sin(t * 21 + rng.uniform(0, 6))
    return polygon(*zip(left + (right - left) * t, waves), (right, low), (left, low))


def _winter(rarity, rise):
    colours = look("Winter Holiday", rarity)
    light, power, pips, cane = rgb(colours["light"]), colours["glow"], colours["pips"], colours["cane"]
    tones = colours["metal"]
    rng = np.random.default_rng(91)
    canvas = Canvas()
    _knit(canvas, rng, colours["yarn"], lambda c, r: _nordic(c, r) * (r < 69))
    x, y = grid()
    canvas.colour *= (1.02 - .22 * ((np.abs(x - 375) - 300) / 90).clip(0, 1) - .10 * ((y - 700) / 400).clip(0, 1))[..., None]

    opening = _gable(0)
    far = distance(opening)
    hole(canvas, opening, "#0c1424", 12, .8)
    # snow on the sill, inside the picture
    sill = _drift(rng, 60, 690, 634 - rise, 16) * opening
    _snow(canvas, sill, rng, 14)

    # candy cane posts
    for px in (54, 696):
        _cane(canvas, [(px, 700), (px, 214)], 34, cane)
    # roof of gingerbread with icing
    for side in (1, -1):
        def at(*points):
            return [(375 + side * (a - 375), b) for a, b in points]
        beam = polygon(*at((375, 26), (375, 66), (62, 230), (18, 230), (18, 214)))
        crumbs = noise(rng, (H, W), 3) * .5 + noise(rng, (H, W), 12) * .5
        flat(canvas, beam, (rgb("#a8622c") * (1 + .12 * crumbs)[..., None]).astype(np.float32), 7, .5, .06, rng)
        wave = [(375 + side * (30 + 312 * u - 375 + 0), 0) for u in (0,)]
        t = np.linspace(.03, .97, 70)
        line = [(375 - side * (12 + 326 * u), 57 + 165 * u + 5.5 * np.sin(u * 2 * pi * 9)) for u in t]
        icing = stroke(line, 5.5)
        flat(canvas, icing, "#fffaf0", 2.6, shine=.2)
        for u in np.linspace(.08, .92, 9):
            ball(canvas, 375 - side * (12 + 326 * u), 57 + 165 * u + (6.5 if int(round((u - .08) / .105)) % 2 else -6.5), 4.6,
                 (cane[0], "#4ab870", "#ffc83c")[int(round((u - .08) / .105)) % 3])
    # thick snow on the roof and icicles below it
    t = np.linspace(0, 1, 120)
    upper = [(u, 8 + 178 * abs(u - 375) / 345 + 5 * np.sin(u / 19.) - 6 * np.exp(-((u - 375) / 60) ** 2)) for u in -6 + 762 * t]
    under = [(u, 40 + 175 * abs(u - 375) / 345 + 7 * np.sin(u / 13.) + 4 * np.sin(u / 7.1)) for u in 756 - 762 * t]
    roof = polygon(*upper, *under)
    drops = []
    for i, u in enumerate((-8, 18, 40, 710, 732, 756)):
        drops.append((u, 206 + 4 * (i % 3), (34, 58, 30, 36, 50, 62)[i], 13))
    _icicles(canvas, drops, light)
    _snow(canvas, roof, rng, 15)
    inside = [(375 + side * (u - 375), 70 + (375 - u) * .525, tall, 9) for side in (1, -1)
              for u, tall in ((92, 24), (118, 34), (150, 20), (196, 26), (252, 20), (304, 16))]
    _icicles(canvas, inside, light)
    for side in (1, -1):  # string lights that hang below the roof
        points = []
        for k in range(3):
            a, b = 375 - side * (10 + k * 102), 375 - side * (10 + (k + 1) * 102)
            ya, yb = 82 + k * 54, 82 + (k + 1) * 54
            s = np.linspace(0, 1, 24)
            points += list(zip(a + (b - a) * s, ya - 8 + (yb - ya) * s + 13 * 4 * s * (1 - s)))
        _bulbs(canvas, points, rng, power, 9)

    # crest: ice flake, or a golden star for the highest rarity
    if pips > 3:
        canvas.glow(_star(375, 46, 40), light, 24, .9)
        canvas.metal(_star(375, 46, 43), 17, tones, rng, 1., power=1.1)
    else:
        flake = _snowflake(375, 46, 40, 0, .13)
        canvas.glow(flake, light, 16, power)
        canvas.metal(flake, 3.4, tones if pips > 1 else ("#4a78a8", "#7cb0dc", "#b4dcf6", "#dcf2ff", "#ffffff", "#ffffff"), rng, .8)
        gem(canvas, 375, 46, 10, 10, colours["gem"], 6)

    # letter for the text
    paper = rounded(64, 716, 686, 900, 16)
    flat(canvas, paper, "#fdf6e8", 3, .07, .02, rng)
    ring = (rounded(64, 716, 686, 900, 16) - rounded(75, 727, 675, 889, 9)).clip(0, 1)
    phase = ((x + y) / 34) % 1
    stripe = band(phase * 34, 1, 13)
    other = band(phase * 34, 18, 30)
    tone = rgb("#fdf6e8") * (1 - stripe - other).clip(0, 1)[..., None] + rgb(cane[0]) * stripe[..., None] + rgb(colours["yarn"][0]) * other[..., None]
    canvas.put(tone * .97, ring * band(distance(paper), -400, -1.5))
    where = box_of(paper)
    canvas.put(rgb("#c8d8e8"), union(_snowflake(150, 846, 52, .2, .07), _snowflake(606, 772, 60, .4, .07), _snowflake(520, 872, 26, .1, .08),
                                     _snowflake(232, 760, 24, 0, .08)) * rounded(77, 729, 673, 887, 8) * .42)

    # knitted scarf for the name
    top, low = 624 - rise, 712
    wool = colours["scarf"]
    for side in (1, -1):  # ends that hang down with a fringe
        def at(*points):
            return [(375 + side * (a - 375), b) for a, b in points]
        for i in range(6):
            fx = 23 + i * 9.4
            strand = smooth(at((fx, 790), (fx - 2 + (i % 3), 806), (fx - 3 + 2 * (i % 2), 826 + (i % 2) * 5)), 12)
            limb(canvas, strand, 7, 5, lambda bar: (rgb(wool[1 if i % 2 else 0]) * (.9 + .2 * bar.grain(rng, 5, 3))[..., None], bar.grain(rng, 4, 3), 0), .45)
        end = polygon(*at((18, low - 30), (76, low - 30), (74, 794), (19, 794)))
        canvas.shadow(end, 3, 6, 6, .6)
        where = box_of(end, 2)
        _knit(canvas, rng, (wool[0], wool[1]), lambda c, r: ((r % 9 > 4) & (r > 78)).astype(int), end, 10., 8.6, where)
    front = polygon(*_curve((20, top + 8), (730, top + 8), 7, 40), *_curve((730, top + 8), (730, low), 3), *_curve((730, low), (20, low), -7, 40),
                    *_curve((20, low), (20, top + 8), 3))
    canvas.shadow(front, 3, 8, 8, .7)
    where = box_of(front, 2)
    _knit(canvas, rng, (wool[0], wool[1]), lambda c, r: (((np.abs(c) > 29) & (np.abs(c) < 32)) | ((np.abs(c) > 33) & (np.abs(c) < 35))).astype(int),
          front, 10., 8.6, where)
    m = front[where]
    roll = 1 - (1 - (distance_transform(m) / 26).clip(0, 1)) ** 2
    calm = rgb(wool[0]) * .62
    quiet = np.exp(-((x[where] - 375) / 292) ** 12) * np.exp(-((y[where] - (top + low) / 2 - 4) / ((low - top) * .43)) ** 6)
    canvas.put(calm, (quiet * .62).astype(np.float32), where)
    canvas.colour[where] *= (.62 + .40 * roll * m + (1 - m) * (.38 - 0 * roll))[..., None].clip(0, 1.02)

    # fir twigs with berries in two corners
    for side in (1, -1):
        def way(*points):
            return smooth([(375 + side * (a - 375), b) for a, b in points], 30)
        _fir(canvas, way((8, 912), (40, 884), (88, 872)), rng, 24)
        _fir(canvas, way((4, 930), (20, 880), (30, 846)), rng, 22)
    # plain shelf of darker wool behind the symbols, then the baubles for the numbers
    canvas.put(rgb(colours["yarn"][0]) * .30, blur(rounded(176, 922, 574, 996, 34), 5) * .62)
    for cx, icon in ((114, 0), (636, 1)):
        _bauble(canvas, cx, 954, 57, colours["ball"], light, rng)
        _bow(canvas, cx, 884, 27, wool[0] if pips < 4 else "#b02030", rng)
        ix = 222 if icon == 0 else 528
        if icon == 0:
            for lean in (1, -1):  # crossed canes
                hook = smooth([(ix - lean * 22, 988), (ix + lean * 9, 942), (ix + lean * 20, 926), (ix + lean * 34, 930), (ix + lean * 32, 946)], 50)
                _cane(canvas, hook, 11, cane if pips != 4 else ("#d22a34", "#fff8f0"), 17)
        else:
            canvas.metal(shield(ix, 957, 31), 4, ("#1c3c66", "#3f78b4", "#7cb4e0", "#b8def6", "#f0faff", "#ffffff"), rng, 1.)
            canvas.put(rgb("#ffffff"), _snowflake(ix, 954, 19, 0, .13))
    for i in range(4):
        px = 375 + (i - 1.5) * 46
        if i < pips:
            canvas.glow(ellipse(px, 962, 18), light, 14, .35 + .4 * power)
        _bell(canvas, px, 962 - (4 if i in (1, 2) else 0), 21, i < pips, rng)
    ground = _drift(rng, -30, 780, 1014, 9)
    _snow(canvas, ground, rng, 16)
    for _ in range(int(26 + 26 * power)):  # snowflakes in the air
        px, py = rng.uniform(4, 746), rng.uniform(4, 1000)
        if 80 < px < 670:
            continue
        canvas.put(rgb("#ffffff"), blur(ellipse(px, py, rng.uniform(1.4, 3.4)), .7) * .85)
    return canvas.image()


FRAMES["Winter Holiday"] = _winter


def _great_flake(column, row):
    """The pullover of the card back: one large snowflake between two borders."""
    c, r = np.abs(column), np.abs(row - 40)
    out = np.zeros(c.shape, int)
    big, small = np.maximum(c, r), np.minimum(c, r)
    for reach in (0,):
        out = np.where((c == r) & (c < 15), 1, out)
        out = np.where(((c == 0) | (r == 0)) & (big < 19), 1, out)
        out = np.where((np.abs(c - r) == 1) & (big < 13) & (big > 3), 1, out)
    for at in (6, 10, 14):  # twigs on the four straight arms
        out = np.where((small > 0) & (big - small == at) & (small < 5), 1, out)
        out = np.where((small > 0) & (big - small == at - 1) & (small < 3), 1, out)
    out = np.where((big + small == 4) | (c + r < 2), 2, out)
    out = np.where((big + small == 26) & (small > 3), 2, out)
    zig = np.abs(c % 8 - 4)
    for edge in (24, 34):
        out = np.where(r == edge + zig, 1, out)
        out = np.where((r == edge + 1 + zig) & (zig < 3), 2, out)
    out = np.where((r == 22) | (r == 40), 1, out)
    a, b = np.abs((c + 4) % 8 - 4), np.abs(r - 31)
    return np.where((r > 28) & (r < 34) & (a + b == 0), 2, np.where((r > 28) & (r < 34) & (a + b == 1), 1, out))


def _winter_back(plate):
    colours = look("Winter Holiday", "Legendary")
    light = rgb("#ffe6a0")
    rng = np.random.default_rng(93)
    canvas = Canvas()
    _knit(canvas, rng, ("#a01c28", "#fff6e2", "#2f7a50"), _great_flake)
    x, y = grid()
    canvas.colour *= (1.04 - .30 * (np.hypot((x - 375) / 460, (y - 525) / 640)).clip(0, 1) ** 2)[..., None]
    frame_ = [(34 + 26, 34), (750 - 60, 34), (716, 60), (716, 990), (690, 1016), (60, 1016), (34, 990), (34, 60), (60, 34), (90, 34)]
    _cane(canvas, frame_, 26, ("#d22a34", "#fff8f0"))
    for sx in (1, -1):
        for sy in (1, -1):
            def way(*points):
                return smooth([(375 + sx * (a - 375), 525 + sy * (b - 525)) for a, b in points], 36)
            _fir(canvas, way((26, 40), (96, 48), (176, 40)), rng, 32, .3)
            _fir(canvas, way((38, 28), (46, 100), (40, 184)), rng, 32, .3)
            _fir(canvas, way((30, 30), (80, 80), (126, 122)), rng, 34, .3)
            for a, b, r, c in ((58, 58, 27, "#d8a020"), (104, 50, 17, "#c8242e"), (52, 104, 17, "#2f7a50")):
                px, py = 375 + sx * (a - 375), 525 + sy * (b - 525)
                _bauble(canvas, px, py, r, c, light, rng)
    if plate:
        _plate(canvas, plate, colours["metal"], rng, "#7a1420")
        return canvas.image()
    canvas.glow(_star(375, 525, 74), light, 26, .5)
    canvas.metal(_star(375, 525, 78), 32, colours["metal"], rng, 1., power=1.1)
    return canvas.image()


BACKS["Winter Holiday"] = _winter_back


# ---------------------------------------------------------------------------------------------------- all frames

@lru_cache(16)
def frame(style, rarity, tall=False):
    """Frame with an open window and bleed, RGBA. tall has a banner for a name in two lines."""
    return FRAMES[style](rarity, RISE[style] if tall else 0)


@lru_cache(16)
def back(style, plate=""):
    """Finished card back. plate is "qr" or "text" for a back with an empty plate in the middle."""
    full = BACKS[style](plate) if style in BACKS else _first_back(style, plate)
    return cut(full, style in GRIDS)
