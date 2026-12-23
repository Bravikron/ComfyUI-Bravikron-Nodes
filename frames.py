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
STYLES = ("Storybook", "Arcane")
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
                  "number_colour": "#fff3d6", "number_edge": "#20110a"},
    "Arcane": {"window": (54, 60, 696, 642), "name": (112, 644, 638, 708), "text": (98, 738, 652, 892),
               "attack": (232, 926, 322, 994), "defense": (428, 926, 518, 994),
               "name_colour": "#f4f1ff", "name_edge": "#0a0b14", "text_colour": "#e4e6f2",
               "number_colour": "#ffffff", "number_edge": "#07080f"},
}
RISE = {"Storybook": 22, "Arcane": 28}  # a banner for two lines grows up by this much
TALL = {"Storybook": {"window": (60, 56, 690, 596), "name": (118, 598, 632, 688)},
        "Arcane": {"window": (54, 60, 696, 614), "name": (108, 617, 642, 707)}}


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
        mask = mask.clip(0, 1)
        self.colour[where] = self.colour[where] * (1 - mask[..., None]) + colour * mask[..., None]
        self.alpha[where] = self.alpha[where] * (1 - mask) + mask

    def shadow(self, mask, x=3, y=5, radius=5, strength=.6):
        where = box_of(mask, radius * 3 + max(abs(x), abs(y)))
        soft = np.roll(blur(mask[where], radius), (int(y * S), int(x * S)), (0, 1))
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
    where = (slice(max(cy - m, 0), cy + m), slice(max(cx - m, 0), cx + m))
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


def cut(full):
    """Finished 750 x 1050 RGBA card with rounded corners from a picture with bleed."""
    alpha, light = outline()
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


@lru_cache(16)
def frame(style, rarity, tall=False):
    """Frame with an open window and bleed, RGBA. tall has a banner for a name in two lines."""
    return {"Storybook": _storybook, "Arcane": _arcane}[style](rarity, RISE[style] if tall else 0)


@lru_cache(2)
def back(style):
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
    canvas.metal(ellipse(375, 525, 62), 8, tones, rng, 1.)
    canvas.glow(ellipse(375, 525, 48), light, 18, .9)
    gem(canvas, 375, 525, 48, 48, stones, 8, .39)
    return cut(canvas.image())
