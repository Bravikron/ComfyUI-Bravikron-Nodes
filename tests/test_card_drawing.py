# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import unittest

import numpy as np
from PIL import Image

from .helpers import card, part

cards, frames = part("cards"), part("frames")
LONG = "The keeper of the deep wood raises a shield of living bark and every friend beside it heals. " * 5


def picture(width=1024, height=1024):
    """Red top, green middle, blue bottom, with a grey left edge to see the crop."""
    image = np.zeros((height, width, 3), np.uint8)
    third = height // 3
    image[:third, :, 0] = image[third:-third, :, 1] = image[-third:, :, 2] = 255
    return Image.fromarray(image)


class Crop(unittest.TestCase):
    def test_fills_without_stretching(self):
        circle = Image.new("L", (400, 1200))
        circle.paste(255, (100, 500, 300, 700))
        for size in ((300, 300), (500, 200), (200, 500)):
            out = np.asarray(cards.crop(circle, size, "center")) > 127
            self.assertEqual(out.shape, size[::-1])
            if size[1] >= size[0] * .9:
                self.assertAlmostEqual(out.any(0).sum() / out.any(1).sum(), 1, delta=.03)

    def test_position_on_tall_pictures(self):
        for position, channel in (("top", 0), ("center", 1), ("bottom", 2)):
            out = np.asarray(cards.crop(picture(600, 3000), (300, 300), position))
            self.assertEqual(out.mean((0, 1)).argmax(), channel, position)

    def test_wide_pictures_keep_the_middle(self):
        wide = np.zeros((300, 1500, 3), np.uint8)
        wide[:, 700:800] = 255
        out = np.asarray(cards.crop(Image.fromarray(wide), (300, 300), "top")).mean((0, 2))
        self.assertGreater(out[150], 200)
        self.assertLess(out[5], 5)


class Text(unittest.TestCase):
    def fits(self, text, box=(540, 160), lines=99):
        font, wrapped = cards.fit(text, cards.BODY, box, 34, lines)
        width, height = cards.measure(font, wrapped)
        self.assertLessEqual(width, box[0])
        self.assertLessEqual(height, box[1])
        self.assertEqual("".join(wrapped).replace(" ", ""), text.replace(" ", ""))  # nothing lost
        return font, wrapped

    def test_short_text_uses_the_full_size(self):
        self.assertEqual(self.fits("Short.")[0].size, 34)

    def test_long_text_shrinks_and_wraps(self):
        font, wrapped = self.fits(LONG.strip())
        self.assertLess(font.size, 34)
        self.assertGreater(len(wrapped), 3)

    def test_one_very_long_word_is_broken(self):
        self.fits("Ж" * 200)

    def test_long_names_get_two_large_lines_and_a_taller_banner(self):
        for style in frames.STYLES:
            for name in ("Великият пазител на Шепнещата планина Лиско", "Grandmaster Orlo of the Whispering Mountain"):
                font, lines, tall = cards.fit_name(name, style)
                self.assertEqual((len(lines), tall), (2, True))
                self.assertGreaterEqual(font.size, 33)  # 25 in the first version
                self.assertEqual(" ".join(lines), name)

    def test_short_names_keep_one_line(self):
        for style in frames.STYLES:
            font, lines, tall = cards.fit_name("Bramble Quillhart", style)
            self.assertEqual((lines, tall), (["Bramble Quillhart"], False))

    def test_names_are_never_smaller_than_readable_and_words_stay_whole(self):
        self.assertGreaterEqual(cards.SMALLEST_NAME * 300 / 750, 11)
        for name in ("Bartholomew the Everlasting " * 4, "Ж" * 40):
            with self.assertRaisesRegex(ValueError, "name is too long"):
                cards.fit_name(name, "Arcane")

    def test_impossible_text_is_an_error_and_never_cut(self):
        with self.assertRaisesRegex(ValueError, "too long"):
            cards.fit("word " * 4000, cards.BODY, (540, 160), 34)

    def test_fonts_cover_latin_and_cyrillic(self):
        for path in (cards.BODY, *cards.TITLES.values()):
            missing = bytes(cards.load_font(path, 40).getmask("\uffff"))
            for letter in "AZazÉéßñАБЖЩЪЮЯабжщъьюяЇїЄєЫы0123456789.,!?-–'’„“":
                self.assertNotEqual(bytes(cards.load_font(path, 40).getmask(letter)), missing, (path, letter))

    def test_unsupported_letters_are_named(self):
        with self.assertRaisesRegex(ValueError, "龍"):
            cards.check_letters(card(name="龍"))


class Drawing:
    """Runs once per frame style, see the two classes below."""
    style = None

    def draw(self, **changes):
        return np.asarray(cards.draw(card(**changes), picture(), self.style, "center"))

    def test_card_size_corners_and_window(self):
        out = self.draw()
        self.assertEqual(out.shape, (1050, 750, 4))
        alpha = out[..., 3]
        self.assertEqual([alpha[y, x] for y in (0, -1) for x in (0, -1)], [0] * 4)
        self.assertEqual((alpha[525, 0], alpha[525, 375], alpha[1049, 375]), (255, 255, 255))
        left, top, right, bottom = frames.LAYOUTS[self.style]["window"]
        self.assertGreater(int(out[(top + bottom) // 2, (left + right) // 2, 1]), 150)  # the picture shows through

    def test_no_gap_between_picture_and_frame(self):
        for tall in (False, True):
            alpha = np.asarray(frames.frame(self.style, "Common", tall))[..., 3].copy()
            left, top, right, bottom = (v + frames.BLEED for v in frames.layout(self.style, tall)["window"])
            alpha[top:bottom, left:right] = 255
            self.assertGreaterEqual(alpha.min(), 250)

    def test_bleed_continues_the_card_to_square_corners(self):
        full = cards.draw_full(card(), picture(), self.style, "center")
        self.assertEqual((full.size, full.mode), ((750 + 2 * frames.BLEED, 1050 + 2 * frames.BLEED), "RGB"))
        self.assertAlmostEqual(frames.BLEED / 300 * 25.4, 2, delta=.05)
        data, b = np.asarray(full).astype(int), frames.BLEED
        corner, rail = data[:b, :b].mean((0, 1)), data[400:600, b + 2:b + 12].mean((0, 1))
        self.assertLess(np.abs(corner - rail).max(), 45)  # same material, not white or black
        inside = np.asarray(frames.cut(full))[60:990, 60:690, :3].astype(int)
        self.assertLess(np.abs(inside - data[b + 60:b + 990, b + 60:b + 690]).max(), 3)

    def test_rarity_changes_the_card(self):
        looks = [self.draw(rarity=r).astype(int) for r in cards.RARITIES]
        for a in range(4):
            for b in range(a):
                self.assertGreater(np.abs(looks[a] - looks[b]).mean(), 1)

    def test_long_cyrillic_card_draws_only_inside_its_boxes(self):
        title, body, layout = cards.letters(
            card(name="Великият пазител на Шепнещата планина Бодльо", attack=999, defense=999,
                 text="Всеки приятел до него получава щит от жива кора и лекува раните си. " * 5), self.style)
        changed = np.maximum(np.asarray(title)[..., 3], np.asarray(body)[..., 3]) > 0
        for box in (layout[k] for k in ("name", "text", "attack", "defense")):
            self.assertTrue(changed[box[1]:box[3], box[0]:box[2]].any())
            changed[box[1] - 6:box[3] + 6, box[0] - 6:box[2] + 6] = False  # outline and shadow
        self.assertFalse(changed.any())

    def test_back_matches_the_card_shape(self):
        back = frames.back(self.style)
        self.assertEqual(back.size, (750, 1050))
        self.assertEqual(back.getpixel((0, 0))[3], 0)


class StorybookDrawing(Drawing, unittest.TestCase):
    style = "Storybook"


class ArcaneDrawing(Drawing, unittest.TestCase):
    style = "Arcane"


class Sheets(unittest.TestCase):
    def pages(self, count, paper="A4", bleed=True):
        size = (750 + 2 * frames.BLEED, 1050 + 2 * frames.BLEED) if bleed else (750, 1050)
        return cards.sheets([Image.new("RGBA", size, (200, 0, 0, 255))] * count, paper, bleed)

    def runs(self, line):
        """Start and end of every red stretch."""
        red = np.r_[False, line.astype(int) @ [1, -1, 0] > 150, False]
        return np.flatnonzero(red[1:] != red[:-1]).reshape(-1, 2).tolist()

    def test_page_count(self):
        for bleed in (True, False):
            for count, pages in ((1, 1), (9, 1), (10, 2)):
                self.assertEqual(len(self.pages(count, bleed=bleed)), pages)

    def test_tight_sheet_has_the_real_size(self):
        for paper, size in (("A4", (2480, 3508)), ("US Letter", (2550, 3300))):
            page = self.pages(9, paper, False)[0]
            self.assertEqual((page.size, page.mode), (size, "RGB"))
            red = (np.asarray(page).astype(int) @ [1, -1, 0]) > 150
            ys, xs = np.where(red)
            self.assertAlmostEqual((xs.max() - xs.min() + 1) / 300 * 25.4, 3 * 63.5, delta=.2)
            self.assertAlmostEqual((ys.max() - ys.min() + 1) / 300 * 25.4, 3 * 88.9, delta=.2)

    def test_bleed_cards_have_gaps_and_even_bleed(self):
        for paper in ("A4", "US Letter"):
            page, bleed = np.asarray(self.pages(9, paper)[0]), cards.bleed_of(paper)
            height, width = page.shape[:2]
            across, down = self.runs(page[height // 2 + 100]), self.runs(page[:, width // 2 + 100])
            self.assertEqual([b - a for a, b in across], [750 + 2 * bleed] * 3)
            self.assertEqual([b - a for a, b in down], [1050 + 2 * bleed] * 3)
            self.assertGreaterEqual(across[1][0] - across[0][1], 10)
            self.assertGreaterEqual(down[0][0], 35)  # 3 mm that most printers cannot reach

    def test_bleed_is_reduced_only_when_needed(self):
        self.assertTrue(0 < cards.bleed_of("US Letter") < cards.bleed_of("A4") <= frames.BLEED)

    def test_cut_marks_sit_on_the_real_card_edge(self):
        page, bleed = np.asarray(self.pages(9)[0]), cards.bleed_of("A4")
        first = self.runs(page[page.shape[0] // 2 + 100])[0]
        top = self.runs(page[:, page.shape[1] // 2 + 100])[0][0]
        dark = np.flatnonzero(page[top - 12].max(1) < 160)
        for edge in (first[0] + bleed, first[1] - bleed):
            self.assertLessEqual(np.abs(dark - edge).min(), 1)
        self.assertEqual(first[1] - bleed - first[0] - bleed, 750)


class Backdrop(unittest.TestCase):
    def sticker(self, background=255):
        """Dark outlined body with a white belly, and a white gap in the outline that is only a few pixels wide."""
        image = np.full((800, 800, 3), background, np.uint8)
        y, x = np.mgrid[:800, :800]
        r = np.hypot(x - 400, y - 400)
        image[r < 260] = (60, 20, 30)
        image[r < 240] = 255
        image[398:401, 130:170] = 255
        return Image.fromarray(image), r

    def test_replaces_only_the_white_that_touches_the_edges(self):
        image, r = self.sticker()
        out, changed = cards.backdrop(image, "Rare")
        self.assertTrue(changed)
        out = np.asarray(out).astype(int)
        self.assertTrue((out[r < 236] == 255).all())
        self.assertLess(out[r > 270].min(1).mean(), 225)
        self.assertGreater(out[20, 20, 2], out[20, 20, 0])  # blue for Rare

    def test_colour_follows_the_rarity(self):
        looks = [np.asarray(cards.backdrop(self.sticker()[0], r)[0])[60, 60].astype(int) for r in cards.RARITIES]
        for a in range(4):
            for b in range(a):
                self.assertGreater(np.abs(looks[a] - looks[b]).sum(), 30)

    def test_leaves_other_pictures_alone(self):
        rng = np.random.default_rng(1)
        snow = Image.fromarray(rng.integers(200, 256, (400, 400, 3), np.uint8))
        for image in (picture(), self.sticker(190)[0], Image.new("RGB", (300, 300), (255, 180, 200)), snow):
            out, changed = cards.backdrop(image, "Epic")
            self.assertFalse(changed)
            self.assertTrue((np.asarray(out) == np.asarray(image)).all())

    def test_sticker_shadow_does_not_stop_it(self):
        image, r = self.sticker()
        data = np.asarray(image).copy()
        y, x = np.mgrid[:800, :800]
        shadow = np.abs(np.hypot(x - 404, y - 404) - 285)
        shade = np.where((shadow < 5) & (x + y > 800), 190 + 13 * shadow, 255).clip(0, 255).astype(np.uint8)
        data[r > 262] = np.minimum(data, shade[..., None])[r > 262]
        out, changed = cards.backdrop(Image.fromarray(data), "Legendary")
        self.assertTrue(changed)
        self.assertTrue((np.asarray(out)[r < 236] == 255).all())
        self.assertLess(np.asarray(out)[(r > 262) & (r < 330)].min(1).max(), 250)

    def test_white_animal_with_only_dark_eyes_is_left_alone(self):
        y, x = np.mgrid[:600, :600]
        for fur in (0, 9):  # flat white, and white with soft fur shading
            body = np.hypot(x - 300, y - 300) < 200
            low = 255 - body * fur * (1 + np.sin(x / 5.) * np.sin(y / 7.)) / 2
            for eye in (240, 360):
                low[np.hypot(x - eye, y - 260) < 22] = 20
            image = Image.fromarray(np.dstack([low] * 3).astype(np.uint8))
            out, changed = cards.backdrop(image, "Epic")
            self.assertFalse(changed, fur)

    def test_white_character_without_an_outline_is_left_alone(self):
        y, x = np.mgrid[:600, :600]
        soft = 255 - 50 * np.exp(-(((x - 300) / 90.) ** 2 + ((y - 300) / 90.) ** 2))
        out, changed = cards.backdrop(Image.fromarray(np.dstack([soft] * 3).astype(np.uint8)), "Epic")
        self.assertFalse(changed)


class Shine(unittest.TestCase):
    def test_loops_and_keeps_the_shape(self):
        source = cards.draw(card(rarity="Legendary"), picture(), "Arcane", "center")
        loop = cards.shine(source, "Arcane", 24)
        self.assertEqual((len(loop), loop[0].size), (24, (500, 700)))
        data = [np.asarray(f).astype(int) for f in loop]
        self.assertTrue(all((f[..., 3] == data[0][..., 3]).all() for f in data))
        steps = [np.abs(data[i] - data[i - 1])[..., :3].mean() for i in range(24)]
        self.assertGreater(min(steps), 0)
        self.assertLess(steps[0], 2 * float(np.median(steps)))  # last to first is a normal step

    def test_at_most_a_quarter_of_the_strength_over_text(self):
        for level in (40, 128, 235):
            grey = Image.new("RGBA", (750, 1050), (level, level, level, 255))
            for style in frames.STYLES:
                change = np.max([np.abs(np.asarray(f)[..., :3].astype(int) - level).max(2)
                                 for f in cards.shine(grey, style)], 0)
                strong = np.percentile(change, 99)
                for tall in (False, True):
                    for key in ("name", "text", "attack", "defense"):
                        a, b, c, d = (round(v / 1.5) for v in frames.layout(style, tall)[key])
                        self.assertLessEqual(change[b:d, a:c].max(), strong * .27 + 2, (style, key, level))
                self.assertGreater(strong, 45)
