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

    def test_long_name_stays_in_two_lines(self):
        self.assertLessEqual(len(self.fits("Grandmaster Bartholomew of the Ever-Whispering Mountain", (470, 66), 2)[1]), 2)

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
        alpha = np.asarray(frames.frame(self.style, "Common"))[..., 3].copy()
        left, top, right, bottom = frames.LAYOUTS[self.style]["window"]
        alpha[top:bottom, left:right] = 255
        alpha[np.asarray(frames.outline()) < 255] = 255
        self.assertGreaterEqual(alpha.min(), 250)

    def test_rarity_changes_the_card(self):
        looks = [self.draw(rarity=r).astype(int) for r in cards.RARITIES]
        for a in range(4):
            for b in range(a):
                self.assertGreater(np.abs(looks[a] - looks[b]).mean(), 1)

    def test_long_cyrillic_card_draws_only_inside_its_boxes(self):
        words = self.draw(name="Великият пазител на Шепнещата планина Бодльо", attack=999, defense=999,
                          text="Всеки приятел до него получава щит от жива кора и лекува раните си. " * 5)
        empty = self.draw(name="", attack="", defense="", text="")
        changed = np.abs(words.astype(int) - empty).sum(2) > 0
        for box in (frames.LAYOUTS[self.style][k] for k in ("name", "text", "attack", "defense")):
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
    def setUp(self):
        self.card = Image.new("RGBA", (750, 1050), (200, 0, 0, 255))

    def test_page_count(self):
        for count, pages in ((1, 1), (9, 1), (10, 2)):
            self.assertEqual(len(cards.sheets([self.card] * count, "A4")), pages)

    def test_real_size_at_300_dpi(self):
        for paper, size in (("A4", (2480, 3508)), ("US Letter", (2550, 3300))):
            page = cards.sheets([self.card] * 9, paper)[0]
            self.assertEqual((page.size, page.mode), (size, "RGB"))
            red = (np.asarray(page).astype(int) @ [1, -1, 0]) > 150
            ys, xs = np.where(red)
            self.assertAlmostEqual((xs.max() - xs.min() + 1) / 300 * 25.4, 3 * 63.5, delta=.2)
            self.assertAlmostEqual((ys.max() - ys.min() + 1) / 300 * 25.4, 3 * 88.9, delta=.2)

    def test_cut_lines_reach_into_the_margin(self):
        page = np.asarray(cards.sheets([self.card], "A4")[0])
        left, top = (2480 - 2250) // 2, (3508 - 3150) // 2
        self.assertLess(page[top - 30, left].max(), 160)
        self.assertLess(page[top, left - 30].max(), 160)


class Shine(unittest.TestCase):
    def test_loops_and_keeps_the_shape(self):
        source = cards.draw(card(rarity="Legendary"), picture(), "Arcane", "center")
        loop = cards.shine(source, 24)
        self.assertEqual(len(loop), 24)
        data = [np.asarray(f).astype(int) for f in loop]
        self.assertTrue(all((f[..., 3] == data[0][..., 3]).all() for f in data))
        steps = [np.abs(data[i] - data[i - 1])[..., :3].mean() for i in range(24)]
        self.assertGreater(min(steps), 0)
        self.assertLess(steps[0], 2 * float(np.median(steps)))  # last to first is a normal step
