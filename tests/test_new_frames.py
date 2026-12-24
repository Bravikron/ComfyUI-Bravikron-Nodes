# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""The six frames of version 2, card numbers, text on the back, foil strength, and proof that the old frames stayed."""
import inspect
import json
import unittest

import numpy as np
from PIL import Image
import torch

from .helpers import OUTPUT, ROOT, card, load, part
from .test_card_drawing import Drawing, picture
from .test_card_maker_node import run

cards, frames, qr = part("cards"), part("frames"), part("qr")
NEW = tuple(s for s in frames.STYLES if s not in cards.FIRST)
CYRILLIC = "Всеки приятел до него получава щит от жива кора и лекува раните си. "
LATIN = "The keeper of the deep wood raises a shield of living bark and every friend beside it heals. "
LINK = "https://example.com/cards?set=1"


def data(image):
    return np.asarray(image).astype(int)


class NewFrame(Drawing):
    """The checks of the first two frames, and what is new. Once per frame, see the classes below."""

    def test_bleed_continues_the_card_to_square_corners(self):  # these frames change along the edge, so compare neighbours
        full = cards.draw_full(card(), picture(), self.style, "center")
        self.assertEqual((full.size, full.mode), ((750 + 2 * frames.BLEED, 1050 + 2 * frames.BLEED), "RGB"))
        out, b, grid = data(full), frames.BLEED, frames.GRIDS.get(self.style, 1)
        for side in (out, out[::-1], out.transpose(1, 0, 2), out.transpose(1, 0, 2)[::-1]):
            steps = np.abs(side[grid:b * 3] - side[:b * 3 - grid]).mean((1, 2))[::grid]  # from one line of pixels to the next
            at = b // grid - 1
            self.assertLessEqual(steps[at], 1.3 * np.delete(steps, at).max() + 1)  # nothing special happens at the cut
            self.assertGreater(side[:b].std(), 3)  # painted, not one flat colour
        inner = data(frames.cut(full, self.style in frames.GRIDS))[60:990, 60:690, :3]
        self.assertLess(np.abs(inner - out[b + 60:b + 990, b + 60:b + 690]).max(), 3)

    def test_the_label_stays_in_its_box_and_changes_nothing_else(self):
        plain = self.draw()
        text = cards.label_of(7, 54, "Шепнещата гора")
        labelled = data(cards.draw(card(), picture(), self.style, "center", text))
        left, top, right, bottom = frames.layout(self.style)["label"]
        changed = np.abs(labelled - plain).max(2) > 0
        self.assertTrue(changed[top:bottom, left:right].any())
        changed[top - 8:bottom + 8, left:right] = False
        self.assertFalse(changed.any())
        for tall in (False, True):  # free of the other texts, and at least 3 mm from the nearest side
            for key in ("name", "text", "attack", "defense"):
                a, b, c, d = frames.layout(self.style, tall)[key]
                self.assertTrue(c <= left or a >= right or d <= top - 6 or b >= bottom + 6, key)
        self.assertGreaterEqual(min(left, 750 - right), 36)

    def test_back_with_a_qr_code_is_exact(self):
        out, code = data(cards.back(self.style, LINK, True))[..., :3].mean(2), qr.encode(LINK)
        left, top, right, bottom = frames.PLATES["qr"]
        dark = out[top:bottom, left:right] < 128
        rows, columns = np.flatnonzero(dark.any(1)), np.flatnonzero(dark.any(0))
        size = rows[-1] + 1 - rows[0]
        self.assertEqual(size, columns[-1] + 1 - columns[0])
        module = size / len(code)
        self.assertGreaterEqual(module, 5)  # at least 0.4 mm in print
        centres = ((np.arange(len(code)) + .5) * module).astype(int)
        self.assertTrue((dark[rows[0] + centres][:, columns[0] + centres] == code).all())
        quiet = int(4 * module)
        around = out[top + rows[0] - quiet:top + rows[-1] + 1 + quiet,
                     left + columns[0] - quiet:left + columns[-1] + 1 + quiet].copy()
        around[quiet:-quiet, quiet:-quiet] = 255
        self.assertGreater(around.min(), 170)  # four free modules on every side

    def test_back_with_words_only_changes_the_plate(self):
        for words in ("Whispering Wood", "Шепнещата гора, първи комплект от девет герои"):
            out = np.abs(data(cards.back(self.style, words)) - data(frames.back(self.style, "text"))).max(2) > 0
            left, top, right, bottom = frames.PLATES["text"]
            self.assertTrue(out[top:bottom, left:right].any())
            out[top - 6:bottom + 6, left - 6:right + 6] = False
            self.assertFalse(out.any())


class Cyber(NewFrame, unittest.TestCase):
    style = "Cyber Neon"


class Gothic(NewFrame, unittest.TestCase):
    style = "Gothic Horror"


class Ocean(NewFrame, unittest.TestCase):
    style = "Ocean Depths"


class Forest(NewFrame, unittest.TestCase):
    style = "Wild Forest"


class Winter(NewFrame, unittest.TestCase):
    style = "Winter Holiday"


class Pixel(NewFrame, unittest.TestCase):
    style = "Pixel Quest"

    def assertOnGrid(self, image):
        grid = frames.GRIDS[self.style]
        out = data(image)
        blocks = out.reshape(out.shape[0] // grid, grid, out.shape[1] // grid, grid, -1)
        self.assertEqual(int((blocks.max((1, 3)) - blocks.min((1, 3))).max()), 0)

    def test_everything_sits_on_one_pixel_grid(self):
        noisy = Image.fromarray(np.random.default_rng(1).integers(0, 255, (900, 700, 3), np.uint8))
        for rarity in cards.RARITIES:
            for name in ("Рижко", "Великият пазител на Шепнещата планина Лиско"):
                full = cards.draw_full(card(rarity=rarity, name=name, attack=120), noisy, self.style, "center", "007/054 · Гора")
                self.assertOnGrid(full)
                self.assertOnGrid(frames.cut(full, True))
        for back in (cards.back(self.style), cards.back(self.style, "Whispering Wood"), cards.back(self.style, LINK, True)):
            self.assertOnGrid(back)

    def test_few_colours_like_the_old_consoles(self):
        full = cards.draw_full(card(rarity="Legendary"), picture(), self.style, "center")
        self.assertLessEqual(len(full.getcolors(1 << 20)), 256)

    def test_the_picture_can_stay_smooth(self):
        smooth = Image.linear_gradient("L").resize((900, 900), Image.Resampling.BICUBIC).convert("RGB")
        with self.assertRaises(AssertionError):
            self.assertOnGrid(cards.draw_full(card(), smooth, self.style, "center", "", False))

    def test_small_letters_stay_different(self):
        """Without smoothing, small sizes lose the tail of a comma and of Q, and the gap in i and e."""
        def drawn(font, text):
            out = font.paint(text)
            return out[:, :out.any(0).nonzero()[0][-1] + 1]
        for path, sizes, bold in ((cards.TITLES[self.style], range(9, 17), True), (cards.BODIES[self.style], range(10, 14), False)):
            for size in sizes:
                font = cards.Dots(path, size, 3, bold)
                with self.subTest(size=size, bold=bold):
                    for one, other in (",.", "QO", "iI", "il", "ec", "eo", "ео", "йи", "цп", "щш", "ьъ"):
                        self.assertFalse(np.array_equal(drawn(font, one), drawn(font, other)), one + other)
                    rows = drawn(font, "i").any(1)
                    self.assertGreaterEqual(int(np.abs(np.diff(rows.astype(int))).sum()), 4, "i without a gap under the dot")
                    self.assertEqual(font.getlength("Queen, i"), sum(map(font.getlength, "Queen, i")))


class Words(unittest.TestCase):
    """Text that fits version 1.3 fits everywhere, and none of it is ever cut."""

    def inside(self, found, box, text):
        font, lines, *_ = found
        width, height = cards.measure(font, lines)
        self.assertTrue(width <= box[2] - box[0] and height <= box[3] - box[1], (width, height, box))
        self.assertEqual("".join("".join(lines).split()), "".join(text.split()))
        return font

    def longest(self, text, accepted):
        """About the longest start of the text that both old frames accept."""
        low, high = 1, len(text)
        while high - low > 9:
            middle = (low + high) // 2
            try:
                for style in cards.FIRST:
                    accepted(text[:middle].strip(), style)
                low = middle
            except ValueError:
                high = middle
        self.assertLess(high, len(text))
        return text[:low].strip()

    def test_the_longest_old_texts_fit_every_new_frame(self):
        for source in (LATIN * 16, CYRILLIC * 20, "Щит и меч. " * 130, "Непротивоконституционствувателствувайте " * 36):
            text = self.longest(source, cards.fit_text)
            for style in NEW:
                self.inside(cards.fit_text(text, style), frames.layout(style)["text"], text)

    def test_the_longest_old_names_fit_every_new_frame(self):
        for source in ("Великият пазител на Шепнещата планина " * 5, "Grandmaster Orlo of the Whispering Mountain " * 5,
                       "МММ ШШШ ЩЩЩ ЖЖЖ ФФФ ЮЮЮ " * 9, "W" * 200):
            name = self.longest(source, cards.fit_name)
            for style in NEW:
                found = cards.fit_name(name, style)
                self.inside(found, frames.layout(style, found[2])["name"], name)

    def test_letters_shrink_step_by_step(self):
        for style in NEW:
            sizes = []
            for count in (1, 2, 4, 6, 8, 10):
                text = (CYRILLIC * count).strip()
                sizes.append(self.inside(cards.fit_text(text, style), frames.layout(style)["text"], text).size)
            self.assertEqual(sizes, sorted(sizes, reverse=True), style)
            self.assertGreaterEqual(sizes[1], 26, style)  # two sentences are easy to read
            self.assertGreater(sizes[0], sizes[-1], style)

    def test_lines_are_even_and_no_word_stands_alone(self):
        for style in NEW:
            for text in (LATIN.strip(), (LATIN * 2).strip(), (CYRILLIC * 2).strip(), (CYRILLIC * 4).strip()):
                font, lines = cards.fit_text(text, style)
                widths = [font.getlength(x) for x in lines]
                self.assertGreater(min(widths[:-1]), max(widths) * .7, (style, lines))
                self.assertGreater(len(lines[-1].split()), 1, (style, lines))

    def test_impossible_text_is_an_error(self):
        for style in NEW:
            with self.assertRaisesRegex(ValueError, "too long"):
                cards.fit_text(LATIN * 60, style)

    def test_all_fonts_of_the_new_frames_have_both_alphabets(self):
        for path in {*cards.TITLES.values(), *cards.BODIES.values(), *cards.FIGURES.values()}:
            self.assertTrue(path.exists(), path)
            self.assertTrue(cards.has_letters(path, "AZazÉéßñАБЖЩЪЮЯабжщъьюяЇїЄєЫы0123456789.,!?-–'’„“"), path)

    def test_letters_missing_in_a_title_font_use_another_one(self):
        rare = next(x for x in "ĦħŊŋǾǿẀẁ₴ѢѣѪѫ" if all(cards.has_letters(cards.TITLES[s], x) for s in cards.FIRST))
        for style in NEW:
            cards.fit_name(f"Bram {rare}", style)

    def test_label(self):
        self.assertEqual(cards.label_of(7, 54, "Whispering Wood"), "007/054 · Whispering Wood")
        self.assertEqual(cards.label_of(7, 1200, ""), "0007/1200")
        self.assertEqual(cards.label_of(0, 0, " Гора "), "Гора")
        self.assertEqual(cards.label_of(0, 9, ""), "")
        for style in frames.STYLES:
            cards.letters(card(), style, "007/054 · Пазителите на гората")
            with self.assertRaisesRegex(ValueError, "set_name is too long"):
                cards.letters(card(), style, "007/054 · " + "Whispering Wood " * 6)
            with self.assertRaisesRegex(ValueError, "龍"):
                cards.letters(card(), style, "龍")


class Backs(unittest.TestCase):
    def test_qr_code_can_be_read(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("needs OpenCV")
        for text in ("a", LINK, "Шепнещата гора: девет герои", "x" * qr.LARGEST):
            code = np.kron(1 - np.pad(qr.encode(text), 4), np.ones((8, 8), np.uint8)) * np.uint8(255)
            self.assertEqual(cv2.QRCodeDetector().detectAndDecode(code)[0], text)
        for style in ("Pixel Quest", "Arcane"):  # the whole card back, as a camera sees it
            seen = np.asarray(cards.back(style, LINK, True).convert("L"))
            self.assertEqual(cv2.QRCodeDetector().detectAndDecode(seen)[0], LINK, style)

    def test_too_much_for_a_qr_code(self):
        with self.assertRaisesRegex(ValueError, "180"):
            qr.encode("x" * (qr.LARGEST + 1))

    def test_no_text_is_the_plain_back(self):
        for text in ("", "   "):
            self.assertEqual(cards.back("Pixel Quest", text, True).tobytes(), frames.back("Pixel Quest").tobytes())

    def test_too_many_words_and_foreign_letters(self):
        for style in frames.STYLES:
            with self.assertRaisesRegex(ValueError, "back_text is too long"):
                cards.back(style, LATIN * 5)
            with self.assertRaisesRegex(ValueError, "龍"):
                cards.back(style, "龍")


class Options(unittest.TestCase):
    """The node: old calls work as before, the new inputs are optional."""

    def files(self, result):
        return {i["filename"]: OUTPUT / i["subfolder"] / i["filename"] for i in result["ui"]["images"]}

    def test_old_inputs_come_first_and_new_ones_are_optional(self):
        inputs = load().NODE_CLASS_MAPPINGS["BravikronCardMaker"].INPUT_TYPES()
        self.assertEqual(list(inputs["required"]), ["images", "cards", "frame", "crop", "backdrop", "paper", "bleed", "shine_card",
                                                    "filename_prefix"])
        self.assertEqual(inputs["required"]["frame"][0], list(frames.STYLES))
        self.assertEqual(frames.STYLES[:2], cards.FIRST)  # the default stays Storybook
        code = inspect.signature(load().NODE_CLASS_MAPPINGS["BravikronCardMaker"].make).parameters
        for name, (kind, *options) in inputs["optional"].items():  # without a value the node does what the widget shows
            shown = options[0].get("default", kind[0] if isinstance(kind, list) else None)
            self.assertEqual(code[name].default, (shown,), name)

    def test_workflows_saved_with_version_1_3_run_unchanged(self):
        for shine in (9, 3):  # the settings of the two workflows of version 1.3.2
            old = {"frame": "Storybook", "crop": "center", "backdrop": "auto", "paper": "A4", "bleed": True, "shine_card": shine,
                   "filename_prefix": "cards/old"}
            result = run(9, **old)
            self.assertEqual(set(self.files(result)), {*(f"card_{i:02}.png" for i in range(1, 10)), "card_back.png",
                                                       "sheet_A4_1.png", f"shine_{shine:02}.webp"})
            self.assertNotIn("WARNING", result["result"][3])

    def test_the_report_warns_about_small_card_texts(self):
        node = load().NODE_CLASS_MAPPINGS["BravikronCardMaker"]
        grey = [torch.full((1, 64, 64, 3), .5) for _ in range(3)]
        deck = [card(name="Brief Bruno"), card(name="Говорещият Горан", text=CYRILLIC * 8), card(name="Silent Sam", text="")]
        for style in ("Storybook", "Pixel Quest"):
            report = node().make(grey, [deck], [style], ["center"], ["off"], ["A4"], [False], [0], ["cards/small"])["result"][3]
            warnings = [line for line in report.splitlines() if line.startswith("WARNING")]
            self.assertEqual(len(warnings), 1, report)
            self.assertRegex(warnings[0], r'card 2 "Говорещият Горан" is only [2-4]\.\d points in print')

    def test_the_warning_starts_under_five_points(self):
        for style in frames.STYLES:
            sizes = {n: cards.points((LATIN * 12)[:n].strip(), style) for n in (60, 250, 500, 900)}
            self.assertGreaterEqual(sizes[60], 6, style)
            self.assertGreaterEqual(sizes[250], cards.READABLE, style)
            self.assertLess(sizes[500], cards.READABLE, style)
            self.assertEqual(sizes[900], cards.fit_text((LATIN * 12)[:900].strip(), style)[0].size * .24)

    def test_the_bundled_workflows_use_the_new_settings(self):
        inputs = load().NODE_CLASS_MAPPINGS["BravikronCardMaker"].INPUT_TYPES()
        order = [k for part_ in ("required", "optional") for k in inputs[part_] if k not in ("images", "cards")]
        for path in (ROOT / "workflows").glob("Bravikron_Card*.json"):
            nodes = json.loads(path.read_text(encoding="utf-8"))["nodes"]
            node = next(n for n in nodes if n["type"] == "BravikronCardMaker")
            self.assertEqual(list(node["widgets_values_named"]), order, path.name)
            self.assertEqual(node["widgets_values"], list(node["widgets_values_named"].values()))
            self.assertIn(node["widgets_values_named"]["legendary_shine"], cards.STRENGTHS)
            notes = "\n".join(n["widgets_values"][0] for n in nodes if n["type"] == "MarkdownNote")
            for name in (*(f"**{s}**" for s in frames.STYLES), *(f"`{k}`" for k in inputs["optional"])):
                self.assertIn(name, notes, path.name)

    def test_every_legendary_card_shines_with_the_chosen_strength(self):
        node, change = load().NODE_CLASS_MAPPINGS["BravikronCardMaker"], {}
        grey = [torch.full((1, 64, 64, 3), .5) for _ in range(3)]
        deck = [card(name="A", rarity="Legendary"), card(name="B"), card(name="C", rarity="Legendary")]
        for strength in ("off", "light", "medium", "strong"):
            shown = self.files(node().make(grey, [deck], ["Pixel Quest"], ["center"], ["off"], ["A4"], [True], [0], ["cards/shine"],
                                           legendary_shine=[strength]))
            loops = [n for n in shown if n.endswith(".webp")]
            self.assertEqual(loops, [] if strength == "off" else ["shine_01.webp", "shine_03.webp"])
            if loops:
                with Image.open(shown[loops[0]]) as image:
                    first = data(image.convert("RGB"))
                    image.seek(12)
                    change[strength] = np.abs(data(image.convert("RGB")) - first).mean()
        self.assertGreater(change["medium"], change["light"] * 1.3)
        self.assertGreater(change["strong"], change["medium"] * 1.2)

    def test_medium_is_the_shine_of_version_1(self):
        source = cards.draw(card(rarity="Legendary"), picture(), "Pixel Quest", "center")
        old, new = (cards.shine(source, "Arcane", 3, **k) for k in ({}, {"strength": "medium"}))
        self.assertEqual([f.tobytes() for f in old], [f.tobytes() for f in new])

    def test_even_strong_foil_keeps_the_text_readable(self):
        for level in (40, 235):
            grey = Image.new("RGBA", (750, 1050), (level,) * 3 + (255,))
            for style in ("Arcane", "Pixel Quest", "Winter Holiday"):
                change = np.max([np.abs(data(f)[..., :3] - level).max(2) for f in cards.shine(grey, style, 12, "strong")], 0)
                a, b, c, d = (round(v / 1.5) for v in frames.layout(style)["text"])
                self.assertLess(change[b:d, a:c].max(), 70, (style, level))

    def test_numbers_and_set_name(self):
        plain, named = (data(run(2, [torch.full((2, 64, 64, 3), .5)], frame="Pixel Quest", **k)["result"][0] * 255) for k in (
            {}, {"number_from": 7, "set_size": 54, "set_name": "Whispering Wood"}))
        self.assertTrue((plain[:, :990] == named[:, :990]).all())
        self.assertFalse((plain[:, 990:] == named[:, 990:]).all())
        self.assertFalse((named[0] == named[1])[1000:].all())  # 007 and 008

    def test_set_size_must_hold_all_numbers(self):
        with self.assertRaisesRegex(ValueError, "set_size is 8.*number 9"):
            run(3, frame="Pixel Quest", number_from=7, set_size=8)
        run(3, frame="Pixel Quest", number_from=7)  # 0 counts the list: 007/009

    def test_back_text_reaches_the_back_and_errors_come_before_any_file(self):
        out = run(1, frame="Pixel Quest", back_text=LINK, back_as_qr=True)["result"][1]
        self.assertEqual(data(out[0] * 255 + .5).tolist(), data(cards.back("Pixel Quest", LINK, True)).tolist())
        with self.assertRaisesRegex(ValueError, "back_text is too long"):
            run(1, frame="Pixel Quest", back_text=LATIN * 5, filename_prefix="cards/never")
        self.assertFalse(list((OUTPUT / "cards").glob("never*")))


class Same(unittest.TestCase):
    """Storybook and Arcane look the way they did in version 1.3.2. The numbers were taken from that version."""

    @classmethod
    def setUpClass(cls):
        cls.old = json.loads((ROOT / "tests" / "frames_1_3_2.json").read_text(encoding="utf-8"))

    def coarse(self, image, old):
        new = np.asarray(image.convert("RGB").resize((5, 7), Image.Resampling.BOX)).astype(int).ravel()
        self.assertLessEqual(np.abs(new - np.frombuffer(bytes.fromhex(old), np.uint8)).max(), 1)

    def check(self, style):
        for i, rarity in enumerate(cards.RARITIES):
            one = card(rarity=rarity, name=self.old["used"]["names"][i % 3], text=self.old["used"]["texts"][i], attack=i * 333,
                       defense=7)
            full = cards.draw_full(one, picture(), style, "center")
            for image, old in zip((full, frames.cut(full)), self.old["cards"][f"{style} {rarity}"]):
                self.coarse(image, old)
        self.coarse(frames.back(style), self.old["cards"][f"{style} back"][0])

    def test_storybook(self):
        self.check("Storybook")

    def test_arcane(self):
        self.check("Arcane")

    def test_text_size_and_line_breaks(self):
        for style in cards.FIRST:
            for text, old in zip(self.old["used"]["texts"], self.old["text"][style]):
                font, lines = cards.fit_text(text, style)
                self.assertEqual([font.size, lines], old)
            for name, old in zip(self.old["used"]["names"], self.old["names"][style]):
                font, lines, tall = cards.fit_name(name, style)
                self.assertEqual([font.size, lines, tall], old)


if __name__ == "__main__":
    unittest.main()
