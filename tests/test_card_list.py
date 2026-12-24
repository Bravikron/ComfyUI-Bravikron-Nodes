# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import unittest

from .helpers import ROOT, load, part

cards = part("cards")
GOOD = "Bramble | Rare | 4 | 6 | Guards the old oak. | a hedgehog knight"


class CardList(unittest.TestCase):
    def fails(self, text, *words):
        with self.assertRaises(ValueError) as caught:
            cards.parse(text)
        for word in words:
            self.assertIn(word, str(caught.exception))

    def test_reads_all_fields(self):
        self.assertEqual(cards.parse(GOOD), [{
            "name": "Bramble", "rarity": "Rare", "attack": 4, "defense": 6,
            "text": "Guards the old oak.", "picture": "a hedgehog knight"}])

    def test_skips_empty_lines_and_comments(self):
        self.assertEqual(len(cards.parse(f"\n# heroes\n   \n{GOOD}\n  # more\n{GOOD}\n")), 2)

    def test_accepts_windows_lines_and_byte_order_mark(self):
        self.assertEqual([c["name"] for c in cards.parse(f"\ufeff{GOOD}\r\n{GOOD}\r\n")], ["Bramble"] * 2)

    def test_rarity_ignores_case(self):
        self.assertEqual(cards.parse(GOOD.replace("Rare", "LEGENDARY"))[0]["rarity"], "Legendary")

    def test_keeps_cyrillic(self):
        card = cards.parse("Таралеж Бодльо | Epic | 3 | 9 | Пази дъба. | a hedgehog")[0]
        self.assertEqual((card["name"], card["text"]), ("Таралеж Бодльо", "Пази дъба."))

    def test_empty_list(self):
        self.fails("", "no cards")
        self.fails("# only a comment\n\n", "no cards")

    def test_missing_field_names_the_real_line(self):
        self.fails(f"# title\n\n{GOOD}\nBramble | Rare | 4 | 6 | text", "Line 4", "5", "6")

    def test_too_many_fields(self):
        self.fails(GOOD + " | extra", "Line 1", "7")

    def test_unknown_rarity(self):
        self.fails(GOOD.replace("Rare", "Mythic"), "Line 1", "Mythic", "Legendary")

    def test_attack_and_defense_are_whole_numbers(self):
        self.fails(GOOD.replace("| 4 |", "| four |"), "Line 1", "Attack", "four")
        self.fails(GOOD.replace("| 6 |", "| -6 |"), "Line 1", "Defense", "-6")
        self.fails(GOOD.replace("| 6 |", "| 1000 |"), "Line 1", "Defense", "1000")

    def test_empty_name_and_prompt(self):
        self.fails(GOOD.replace("Bramble", " "), "Line 1", "Name")
        self.fails("Bramble | Rare | 4 | 6 | text | ", "Line 1", "Picture prompt")

    def test_empty_card_text_is_allowed(self):
        self.assertEqual(cards.parse(GOOD.replace("Guards the old oak.", ""))[0]["text"], "")

    def test_long_name_and_text_name_their_line(self):
        self.fails(GOOD + "\n" + GOOD.replace("Bramble", "Bartholomew the Everlasting " * 4), "Line 2", "name", "too long")
        self.fails(GOOD + "\n\n" + GOOD.replace("Guards", "word " * 4000), "Line 3", "too long")

    def test_bundled_lists_are_ready_to_paste(self):
        lists = sorted((ROOT / "card_lists").glob("*.txt"))
        self.assertEqual([p.name for p in lists], ["chibi_fantasy_animals.txt", "cozy_storybook_animals.txt",
                                                   "winter_holiday_animals.txt"])
        for path in lists:
            self.assertEqual(len(cards.parse(path.read_text(encoding="utf-8"))), 9)

    def test_reports_every_bad_line_at_once(self):
        self.fails(f"broken\n{GOOD}\n{GOOD.replace('Rare', 'Shiny')}", "Line 1", "Line 3", "Shiny")


class CardListNode(unittest.TestCase):
    def setUp(self):
        self.node = load().NODE_CLASS_MAPPINGS["BravikronCardList"]

    def test_prompts_and_seeds_are_lists_so_pictures_run_one_by_one(self):
        self.assertEqual(self.node.OUTPUT_IS_LIST, (True, True, False))
        prompts, seeds, data = self.node().read("\n".join([GOOD] * 9), "CHIBISTICKER STYLE,", "forest, soft light", 7)
        self.assertEqual(prompts, ["CHIBISTICKER STYLE, a hedgehog knight, forest, soft light"] * 9)
        self.assertEqual(seeds, list(range(7, 16)))
        self.assertEqual(len(data), 9)

    def test_empty_trigger_and_style_leave_no_commas(self):
        self.assertEqual(self.node().read(GOOD, " ", "", 0)[0], ["a hedgehog knight"])

    def test_seeds_stay_in_the_sampler_range(self):
        top = 0xffffffffffffffff
        self.assertEqual(self.node().read(f"{GOOD}\n{GOOD}", "", "", top)[1], [top, 0])
