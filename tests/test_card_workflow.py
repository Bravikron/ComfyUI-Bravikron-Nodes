# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import json
import unittest

from .helpers import ROOT, load, part


class Checks:
    def setUp(self):
        self.flow = json.loads((ROOT / "workflows" / self.file).read_text(encoding="utf-8"))
        self.nodes = {n["id"]: n for n in self.flow["nodes"]}

    def one(self, kind):
        found = [n for n in self.nodes.values() if n["type"] == kind]
        self.assertEqual(len(found), 1, kind)
        return found[0]

    def test_links_match_both_ends(self):
        for link, source, out, target, slot, kind in self.flow["links"]:
            self.assertIn(link, self.nodes[source]["outputs"][out]["links"])
            self.assertEqual(self.nodes[target]["inputs"][slot]["link"], link)
            self.assertEqual(self.nodes[source]["outputs"][out]["type"], kind)

    def test_our_nodes_match_their_code(self):
        for kind in ("BravikronCardList", "BravikronCardMaker"):
            node, code = self.one(kind), load().NODE_CLASS_MAPPINGS[kind]
            self.assertEqual([(o["name"], o["type"]) for o in node["outputs"]],
                             list(zip(code.RETURN_NAMES, code.RETURN_TYPES)))
            named = node["widgets_values_named"]
            for name, (options, *_) in code.INPUT_TYPES()["required"].items():
                if isinstance(options, list):
                    self.assertIn(named[name], options)
                elif options in ("STRING", "INT", "BOOLEAN"):
                    self.assertIn(name, named)

    def test_only_core_and_bravikron_nodes(self):
        self.assertLessEqual({n["type"] for n in self.nodes.values()} - self.core,
                             {"BravikronCardList", "BravikronCardMaker"})


class Krea2(Checks, unittest.TestCase):
    file = "Bravikron_Card_Maker_Krea2_Turbo.json"
    core = {"UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "CLIPTextEncode", "ConditioningZeroOut",
            "EmptyLatentImage", "KSampler", "VAEDecode", "PreviewImage", "PreviewAny", "MarkdownNote"}

    def test_nine_heroes_and_turbo_settings(self):
        self.assertEqual(len(part("cards").parse(self.one("BravikronCardList")["widgets_values"][0])), 9)
        self.assertEqual(self.one("KSampler")["widgets_values"][2:], [8, 1, "euler", "simple", 1])

    def test_same_cards_as_the_list_file(self):
        parse = part("cards").parse
        text = (ROOT / "card_lists" / "chibi_fantasy_animals.txt").read_text(encoding="utf-8")
        self.assertEqual(parse(self.one("BravikronCardList")["widgets_values"][0]), parse(text))


class OwnPictures(Checks, unittest.TestCase):
    file = "Bravikron_Cards_From_Your_Own_Pictures.json"
    core = {"LoadImage", "CreateList", "PreviewAny", "MarkdownNote"}  # no model of any kind

    def test_one_picture_for_every_card_in_the_same_order(self):
        cards = part("cards").parse(self.one("BravikronCardList")["widgets_values"][0])
        wired = [i["link"] for i in self.one("CreateList")["inputs"] if i["link"] is not None]
        sources = [self.nodes[link[1]] for link in self.flow["links"] if link[0] in wired]
        self.assertEqual([n["type"] for n in sources], ["LoadImage"] * len(cards))
        self.assertEqual([n["title"] for n in sources], [f"Picture for card {i}" for i in range(1, len(cards) + 1)])


if __name__ == "__main__":
    unittest.main()
