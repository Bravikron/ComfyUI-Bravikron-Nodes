# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import json
import unittest

from .helpers import ROOT, load, part


class Checks:
    ours = ("BravikronCardList", "BravikronCardMaker")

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
        found = [n for n in self.nodes.values() if n["type"].startswith(("Bravikron", "IconForge"))]
        self.assertEqual({n["type"] for n in found}, set(self.ours))
        for node in found:
            code = load().NODE_CLASS_MAPPINGS[node["type"]]
            self.assertEqual([(o["name"], o["type"]) for o in node["outputs"]],
                             list(zip(getattr(code, "RETURN_NAMES", code.RETURN_TYPES), code.RETURN_TYPES)))
            named = node["widgets_values_named"]
            self.assertEqual(node["widgets_values"], list(named.values()))
            for name, (options, *_) in code.INPUT_TYPES()["required"].items():
                if isinstance(options, list):
                    self.assertIn(named[name], options)
                elif options in ("STRING", "INT", "FLOAT", "BOOLEAN"):
                    self.assertIn(name, named)

    def test_only_core_and_bravikron_nodes(self):
        self.assertLessEqual({n["type"] for n in self.nodes.values()} - self.core,
                             set(self.ours))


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


class NoModelExample(Checks):
    """The two small examples: one picture in, saved pictures out, every widget in the order of the node code."""

    def test_widgets_follow_the_order_of_the_code(self):
        for node in (n for n in self.nodes.values() if n["type"] in self.ours):
            inputs = load().NODE_CLASS_MAPPINGS[node["type"]].INPUT_TYPES()["required"]
            expected = []
            for name in inputs:
                if inputs[name][0] != "IMAGE":
                    expected += [name, "control_after_generate"] if name == "seed" else [name]
            self.assertEqual(list(node["widgets_values_named"]), expected)

    def test_starts_from_the_comfyui_example_picture(self):
        self.assertEqual(self.one("LoadImage")["widgets_values"], ["example.png", "image"])


class FilmFinish(NoModelExample, unittest.TestCase):
    file = "Bravikron_Film_Finish.json"
    ours = ("BravikronFilmFinish",)
    core = {"LoadImage", "SaveImage", "MarkdownNote"}

    def test_one_node_for_each_look(self):
        looks = [n["widgets_values_named"]["mode"] for n in self.nodes.values() if n["type"] in self.ours]
        self.assertEqual(looks, ["Retro Film", "Instant Film"])


class PixelGridCleaner(NoModelExample, unittest.TestCase):
    file = "Bravikron_Pixel_Grid_Cleaner.json"
    ours = ("BravikronPixelGridCleaner",)
    core = {"LoadImage", "SaveImage", "PreviewAny", "MarkdownNote"}

    def test_sprite_enlarged_and_report_are_used(self):
        self.assertTrue(all(o["links"] for o in self.one("BravikronPixelGridCleaner")["outputs"]))


if __name__ == "__main__":
    unittest.main()
