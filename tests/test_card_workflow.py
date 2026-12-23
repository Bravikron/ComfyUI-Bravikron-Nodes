# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import json
import unittest

from .helpers import ROOT, load, part


class Workflow(unittest.TestCase):
    def setUp(self):
        text = (ROOT / "workflows" / "Bravikron_Card_Maker_Krea2_Turbo.json").read_text(encoding="utf-8")
        self.flow = json.loads(text)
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

    def test_nine_heroes_and_turbo_settings(self):
        self.assertEqual(len(part("cards").parse(self.one("BravikronCardList")["widgets_values"][0])), 9)
        self.assertEqual(self.one("KSampler")["widgets_values"][2:], [8, 1, "euler", "simple", 1])

    def test_only_core_and_bravikron_nodes(self):
        core = {"UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "CLIPTextEncode", "ConditioningZeroOut",
                "EmptyLatentImage", "KSampler", "VAEDecode", "PreviewImage", "PreviewAny", "MarkdownNote"}
        self.assertLessEqual({n["type"] for n in self.nodes.values()} - core, {"BravikronCardList", "BravikronCardMaker"})
