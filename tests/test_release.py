# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import re
import unittest

from PIL import Image

from .helpers import ROOT, load, part

TEXT = {".py", ".md", ".txt", ".json", ".toml", ""}


def shipped():
    ignored = {line.strip().rstrip("/") for line in (ROOT / ".comfyignore").read_text(encoding="utf-8").splitlines()}
    return [p for p in ROOT.rglob("*") if p.is_file() and not ignored & set(p.relative_to(ROOT).parts)
            and not {".git", "__pycache__"} & set(p.relative_to(ROOT).parts)]


class Release(unittest.TestCase):
    def read(self, name):
        return (ROOT / name).read_text(encoding="utf-8")

    def test_one_version_everywhere(self):
        version = re.search(r'^version = "(.+)"', self.read("pyproject.toml"), re.M)[1]
        self.assertEqual(re.search(r"^## (.+)", self.read("CHANGELOG.md"), re.M)[1], version)
        self.assertIn(f"--branch v{version} ", self.read("README.md"))

    def test_no_private_paths_and_no_pictures(self):
        for path in shipped():
            self.assertNotIn(path.suffix.lower(), {".png", ".jpg", ".jpeg", ".webp", ".safetensors"}, path.name)
            if path.suffix in TEXT:
                text = path.read_text(encoding="utf-8")
                self.assertIsNone(re.search(r"\b[A-Za-z]:[\\/]+(?!/)[A-Za-z]|/Users/|/home/|styles[\\/]", text), path.name)

    def test_readme_pictures_exist_and_every_node_is_listed(self):
        readme = self.read("README.md")
        pictures = re.findall(r'src="([^"]+)"', readme)
        self.assertEqual(len(pictures), 6)
        for picture in pictures:
            self.assertTrue((ROOT / picture).is_file(), picture)
        for kind in load().NODE_CLASS_MAPPINGS:
            self.assertIn(f"<code>{kind}</code>", readme)
        for path in (ROOT / "workflows").iterdir():
            self.assertIn(f"`{path.name}`", readme)

    def test_registry_icon_and_banner(self):
        for name, fits in (("Icon", lambda w, h: w == h <= 400), ("Banner", lambda w, h: w * 9 == h * 21)):
            url = re.search(rf'^{name} = "(.+)"', self.read("pyproject.toml"), re.M)[1]
            path = url.split("/ComfyUI-Bravikron-Nodes/main/")[1]
            with Image.open(ROOT / path) as picture:
                self.assertTrue(fits(*picture.size), name)

    def test_card_lists_are_valid(self):
        lists = sorted((ROOT / "card_lists").glob("*.txt"))
        self.assertEqual(len(lists), 3)
        for path in lists:
            self.assertEqual(len(part("cards").parse(path.read_text(encoding="utf-8"))), 9, path.name)

    def test_every_font_has_its_licence(self):
        for font in (ROOT / "fonts").glob("*.ttf"):
            licence = font.with_name(font.stem.split("-")[0] + "-OFL.txt").read_text(encoding="utf-8")
            self.assertIn("SIL OPEN FONT LICENSE Version 1.1", licence, font.name)

    def test_asset_licence_lists_exactly_the_shipped_assets(self):
        text = self.read("LICENSE-ASSETS.md")
        assets = {p.relative_to(ROOT).as_posix() for d in ("workflows", "card_lists") for p in (ROOT / d).iterdir()}
        covered = text.split("## What this covers")[1].split("## What this does not cover")[0]
        self.assertEqual(set(re.findall(r"^- `([^`]+)`", covered, re.M)), assets | {"frames.py"})
        for style in part("frames").STYLES:
            self.assertIn(f"**{style}**", covered)

    def test_licence_texts_say_the_same(self):
        terms = ("Free to use. The cards and pictures you make are yours: use them, share them or sell them, including "
                 "the frame drawn on the cards. Please do not sell the workflows, card lists or frame designs themselves, and do not put "
                 "them behind a paywall. Models, LoRAs and fonts have their own licenses.")
        for name in ("LICENSE-ASSETS.md", "README.md", "NOTICE"):
            self.assertIn(terms, " ".join(self.read(name).split()), name)

    def test_nothing_forbids_selling_finished_cards(self):
        for name in ("LICENSE-ASSETS.md", "README.md", "NOTICE", "THIRD_PARTY_NOTICES.md", "pyproject.toml", "frames.py"):
            text = " ".join(self.read(name).split())
            self.assertIsNone(re.search(r"personal use|non-commercial|not for sale|do not sell them", text, re.I), name)

    def test_only_frames_py_is_outside_mit(self):
        for path in ROOT.glob("*.py"):
            head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:6])
            if path.name == "frames.py":
                self.assertNotIn("License-Identifier: MIT", head)
                self.assertIn("LICENSE-ASSETS.md", head)
            else:
                self.assertIn("License-Identifier: MIT", head, path.name)

    def test_no_text_calls_the_assets_mit(self):
        for name in ("README.md", "NOTICE", "LICENSE-ASSETS.md", "THIRD_PARTY_NOTICES.md", "pyproject.toml"):
            for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", self.read(name)):
                if re.search(r"\bMIT\b", sentence) and "not covered by the MIT" not in sentence:
                    self.assertIsNone(re.search(r"workflow|card list|frame designs", sentence, re.I), f"{name}: {sentence}")
                    if re.search(r"python (code|source)|node source", sentence, re.I):
                        self.assertIn("except", sentence, f"{name}: {sentence}")
                        self.assertIn("frames.py", sentence, f"{name}: {sentence}")


if __name__ == "__main__":
    unittest.main()
