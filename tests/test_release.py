# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import re
import unittest

from .helpers import ROOT, part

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

    def test_card_lists_are_valid(self):
        lists = sorted((ROOT / "card_lists").glob("*.txt"))
        self.assertEqual(len(lists), 2)
        for path in lists:
            self.assertEqual(len(part("cards").parse(path.read_text(encoding="utf-8"))), 9, path.name)

    def test_every_font_has_its_licence(self):
        for font in (ROOT / "fonts").glob("*.ttf"):
            licence = font.with_name(font.stem.split("-")[0] + "-OFL.txt").read_text(encoding="utf-8")
            self.assertIn("SIL OPEN FONT LICENSE Version 1.1", licence, font.name)


if __name__ == "__main__":
    unittest.main()
