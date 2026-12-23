# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

from pathlib import Path
import unittest

from PIL import Image
import torch

from .helpers import OUTPUT, card, load


def run(count, images=None, **changes):
    """Call the node the way ComfyUI does for INPUT_IS_LIST: every input is a list."""
    node = load().NODE_CLASS_MAPPINGS["BravikronCardMaker"]
    options = {"frame": "Storybook", "crop": "center", "paper": "A4", "bleed": True, "backdrop": "auto", "shine_card": 0,
               "filename_prefix": "cards/test", **changes}
    images = [torch.rand(1, 64, 64, 3) for _ in range(count)] if images is None else images
    return node().make(images=images, cards=[[card(name=f"Hero {i}") for i in range(count)]],
                       **{k: [v] for k, v in options.items()})


class CardMakerNode(unittest.TestCase):
    def files(self, result):
        return [OUTPUT / i["subfolder"] / i["filename"] for i in result["ui"]["images"]]

    def test_one_card(self):
        cards, back, sheets, report = run(1)["result"]
        self.assertEqual(tuple(cards.shape), (1, 1050, 750, 4))
        self.assertEqual(tuple(back.shape), (1, 1050, 750, 4))
        self.assertEqual([tuple(s.shape) for s in sheets], [(1, 3508, 2480, 3)])
        self.assertIn("1 card", report)

    def test_ten_cards_make_two_sheets_per_paper(self):
        sheets = run(10, paper="A4 + US Letter")["result"][2]
        self.assertEqual([s.shape[1] for s in sheets], [3508, 3508, 3300, 3300])

    def test_accepts_a_batch_of_ready_pictures_in_mixed_sizes(self):
        images = [torch.rand(2, 32, 96, 3), torch.rand(1, 96, 32, 4)]
        self.assertEqual(run(3, images)["result"][0].shape[0], 3)

    def test_different_counts_are_an_error(self):
        with self.assertRaisesRegex(ValueError, "2 pictures.*3 cards"):
            run(3, [torch.rand(2, 32, 32, 3)])

    def test_files_have_300_dpi_and_a_new_folder_every_run(self):
        first, second = self.files(run(1)), self.files(run(1))
        self.assertNotEqual(first[0].parent, second[0].parent)
        for path in (p for p in Path(first[0].parent).rglob("*.png")):
            with Image.open(path) as image:
                self.assertEqual(round(image.info["dpi"][0]), 300, path)

    def test_shine_is_an_endless_animated_webp(self):
        result = run(2, shine_card=2)
        path = next(Path(self.files(result)[0].parent).rglob("*.webp"))
        with Image.open(path) as image:
            self.assertGreater(image.n_frames, 20)
            self.assertEqual((image.info["loop"], image.size), (0, (500, 700)))
        self.assertLess(path.stat().st_size, 3_000_000)

    def test_report_has_the_real_bleed(self):
        report = run(1, paper="A4 + US Letter")["result"][3]
        self.assertRegex(report, r"A4: bleed 1\.\d+ mm")
        self.assertRegex(report, r"US Letter: bleed 0\.\d+ mm")
        self.assertNotIn("bleed", run(1, bleed=False)["result"][3])

    def test_backdrop_off_keeps_the_white(self):
        white = torch.ones(1, 200, 200, 3)
        white[:, 60:140, 60:140] = .1
        auto, off = (run(1, [white], backdrop=b)["result"] for b in ("auto", "off"))
        self.assertGreater(off[0][0, 200, 375, :3].min(), .97)
        self.assertLess(auto[0][0, 200, 375, :3].min(), .95)
        self.assertIn("card 1", auto[3])

    def test_shine_card_must_exist(self):
        with self.assertRaisesRegex(ValueError, "shine_card"):
            run(2, shine_card=3)

    def test_prefix_cannot_leave_the_output_folder(self):
        with self.assertRaisesRegex(ValueError, "filename_prefix"):
            run(1, filename_prefix="../../outside")
