# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

import tomllib
import unittest
from unittest import mock

import numpy as np

from .helpers import ROOT, part


class OpenCV(unittest.TestCase):
    def test_no_build_is_installed_next_to_another(self):
        wanted = [line for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
        self.assertEqual(wanted, tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"])
        self.assertFalse([w for w in wanted if "opencv" in w])

    def test_message_when_it_is_missing_or_broken(self):
        cv = part("cv")
        with mock.patch.object(cv, "installed", return_value=[]), self.assertRaisesRegex(RuntimeError, "install opencv-python-headless$"):
            cv._Missing().resize
        with mock.patch.object(cv, "installed", return_value=["opencv-contrib-python 5.1"]), \
                self.assertRaisesRegex(RuntimeError, "--no-deps opencv-contrib-python$"):
            cv._Missing("It is incomplete.").resize

    def test_both_looks_run_with_the_installed_build(self):
        if isinstance(part("cv").cv2, part("cv")._Missing):
            self.skipTest("this Python has no OpenCV")
        film, picture = part("film"), np.random.default_rng(0).integers(0, 256, (96, 64, 3), np.uint8)
        near = np.tile(np.linspace(0, 1, 64, dtype=np.float32), (96, 1))
        for depth in (None, near):
            self.assertEqual(film.retro(picture, np.random.default_rng(1), "auto", depth, 1.0, True).shape, picture.shape)
        self.assertEqual(film.instant(picture, np.random.default_rng(1), 1.0, True, False, .15).shape, picture.shape)


if __name__ == "__main__":
    unittest.main()
