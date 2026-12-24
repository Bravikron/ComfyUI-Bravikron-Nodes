# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""OpenCV, whichever build is already installed.

opencv-python, opencv-contrib-python and the two headless builds all write to the same `cv2`
folder. Installing a second one overwrites files of the first and can break other nodes, so this
package does not list any of them as a dependency. It uses the one that is there, and says what
to do when there is none.
"""
import sys
from importlib import metadata

NAMES = ("opencv-python", "opencv-contrib-python", "opencv-python-headless", "opencv-contrib-python-headless")


def installed():
    found = []
    for name in NAMES:
        try:
            found.append(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    return found


def problem(reason=""):
    have, pip = installed(), f'"{sys.executable}" -m pip install'
    if not have:
        return ("Film Finish needs OpenCV and this Python has none. "
                f"Close ComfyUI, run this and start it again:  {pip} opencv-python-headless")
    return (f"Film Finish cannot use the installed OpenCV ({', '.join(have)}). {reason} "
            f"Close ComfyUI and reinstall the same package, do not add a second one:  "
            f"{pip} --force-reinstall --no-deps {have[0].split()[0]}")


class _Missing:
    """The message appears on the node when it runs."""

    def __init__(self, reason=""):
        self._reason = reason

    def __getattr__(self, name):
        raise RuntimeError(problem(self._reason))


try:
    import cv2
    if not hasattr(cv2, "GaussianBlur"):  # leftovers of an uninstalled build
        cv2 = _Missing("It is incomplete.")
except ImportError as e:
    cv2 = _Missing(f"It does not load: {e}.")
