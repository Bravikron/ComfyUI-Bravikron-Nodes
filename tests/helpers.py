# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""Load the package without ComfyUI: only folder_paths is replaced, and it writes to a temporary folder."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types

ROOT = Path(__file__).resolve().parent.parent
NAME = "bravikron_nodes_under_test"
OUTPUT = Path(tempfile.gettempdir()) / "bravikron-card-tests"


def load():
    if NAME not in sys.modules:
        OUTPUT.mkdir(exist_ok=True)
        stub = types.ModuleType("folder_paths")
        stub.get_output_directory = lambda: str(OUTPUT)
        sys.modules["folder_paths"] = stub
        spec = importlib.util.spec_from_file_location(NAME, ROOT / "__init__.py",
                                                      submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[NAME] = module
        spec.loader.exec_module(module)
    return sys.modules[NAME]


def part(name):
    load()
    return importlib.import_module(f"{NAME}.{name}")


def card(**changes):
    return {"name": "Bramble", "rarity": "Rare", "attack": 4, "defense": 6, "text": "Guards the old oak.",
            "picture": "a hedgehog", **changes}
