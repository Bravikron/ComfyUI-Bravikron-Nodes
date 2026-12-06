# ComfyUI Bravikron Nodes

Bravikron Labs custom nodes for ComfyUI. The first release supplies the item prompt and transparent PNG exporter used by Bravikron RPG Icon Generator.

| Node | Behavior |
| --- | --- |
| **Bravikron RPG Icons · Item Description** (`IconForgeItemPrompt`) | Combines an item description with a fixed style and magenta-background prompt. |
| **Bravikron RPG Icons · Padding and PNG Export** (`IconForgeReleaseExport`) | Accepts one 768 × 768 image on a uniform magenta background. Extracts the silhouette, removes magenta spill and writes true-alpha RGBA PNGs. Choose 32, 64, 128, 256, 512, the 768 master, or all sizes. Outputs go to `ComfyUI/output/IconForge/`. |

## Install

From your ComfyUI directory:

```sh
git clone --branch v1.0.1 https://github.com/Bravikron/ComfyUI-Bravikron-Nodes.git custom_nodes/ComfyUI-Bravikron-Nodes
python -m pip install -r custom_nodes/ComfyUI-Bravikron-Nodes/requirements.txt
```

Use the Python interpreter that runs ComfyUI. If you already installed the bundled `BravikronIconForgeRelease` folder, move it outside `custom_nodes` to avoid duplicate node registrations. Restart ComfyUI and look under **image → Bravikron**.

When the package is listed in ComfyUI Manager, search for **Bravikron Nodes** or `bravikron-nodes`, install it and restart ComfyUI. See [ComfyUI Registry publishing and Manager integration](https://docs.comfy.org/registry/publishing).

## Compatibility

The original workflow was validated with ComfyUI 0.47.0, frontend 1.61.13, Python 3.12.7, NumPy 2.5.5, Pillow 13.0.0 and SciPy 1.18.1. The exporter performs background removal on the CPU using deterministic chroma keying. The separate RPG Icon Generator workflow documents its generation model and hardware requirements.

## License and links

Copyright © 2026 Bravikron Labs. The original Bravikron node source is distributed under the [MIT License](LICENSE), matching the current Civitai workflow archive. Earlier GPL-3.0 and MIT grants remain in effect for copies received under those terms. See the [v1.0.0 release](https://github.com/Bravikron/ComfyUI-Bravikron-Nodes/releases/tag/v1.0.0) for its original GPL-3.0 distribution. See [third-party notices](THIRD_PARTY_NOTICES.md).

[Bravikron Labs website](https://bravikron.com) · [Bravikron on GitHub](https://github.com/Bravikron) · [RPG Icon Generator workflow on Civitai](https://civitai.com/models/3075741/bravikron-rpg-icon-generator-true-alpha-png?modelVersionId=3505154)
