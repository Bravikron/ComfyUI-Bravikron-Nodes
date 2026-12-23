# ComfyUI Bravikron Nodes

Bravikron Labs custom nodes for ComfyUI. They supply the item prompt and transparent PNG exporter used by Bravikron RPG Icon Generator, the Film Finish node for film looks, and the Pixel Grid Cleaner node for game-ready pixel art.

| Node | Behavior |
| --- | --- |
| **Bravikron RPG Icons · Item Description** (`IconForgeItemPrompt`) | Combines an item description with a fixed style and magenta-background prompt. |
| **Bravikron RPG Icons · Padding and PNG Export** (`IconForgeReleaseExport`) | Accepts one 768 × 768 image on a uniform magenta background. Extracts the silhouette, removes magenta spill and writes true-alpha RGBA PNGs. Choose 32, 64, 128, 256, 512, the 768 master, or all sizes. Outputs go to `ComfyUI/output/IconForge/`. |
| **Bravikron Pixel Grid Cleaner** (`BravikronPixelGridCleaner`) | Turns generated pixel art into a true-size sprite, for example 32 × 32, with one colour per pixel and a transparent background. |
| **Bravikron Film Finish** (`BravikronFilmFinish`) | CPU film look on any image: Retro Film or Instant Film, with strength, grain on/off and, for Instant Film, a white card frame on/off. The Retro Film flash scene needs a depth map. |

## Card Maker (local test)

Two nodes turn a text list into a matching set of collectible cards. Write one card per line:

`Name | Rarity | Attack | Defense | Card text | Picture prompt`

Rarity is Common, Rare, Epic or Legendary. Attack and Defense are whole numbers from 0 to 999. Empty lines and lines starting with `#` are ignored. A bad line stops the run with its line number and the reason.

**Bravikron Card List** (`BravikronCardList`) adds the LoRA trigger and a shared style to every picture prompt. Connect `prompts` to the text encoder and `seeds` to the sampler: one run makes all pictures, one at a time.

**Bravikron Card Maker** (`BravikronCardMaker`) takes the pictures and `cards`. It also works with ready pictures and no model, one picture per card in the order of the list. It runs on the CPU and saves everything in a new folder inside `ComfyUI/output/`.

| Input | Values | Notes |
| --- | --- | --- |
| `frame` | Storybook, Arcane | Both are original designs drawn by code. |
| `crop` | center, top, bottom | Part of a tall picture to keep. Pictures are never stretched. |
| `backdrop` | auto, off | auto paints a soft background in the rarity colour when a picture has a plain white one. Only white connected to the picture edges changes. Characters without a clear outline are left alone. |
| `paper` | A4, US Letter, A4 + US Letter | 3 x 3 sheets, 300 DPI, cards of 63.5 x 88.9 mm. Print at 100 percent. |
| `bleed` | on, off | On: square corners, art past the card edge, gaps and cut marks at the real edge. The bleed is 2 mm, or less when nine cards do not fit; the report has the real value. Off: finished cards side by side. |
| `shine_card` | 0 to 999 | Number of the card that gets a looping holographic WebP, 500 x 700 px. 0 = none. |
| `filename_prefix` | text | Folder name inside the output folder. |

Cards are 750 x 1050 px PNG files with transparent rounded corners. Names and texts in Latin and Cyrillic shrink and wrap to fit. A long name gets two lines and a taller banner; one that is still too long stops the run with its line number. The workflow for Krea 2 Turbo is in `workflows/`, ready card lists are in `card_lists/`. Pictures of 1120 x 1008 fit the window of both frames almost without cropping.

## Pixel Grid Cleaner

Image models draw pixel art as large soft squares, and the squares are sometimes shifted by half a cell. A plain resize then mixes neighbouring colours and leaves a tinted outline. This node looks for the grid first, takes the main colour of every cell, removes the flat background and gives a sprite in its real size.

Connect the decoded image to `images`, then save `sprite` and `enlarged` with two Save Image nodes. Both are RGBA. Runs on the CPU in about a second per image.

| Input | Values | Notes |
| --- | --- | --- |
| `grid_size` | 8 to 128 | Pixels across the sprite. The image must be square and its side a multiple of this, for example 1024 x 1024 for 32. |
| `colors` | 0 to 256 | Most colours in the sprite. 0 = no limit. |
| `remove_background` | on, off | For a flat background that touches the border. Magenta works best. |
| `center` | on, off | Off keeps the position, for animation frames. |
| `padding` | 0 to 32 | Empty pixels on every side. |
| `preview_scale` | 1 to 32 | Size of the `enlarged` output. |

The `report` output gives the sprite size, the grid offset and the number of unclear cells. Many unclear cells mean the source image is not on a clean grid: try another seed. Details smaller than one cell are lost, and parts of the drawing in the background colour become transparent.

## Film Finish

Connect any image to `images`. The node runs on the CPU and gives the same result for the same input and seed.

| Input | Values | Notes |
| --- | --- | --- |
| `mode` | Retro Film, Instant Film | |
| `strength` | 0.0 to 1.0 | 0 keeps the original colours. With Instant Film and `frame` on, 0 adds only the card. |
| `grain` | on, off | |
| `frame` | on, off | Instant Film only: square crop on a white card. Off keeps the image size. |
| `scene` | auto, flash, day, night | Retro Film only. `auto` uses flash when depth is connected, otherwise day. |
| `crop_top` | 0.0 to 1.0 | Where the square crop sits on portrait images. |
| `seed` | integer | Grain and paper texture. |
| `depth` (optional) | IMAGE, near = bright | Needed for the flash scene, for example from Depth Anything 3 Mono Large (Apache-2.0). No model is bundled. |

## Install

From your ComfyUI directory:

```sh
git clone --branch v1.2.0 https://github.com/Bravikron/ComfyUI-Bravikron-Nodes.git custom_nodes/ComfyUI-Bravikron-Nodes
python -m pip install -r custom_nodes/ComfyUI-Bravikron-Nodes/requirements.txt
```

Use the Python interpreter that runs ComfyUI. If you already installed the bundled `BravikronIconForgeRelease` folder, move it outside `custom_nodes` to avoid duplicate node registrations. Restart ComfyUI and look under **image → Bravikron**.

When the package is listed in ComfyUI Manager, search for **Bravikron Nodes** or `bravikron-nodes`, install it and restart ComfyUI. See [ComfyUI Registry publishing and Manager integration](https://docs.comfy.org/registry/publishing).

## Compatibility

The original workflow was validated with ComfyUI 0.47.0, frontend 1.61.13, Python 3.12.7, NumPy 2.5.5, Pillow 13.0.0 and SciPy 1.18.1. The exporter performs background removal on the CPU using deterministic chroma keying. The separate RPG Icon Generator workflow documents its generation model and hardware requirements.

## License and links

Copyright © 2026 Bravikron Labs. The original Bravikron node source is distributed under the [MIT License](LICENSE), matching the current Civitai workflow archive. Earlier GPL-3.0 and MIT grants remain in effect for copies received under those terms. See the [v1.0.0 release](https://github.com/Bravikron/ComfyUI-Bravikron-Nodes/releases/tag/v1.0.0) for its original GPL-3.0 distribution. See [third-party notices](THIRD_PARTY_NOTICES.md).

[Bravikron Labs website](https://bravikron.com) · [Bravikron on GitHub](https://github.com/Bravikron) · [RPG Icon Generator workflow on Civitai](https://civitai.com/models/3075741/bravikron-rpg-icon-generator-true-alpha-png?modelVersionId=3505154)
