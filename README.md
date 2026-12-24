# ComfyUI Bravikron Nodes

Six ComfyUI nodes that turn generated pictures into finished things: printable card decks, true-size pixel sprites, film looks and transparent game icons.

<table>
<tr><th width="300">Example</th><th>Node</th></tr>
<tr>
<td width="300"><img src="docs/images/card-list.jpg" width="280" alt="A text list of nine cards next to the nine finished cards"></td>
<td><b>Bravikron Card List</b><br><code>BravikronCardList</code><br><br>Reads a text list of cards and writes one prompt and one seed per card.</td>
</tr>
<tr>
<td width="300"><img src="docs/images/card-maker.jpg" width="280" alt="Eight cards, one in every frame design"></td>
<td><b>Bravikron Card Maker</b><br><code>BravikronCardMaker</code><br><br>Draws the finished cards in eight frame designs, a card back, 3 x 3 print sheets and shine animations. Works with generated or your own pictures.</td>
</tr>
<tr>
<td width="300"><img src="docs/images/pixel-grid-cleaner.jpg" width="280" alt="An AI picture of a pixel cat and the same cat as a 32 x 32 sprite"></td>
<td><b>Bravikron Pixel Grid Cleaner</b><br><code>BravikronPixelGridCleaner</code><br><br>Turns generated pixel art into a true-size sprite, for example 32 x 32, with one colour per pixel and a transparent background.</td>
</tr>
<tr>
<td width="300"><img src="docs/images/film-finish.jpg" width="280" alt="A dog in the Retro Film look and a deer in the Instant Film look on a white card"></td>
<td><b>Bravikron Film Finish</b><br><code>BravikronFilmFinish</code><br><br>Gives any picture a Retro Film or Instant Film look, with strength, grain and a white card frame.</td>
</tr>
<tr>
<td width="300"><img src="docs/images/rpg-item-description.jpg" width="280" alt="Six game items made from descriptions"></td>
<td><b>Bravikron RPG Icons · Item Description</b><br><code>IconForgeItemPrompt</code><br><br>Combines the description of an item with a fixed style and a magenta background, so a set of icons looks the same.</td>
</tr>
<tr>
<td width="300"><img src="docs/images/rpg-png-export.jpg" width="280" alt="Eighteen icons at 32 and 64 pixels on a light and a dark background"></td>
<td><b>Bravikron RPG Icons · Padding and PNG Export</b><br><code>IconForgeReleaseExport</code><br><br>Cuts the item out of the magenta background and saves transparent PNGs from 32 to 768 px.</td>
</tr>
</table>

All six nodes run on the CPU. A model is needed only to generate the pictures. The film examples were made with our [film LoRAs](https://civitai.com/models/3082007) and this node together.

## Install

From your ComfyUI directory:

```sh
git clone --branch v2.0.2 https://github.com/Bravikron/ComfyUI-Bravikron-Nodes.git custom_nodes/ComfyUI-Bravikron-Nodes
python -m pip install -r custom_nodes/ComfyUI-Bravikron-Nodes/requirements.txt
```

Use the Python interpreter that runs ComfyUI. Restart ComfyUI and look under **image → Bravikron**.

NumPy, Pillow and SciPy already come with ComfyUI.

**OpenCV:** only Film Finish needs it. It uses the OpenCV you already have: `opencv-python`, `opencv-contrib-python` or a headless build. Many node packs install one. All of these builds write to the same folder, and adding a second one can break the first, so this package never installs OpenCV by itself.

If you have none, every other node still works, and Film Finish shows the exact command for your Python:

```sh
python -m pip install opencv-python-headless
```

Run it only if `python -m pip list` shows no package that starts with `opencv`.

**ComfyUI Manager and the ComfyUI Registry:** check the version before you install. Version 1.1.0 has only Film Finish and the two RPG icon nodes. Pixel Grid Cleaner, Card List and Card Maker are missing there. If you see no newer version than 1.1.0, install from GitHub.

If you already installed the bundled `BravikronIconForgeRelease` folder, move it outside `custom_nodes` to avoid duplicate node registrations.

## Example workflows

They are in [`workflows/`](workflows) and use only built-in ComfyUI nodes and this package.

| File | Needs |
| --- | --- |
| `Bravikron_Film_Finish.json` | No model. One picture. |
| `Bravikron_Pixel_Grid_Cleaner.json` | No model. One square picture of pixel art. |
| `Bravikron_Cards_From_Your_Own_Pictures.json` | No model. One picture per card. |
| `Bravikron_Card_Maker_Krea2_Turbo.json` | Krea 2 Turbo and, if you like, any Krea 2 LoRA. The examples use [Chibi Sticker Style](https://civitai.com/models/3090224) and [Cozy Storybook Style](https://civitai.com/models/3089350). |

The Krea 2 workflow made nine cards in 3 min 27 s on an RTX 5060 Ti 16 GB with ComfyUI 0.48.2 on Windows 11, with a peak of about 15 GB of video memory in use on the whole system. Less memory was not tested.

## Card Maker

Two nodes turn a text list into a matching set of collectible cards, a card back and print sheets.

### The list

One card per line, six fields separated by `|`:

```text
Name | Rarity | Attack | Defense | Card text | Picture prompt
Old Mossback | Common | 1 | 9 | He has been standing guard since before the castle was built. | a green turtle with a mossy shell
Queen Marigold | Legendary | 12 | 10 | When she roars, the whole forest blooms. | a lioness queen with a crown of flowers
```

- Rarity is Common, Rare, Epic or Legendary. It sets the metal, the gem and the ornaments.
- Attack and Defense are whole numbers from 0 to 999.
- Card text may be empty. The other fields may not.
- Empty lines and lines starting with `#` are ignored.
- Names and texts can use Latin and Cyrillic letters. They shrink and wrap to fit, and nothing is ever cut off. A long name gets two lines and a taller banner. Up to about 250 letters keep a readable size. Around 1000 letters still fit, but they are only about 3 points in print. The `report` names every card whose text is under 5 points.
- A bad line, or a name that is still too long, stops the run with its line number and the reason.

Three ready lists with nine cards each are in [`card_lists/`](card_lists): chibi fantasy animals, cozy storybook animals and winter holiday animals. The winter list is made for the Winter Holiday frame.

### Bravikron Card List

`BravikronCardList` reads the list and writes one prompt per card: trigger, picture prompt, style.

| Input | Notes |
| --- | --- |
| `card_list` | The list above. |
| `trigger` | Trigger word of your LoRA. Leave empty without a LoRA. |
| `style_prompt` | Added to every picture prompt so the set looks the same. |
| `seed` | Seed of the first card. Every next card uses the next number. |

Connect `prompts` to the text encoder, `seeds` to the sampler and `cards` to the Card Maker. One run makes all pictures, one at a time.

### Bravikron Card Maker

`BravikronCardMaker` draws the cards on the CPU and saves everything in a new folder inside `ComfyUI/output/`: every card, the card back and the print sheets as PNG, and the shining cards as WebP.

| Input | Values | Notes |
| --- | --- | --- |
| `images` | IMAGE | One picture per card, in the order of the list. |
| `cards` | from Card List | |
| `frame` | see Frames | Eight original designs drawn by code. |
| `crop` | center, top, bottom | Part of a tall picture to keep. Pictures are never stretched. |
| `backdrop` | auto, off | auto paints a soft background in the rarity colour when a picture has a plain white one. Only white connected to the picture edges changes. Characters without a clear outline are left alone. |
| `paper` | A4, US Letter, A4 + US Letter | See Print and bleed. |
| `bleed` | on, off | See Print and bleed. |
| `shine_card` | 0 to 999 | Number of the card that gets a looping holographic WebP, 500 x 700 px. 0 = none. |
| `filename_prefix` | text | Folder name inside the output folder. |

These inputs are optional. Without them the node works exactly as in version 1.3, so older workflows and lists need no change.

| Optional input | Values | Notes |
| --- | --- | --- |
| `legendary_shine` | off, light, medium, strong | Saves a looping holographic WebP for every Legendary card. A card chosen with `shine_card` uses the same strength, or medium when this is off. The PNG files for print have no shine. |
| `number_from` | 0 to 9999 | Number of the first card, printed at the foot of the card: 007/054. 0 = no numbers. |
| `set_size` | 0 to 9999 | Cards in the whole set, the number after the slash. 0 = the number of the last card in the list. |
| `set_name` | text | Name of the set at the foot of every card, with or without a number. |
| `back_text` | text | A few words or a link in the middle of the card back. Empty = only the ornament. |
| `back_as_qr` | text, QR code | Prints `back_text` as a QR code, up to 180 bytes. It is made on your computer, without any service. |
| `pixel_picture` | on, off | Pixel Quest only: puts the picture on the same pixel grid as the frame. |

Cards are 750 x 1050 px with rounded corners, transparent outside. Pictures of 1120 x 1008 fit the windows almost without cropping. Keep faces near the middle for the frames with a round or pointed window.

### Frames

Every frame has its own layout, picture window, card back, symbols for attack and defense, and colours for the four rarities.

| Frame | Look | Rarity is shown by |
| --- | --- | --- |
| Storybook | Carved wood, ribbon, paper and winter flowers | the metal and a large gem |
| Arcane | Midnight cloth, folded metal and glowing signs | the metal and small gems |
| Cyber Neon | Graphite plates, light tubes and a city at night | light bars and the light around the card |
| Pixel Quest | A game screen on a strict grid of 250 x 350 large pixels | stars, sky and stone |
| Gothic Horror | Pointed stone arch, bat wings, damask and coffins | burning candles |
| Ocean Depths | Porthole, corals, kelp, shells and mother-of-pearl | pearls |
| Wild Forest | Hollow of twisted branches, birch bark, ferns and mushrooms | drops of amber, antlers for Epic and Legendary |
| Winter Holiday | Snowy gingerbread house on a knitted pullover | bells |

The first card of every rarity takes 1 to 20 seconds because its frame is painted from scratch. The next cards with the same frame are quick. Very long texts on Pixel Quest use smaller pixels than the rest of the card.

### Print and bleed

Sheets hold 3 x 3 cards at 300 DPI. A finished card is 63.5 x 88.9 mm. Print at 100 percent, without *fit to page*.

| `bleed` | Sheet | Real bleed |
| --- | --- | --- |
| on | Square corners, art past the card edge, a gap between the cards and cut marks at the real edge. | 2 mm is the target, but nine cards do not leave room for it: 1.86 mm on A4, 0.76 mm on US Letter. The `report` output has the value. |
| off | Finished cards side by side with thin cut lines. | none |

The outer cards are close to the paper edge. Many home printers cannot print there, so check the preview or use a borderless setting. The sheets have not been test printed.

### Use your own pictures

No model is needed. Open `workflows/Bravikron_Cards_From_Your_Own_Pictures.json`:

1. Upload one picture in every **Picture for card** node.
2. Write one line per card, in the same order. The last field is not used, but it cannot be empty, so write any word:

   ```text
   Captain Whiskers | Epic | 7 | 6 | Rules the sofa and the seven pillows. | my cat
   ```

3. Press **Run**.

For more cards, copy a picture node, connect it to the next free input of **Pictures in order** and add a line to the list. The number of pictures and lines must match.

### Fonts

The cards use ten bundled font families, all under the SIL Open Font License 1.1. All of them have Latin and Cyrillic letters. The licence text of each one is next to it in [`fonts/`](fonts).

| Font | Used for | Licence |
| --- | --- | --- |
| Yeseva One | Storybook names, numbers | [YesevaOne-OFL.txt](fonts/YesevaOne-OFL.txt) |
| Alegreya SC | Arcane names | [AlegreyaSC-OFL.txt](fonts/AlegreyaSC-OFL.txt) |
| Alegreya Sans | Card text | [AlegreyaSans-OFL.txt](fonts/AlegreyaSans-OFL.txt) |
| Jura | Cyber Neon names | [Jura-OFL.txt](fonts/Jura-OFL.txt) |
| Oswald | Cyber Neon numbers | [Oswald-OFL.txt](fonts/Oswald-OFL.txt) |
| Rubik | Cyber Neon and Pixel Quest text, Pixel Quest names and numbers, Winter Holiday numbers | [Rubik-OFL.txt](fonts/Rubik-OFL.txt) |
| Kurale | Gothic Horror names and numbers | [Kurale-OFL.txt](fonts/Kurale-OFL.txt) |
| Philosopher | Ocean Depths names and numbers | [Philosopher-OFL.txt](fonts/Philosopher-OFL.txt) |
| Alice | Wild Forest names | [Alice-OFL.txt](fonts/Alice-OFL.txt) |
| Amatic SC | Winter Holiday names | [AmaticSC-OFL.txt](fonts/AmaticSC-OFL.txt) |

## Pixel Grid Cleaner

Image models draw pixel art as large soft squares, and the squares are sometimes shifted by half a cell. A plain resize then mixes neighbouring colours and leaves a tinted outline. This node looks for the grid first, takes the main colour of every cell, removes the flat background and gives a sprite in its real size.

Open `workflows/Bravikron_Pixel_Grid_Cleaner.json`, or connect the decoded image to `images` and save `sprite` and `enlarged` with two Save Image nodes. Both are RGBA. Runs on the CPU in about a second per image.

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

Open `workflows/Bravikron_Film_Finish.json`, or connect any image to `images`. The node runs on the CPU and gives the same result for the same input and seed.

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

## RPG icon nodes

These two nodes belong to the [Bravikron RPG Icon Generator](https://civitai.com/models/3075741) workflow.

- **Item Description** adds a fixed style and a magenta background to your description. Connect it to the text encoder.
- **Padding and PNG Export** accepts one 768 × 768 image on a uniform magenta background. It extracts the silhouette, removes magenta spill and writes true-alpha RGBA PNGs. Choose 32, 64, 128, 256, 512, the 768 master, or all sizes. Outputs go to `ComfyUI/output/IconForge/`.

## Compatibility

The original workflow was validated with ComfyUI 0.47.0, frontend 1.61.13, Python 3.12.7, NumPy 2.5.5, Pillow 13.0.0 and SciPy 1.18.1. The exporter performs background removal on the CPU using deterministic chroma keying. The separate RPG Icon Generator workflow documents its generation model and hardware requirements.

## License and links

Copyright © 2026 Bravikron Labs. All Python code except `frames.py` is under the [MIT License](LICENSE). The bundled fonts are under the SIL Open Font License 1.1.

All workflows, the card lists and the Card Maker frames (`frames.py` and the designs it draws) have their own license:

> Free to use. The cards and pictures you make are yours: use them, share them or sell them, including the frame drawn on the cards. Please do not sell the workflows, card lists or frame designs themselves, and do not put them behind a paywall. Models, LoRAs and fonts have their own licenses.

The exact list is in [LICENSE-ASSETS.md](LICENSE-ASSETS.md).

Earlier GPL-3.0 and MIT grants remain in effect for copies received under those terms. See the [v1.0.0 release](https://github.com/Bravikron/ComfyUI-Bravikron-Nodes/releases/tag/v1.0.0) for its original GPL-3.0 distribution. See [third-party notices](THIRD_PARTY_NOTICES.md).

[Bravikron Labs website](https://bravikron.com) · [Bravikron on GitHub](https://github.com/Bravikron) · [RPG Icon Generator workflow on Civitai](https://civitai.com/models/3075741/bravikron-rpg-icon-generator-true-alpha-png?modelVersionId=3505154)
