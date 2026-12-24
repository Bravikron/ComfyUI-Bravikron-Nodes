# Changelog

## 2.0.2

- The package no longer installs `opencv-python-headless`. All OpenCV builds write to the same folder, so adding it next to `opencv-python` or `opencv-contrib-python` could break the OpenCV that other nodes use. Film Finish now uses the build you already have. If there is none, it says which command to run.
- The nodes, workflows, fonts and card lists are unchanged.

## 2.0.1

- Two small example workflows that need no model: `Bravikron_Film_Finish.json` and `Bravikron_Pixel_Grid_Cleaner.json`.
- New README opening with a picture for every node, and Install near the top.
- The README now names every node that is missing from version 1.1.0 in the ComfyUI Registry: Pixel Grid Cleaner, Card List and Card Maker.
- Icon, banner and a description of all six nodes for the ComfyUI Registry.
- The two new workflows are under the same terms as the Card Maker workflows: free to use, please do not sell them or put them behind a paywall. [LICENSE-ASSETS.md](LICENSE-ASSETS.md) lists them and now speaks about cards and pictures: both are yours to use, share or sell.
- The nodes, fonts, card lists and Card Maker workflows are unchanged.

## 2.0.0

- Six new original frames for the Card Maker, next to Storybook and Arcane: Cyber Neon, Pixel Quest, Gothic Horror, Ocean Depths, Wild Forest and Winter Holiday. Each has four rarities, its own layout, picture window, card back, symbols and colours. They are under the same terms as the first two frames, see [LICENSE-ASSETS.md](LICENSE-ASSETS.md).
- `legendary_shine`: a light, medium or strong looping shine for every Legendary card.
- `number_from`, `set_size` and `set_name`: a small line at the foot of the card, for example 007/054 · Whispering Wood.
- `back_text` and `back_as_qr`: a few words or a QR code on the card back.
- `pixel_picture`: Pixel Quest puts the picture on the same pixel grid as the frame.
- Long card texts get smaller letters and closer lines before they are refused. Every text that fits Storybook and Arcane fits the new frames too.
- The report warns about every card whose text is smaller than 5 points in print, with the name of the card.
- New card list `winter_holiday_animals.txt` with nine heroes for the Winter Holiday frame.
- Both workflows have the new settings, a description of the eight frames and a note about every new setting.
- All new inputs are optional and come after the old ones. Workflows and card lists from 1.3 work without changes, and Storybook and Arcane cards look the same as before.
- Seven more bundled font families under the SIL Open Font License 1.1. No new dependencies. The other nodes are unchanged.

## 1.3.2

- Clearer license for the Card Maker workflows, card lists and frames (`frames.py` and the designs it draws). It replaces the terms published with 1.3.1: "Free to use. The cards you make are yours: print them, share them or sell them, including the frame drawn on them. Please do not sell the workflows, card lists or frame designs themselves, and do not put them behind a paywall. Models, LoRAs and fonts have their own licenses."
- See [LICENSE-ASSETS.md](LICENSE-ASSETS.md) for the exact list. All Python code except `frames.py` stays under the MIT License.
- The nodes, workflows and card lists work exactly as in 1.3.0.

## 1.3.1

- New license for the Card Maker workflows, card lists and frames (`frames.py` and the designs it draws): "Free for personal use. Not for sale, and not to be put behind a paywall." See [LICENSE-ASSETS.md](LICENSE-ASSETS.md) for the exact list.
- Cards you make with this are free to use, print and share for personal, non-commercial purposes. Please do not sell them.
- All Python code except `frames.py` stays under the MIT License, and the fonts stay under the SIL Open Font License 1.1.
- The nodes, workflows and card lists work exactly as in 1.3.0.

## 1.3.0

- New nodes **Bravikron Card List** (`BravikronCardList`) and **Bravikron Card Maker** (`BravikronCardMaker`): a text list becomes a set of collectible cards with a card back, print sheets for A4 and US Letter with bleed and cut marks, and a looping shine animation.
- Two original frames, Storybook and Arcane, each with four rarities.
- Two workflows: Krea 2 Turbo with any LoRA, and cards from your own pictures without a model. Two ready card lists.
- Three bundled fonts under the SIL Open Font License 1.1.
- No new dependencies. The other nodes are unchanged.

## 1.2.0

- New node **Bravikron Pixel Grid Cleaner** (`BravikronPixelGridCleaner`): turns generated pixel art into true-size sprites with a transparent background. Finds a shifted grid, takes one colour per cell and limits the palette.
- No new dependencies. The other nodes are unchanged.

## 1.1.0

- New node **Bravikron Film Finish** (`BravikronFilmFinish`): deterministic Retro Film and Instant Film looks on the CPU, with strength, grain, frame and scene controls and an optional depth input.
- New dependency: `opencv-python-headless`. It is imported only when Film Finish runs.
- The RPG icon nodes are unchanged.

## 1.0.1

- Synchronize the original Bravikron node source with the MIT-licensed Civitai distribution. Earlier GPL-3.0 and MIT grants remain in effect for copies received under those terms.
- Runtime code and workflow interfaces are unchanged.

## 1.0.0

- Initial standalone release of the item description and true-alpha PNG export nodes.
- Preserves the registered IDs and input schemas used by Bravikron RPG Icon Generator v1.0.
