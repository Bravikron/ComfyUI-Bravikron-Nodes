# Changelog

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
