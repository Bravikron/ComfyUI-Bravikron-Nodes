# Changelog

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
