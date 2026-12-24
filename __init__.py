# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""Public controls and release exporter for the IconForge v1.0 workflow."""
from pathlib import Path
import re
from shutil import rmtree
from uuid import uuid4

import folder_paths
import numpy as np
from PIL import Image

from .matte import SIZES, resize_rgba, square_rgba

STYLE = (
    "A single original dark fantasy RPG inventory icon, premium hand-painted 3D game prop, "
    "sculptural simple chunky forms and restrained engraved detail, weathered iron and antique warm brass, "
    "three-quarter frontal view from slightly above, orthographic, directional warm light from top left, "
    "cool blue-violet shaded planes, crisp silhouette and distinct large light and shadow shapes. "
    "One complete isolated object centered with broad even empty space on all sides. "
    "Background is a perfectly flat vivid hot magenta (#ff00ff) chroma key, absolutely uniform with no floor, "
    "no cast shadow, no aura, no particles, no frame, no checkerboard, no text or markings. The prop has no magenta."
)
DEFAULT_ITEM = (
    "A wearable medieval knight helmet: a rounded hemispherical silver steel pot with a broad black horizontal "
    "eye opening, raised brow, open black underside and a pale smooth steel nasal guard. View the helmet obliquely "
    "from the front so the rounded crown, side and face opening are plainly visible. Empty helmet only, no person, "
    "crest, lettering or symbols."
)
DEFAULT_CARDS = """# Name | Rarity | Attack | Defense | Card text | Picture prompt
Bramble | Common | 3 | 6 | Guards the old oak and never forgets a friend. | a hedgehog knight with an acorn shield
Queen Marigold | Legendary | 9 | 8 | When she roars, the whole forest blooms. | a lioness queen with a crown of flowers"""
DEFAULT_CARD_STYLE = "one character, full body, centered, detailed fantasy scenery background, soft light, no text"
ALL = "All five sizes + 768 master"
EXPORT_OPTIONS = [ALL, "32", "64", "128", "256", "512", "768 master"]


class IconForgeItemPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"description": ("STRING", {"default": DEFAULT_ITEM, "multiline": True})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "compose"
    CATEGORY = "image/Bravikron"

    def compose(self, description):
        if not description.strip():
            raise ValueError("Describe one inventory item.")
        return (
            "Use the reference only for hand-painted materials, three-quarter camera and upper-left studio lighting. "
            "Replace the reference subject and geometry completely. " + STYLE + " Subject: " + description.strip(),
        )


class IconForgeReleaseExport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "icon_name": ("STRING", {"default": "helmet"}),
            "padding": ("FLOAT", {"default": .09, "min": .05, "max": .19, "step": .01}),
            "export_resolution": (EXPORT_OPTIONS,),
        }}

    RETURN_TYPES = ()
    FUNCTION = "export"
    OUTPUT_NODE = True
    CATEGORY = "image/Bravikron"

    def export(self, images, icon_name, padding, export_resolution):
        name = icon_name.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", name) or re.fullmatch(
            r"con|prn|aux|nul|com[1-9]|lpt[1-9]", name
        ):
            raise ValueError("Use lowercase letters, digits, underscores or hyphens in a portable filename.")
        if len(images) != 1 or tuple(images.shape[1:3]) != (768, 768):
            raise ValueError("The release workflow expects one 768 × 768 image per job.")
        if export_resolution not in EXPORT_OPTIONS or not .05 <= padding <= .19:
            raise ValueError("Use a supported export size and padding from 0.05 to 0.19.")
        rgb = (images[0].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
        master = square_rgba(Image.fromarray(rgb), 1 - 2 * padding)
        if export_resolution == ALL:
            sizes = (768, *SIZES)
        elif export_resolution == "768 master":
            sizes = (768,)
        else:
            sizes = (int(export_resolution),)
        output = Path(folder_paths.get_output_directory())
        parent = output / "IconForge"
        parent.mkdir(parents=True, exist_ok=True)
        run = parent / (name + "_" + uuid4().hex)
        results = []
        run.mkdir()
        try:
            for size in sizes:
                label = "masters" if size == 768 else str(size)
                target = run / label / (name + ".png")
                target.parent.mkdir()
                image = master if size == 768 else resize_rgba(master, (size, size))
                image.save(target)
                results.append(target)
        except Exception:
            rmtree(run, ignore_errors=True)
            raise
        preview = results[0]
        return {"ui": {"images": [{"filename": preview.name,
                                   "subfolder": preview.parent.relative_to(output).as_posix(),
                                   "type": "output"}]}}


class BravikronFilmFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "mode": (["Retro Film", "Instant Film"],),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "grain": ("BOOLEAN", {"default": True}),
            "frame": ("BOOLEAN", {"default": True, "tooltip": "Instant Film: square crop on a white card."}),
            "scene": (["auto", "flash", "day", "night"], {"tooltip": "Retro Film. auto = flash with depth, else day."}),
            "crop_top": ("FLOAT", {"default": .15, "min": 0.0, "max": 1.0, "step": .01,
                                   "tooltip": "Instant Film frame: square crop position on portrait images."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {"depth": ("IMAGE", {"tooltip": "Retro flash scene: depth map, near = bright."})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "finish"
    CATEGORY = "image/Bravikron"

    def finish(self, images, mode, strength, grain, frame, scene, crop_top, seed, depth=None):
        import torch
        from . import film  # needs OpenCV; imported here so the icon nodes load without it
        results = []
        for i, image in enumerate(images):
            bgr = (image.detach().cpu().numpy()[..., 2::-1].clip(0, 1) * 255 + .5).astype(np.uint8)
            rng = np.random.default_rng(seed + i)
            if mode == film.RETRO:
                near = None if depth is None else depth[min(i, len(depth) - 1)].detach().cpu().numpy()[..., 0]
                out = film.retro(bgr, rng, scene, near, strength, grain)
            else:
                out = film.instant(bgr, rng, strength, grain, frame, crop_top)
            results.append(torch.from_numpy(out[..., ::-1].astype(np.float32) / 255))
        return (torch.stack(results),)


class BravikronPixelGridCleaner:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "grid_size": ("INT", {"default": 32, "min": 8, "max": 128, "step": 1,
                                  "tooltip": "Pixels across the sprite. The image side must be a multiple of it."}),
            "colors": ("INT", {"default": 24, "min": 0, "max": 256,
                               "tooltip": "Most colours in the sprite. 0 = no limit."}),
            "remove_background": ("BOOLEAN", {"default": True,
                                              "tooltip": "Make a flat background transparent. Magenta works best."}),
            "center": ("BOOLEAN", {"default": True, "tooltip": "Off keeps the position, for animation frames."}),
            "padding": ("INT", {"default": 0, "min": 0, "max": 32,
                                "tooltip": "Empty pixels added on every side. 32 with padding 2 gives 36 x 36."}),
            "preview_scale": ("INT", {"default": 16, "min": 1, "max": 32, "tooltip": "Size of the enlarged copy."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("sprite", "enlarged", "report")
    FUNCTION = "clean"
    CATEGORY = "image/Bravikron"
    DESCRIPTION = "Turns generated pixel art into real pixels: one colour per pixel, transparent background, true size."

    def clean(self, images, grid_size, colors, remove_background, center, padding, preview_scale):
        import torch
        from . import pixel
        sprites, reports = [], []
        for image in images:
            rgb = (image.detach().cpu().numpy()[..., :3].clip(0, 1) * 255 + .5).astype(np.uint8)
            sprite, report = pixel.clean(rgb, grid_size, colors, remove_background, center, padding)
            sprites.append(sprite)
            reports.append(report)
        small = np.stack(sprites)
        large = small.repeat(preview_scale, 1).repeat(preview_scale, 2)
        small, large = (torch.from_numpy(x.astype(np.float32) / 255) for x in (small, large))
        return small, large, "\n".join(reports)


class BravikronCardList:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "card_list": ("STRING", {"default": DEFAULT_CARDS, "multiline": True,
                                     "tooltip": "One card per line: Name | Rarity | Attack | Defense | Card text | "
                                                "Picture prompt. Lines starting with # are ignored."}),
            "trigger": ("STRING", {"default": "", "tooltip": "Trigger word of your LoRA. Goes first in every prompt."}),
            "style_prompt": ("STRING", {"default": DEFAULT_CARD_STYLE, "multiline": True,
                                        "tooltip": "Added to every picture prompt so the set looks the same."}),
            "seed": ("INT", {"default": 1, "min": 0, "max": 0xffffffffffffffff,
                             "tooltip": "Seed of the first card. Every next card uses the next number."}),
        }}

    RETURN_TYPES = ("STRING", "INT", "BRAVIKRON_CARDS")
    RETURN_NAMES = ("prompts", "seeds", "cards")
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = "read"
    CATEGORY = "image/Bravikron"
    DESCRIPTION = "Reads a card list. One run makes every picture, one at a time."

    def read(self, card_list, trigger, style_prompt, seed):
        from . import cards
        data = cards.parse(card_list)
        prompts = [", ".join(p for p in (x.strip().strip(",").strip() for x in (trigger, card["picture"], style_prompt))
                             if p) for card in data]
        return prompts, [(seed + i) % 2 ** 64 for i in range(len(data))], data


class BravikronCardMaker:
    @classmethod
    def INPUT_TYPES(cls):
        from .frames import STYLES
        return {"required": {
            "images": ("IMAGE", {"tooltip": "One picture per card, in the order of the list."}),
            "cards": ("BRAVIKRON_CARDS",),
            "frame": (list(STYLES),),
            "crop": (["center", "top", "bottom"], {"tooltip": "Part of a tall picture to keep."}),
            "backdrop": (["auto", "off"], {"tooltip": "auto paints a soft background in the rarity colour when a "
                                                      "picture has a plain white one. Other pictures stay as they are."}),
            "paper": (["A4", "US Letter", "A4 + US Letter"], {"tooltip": "Print at 100 percent, without fit to page."}),
            "bleed": ("BOOLEAN", {"default": True,
                                  "tooltip": "On: square corners, art 2 mm past the card edge, gaps and cut marks. "
                                             "Off: finished cards side by side with thin cut lines."}),
            "shine_card": ("INT", {"default": 0, "min": 0, "max": 999,
                                   "tooltip": "Number of the card that gets a looping holographic WebP. 0 = none."}),
            "filename_prefix": ("STRING", {"default": "Bravikron_Cards/set"}),
        }, "optional": {  # new inputs go at the end, so workflows saved with older versions keep their values
            "legendary_shine": (["off", "light", "medium", "strong"], {
                "tooltip": "Saves a looping holographic WebP for every Legendary card. A card chosen with shine_card "
                           "uses the same strength, or medium when this is off."}),
            "number_from": ("INT", {"default": 0, "min": 0, "max": 9999,
                                    "tooltip": "Number of the first card, printed at the foot: 007/054. 0 = no numbers."}),
            "set_size": ("INT", {"default": 0, "min": 0, "max": 9999,
                                 "tooltip": "Number of cards in the whole set. 0 = the number of the last card in this "
                                            "list."}),
            "set_name": ("STRING", {"default": "", "tooltip": "Name of the set at the foot of every card. Empty = none."}),
            "back_text": ("STRING", {"default": "", "tooltip": "A few words or a link for the card back. Empty = only "
                                                               "the ornament."}),
            "back_as_qr": ("BOOLEAN", {"default": False, "label_on": "QR code", "label_off": "text",
                                       "tooltip": "Prints back_text as a QR code. Up to 180 bytes."}),
            "pixel_picture": ("BOOLEAN", {"default": True,
                                          "tooltip": "Only for Pixel Quest: puts the picture on the same pixel grid "
                                                     "as the frame."}),
        }}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("cards", "card_back", "print_sheets", "report")
    OUTPUT_IS_LIST = (False, False, True, False)
    FUNCTION = "make"
    OUTPUT_NODE = True
    CATEGORY = "image/Bravikron"
    DESCRIPTION = "Draws finished cards, the card back and 3 x 3 print sheets, and saves them at 300 DPI."

    def make(self, images, cards, frame, crop, backdrop, paper, bleed, shine_card, filename_prefix,
             legendary_shine=("off",), number_from=(0,), set_size=(0,), set_name=("",), back_text=("",),
             back_as_qr=(False,), pixel_picture=(True,)):
        import torch
        from . import cards as maker, frames
        frame, crop, backdrop, paper, bleed, shine_card, prefix = (
            x[0] for x in (frame, crop, backdrop, paper, bleed, shine_card, filename_prefix))
        legendary_shine, number_from, set_size, set_name, back_text, back_as_qr, pixel_picture = (
            x[0] for x in (legendary_shine, number_from, set_size, set_name, back_text, back_as_qr, pixel_picture))
        data, pictures = cards[0], [image for batch in images for image in batch]
        if len(pictures) != len(data):
            raise ValueError(f"Card Maker got {len(pictures)} pictures for {len(data)} cards. Connect one picture per "
                             "line of the card list.")
        if shine_card > len(data):
            raise ValueError(f"shine_card is {shine_card}, but the list has {len(data)} cards. Use 0 for no animation.")
        last = number_from + len(data) - 1
        if number_from and 0 < set_size < last:
            raise ValueError(f"set_size is {set_size}, but the last card gets number {last}. Use a larger set_size, a "
                             "smaller number_from, or 0 to count this list.")
        output = Path(folder_paths.get_output_directory()).resolve()
        base = (output / prefix.strip()).resolve()
        if output not in base.parents:
            raise ValueError("filename_prefix must be a folder name inside the ComfyUI output folder.")

        back = maker.back(frame, back_text, back_as_qr)  # first, because a text that is too long stops here
        full, painted = [], []
        for number, (card, picture) in enumerate(zip(data, pictures), 1):
            image = Image.fromarray((picture.detach().cpu().numpy()[..., :3].clip(0, 1) * 255 + .5).astype(np.uint8))
            if backdrop == "auto":
                image, changed = maker.backdrop(image, card["rarity"], frame)
                painted += [str(number)] * changed
            label = maker.label_of(number_from and number_from + number - 1, set_size or last, set_name)
            full.append(maker.draw_full(card, image, frame, crop, label, pixel_picture))
        done = [frames.cut(image, frame in frames.GRIDS) for image in full]
        papers = [name for name in maker.PAPERS if name in paper]
        pages = {f"{name.replace(' ', '_')}_{i}": page for name in papers
                 for i, page in enumerate(maker.sheets(full if bleed else done, name, bleed), 1)}

        number = 1
        while (run := base.with_name(f"{base.name}_{number:03}")).exists():
            number += 1
        run.mkdir(parents=True)
        files = {f"card_{i:02}": card for i, card in enumerate(done, 1)} | {"card_back": back}
        files |= {f"sheet_{name}": page for name, page in pages.items()}
        for name, image in files.items():
            image.save(run / f"{name}.png", dpi=(300, 300))
        shown = [f"{name}.png" for name in files]
        shining = {shine_card} - {0}
        if legendary_shine != "off":
            shining |= {i for i, card in enumerate(data, 1) if card["rarity"] == "Legendary"}
        strength = "medium" if legendary_shine == "off" else legendary_shine
        for i in sorted(shining):
            shown.append(f"shine_{i:02}.webp")
            maker.save_shine(maker.shine(done[i - 1], frame, strength=strength), run / shown[-1])

        def tensor(items):
            return torch.from_numpy(np.stack([np.asarray(x) for x in items]).astype(np.float32) / 255)
        report = [f"{len(done)} card{'s' * (len(done) > 1)}, {len(pages)} print sheet{'s' * (len(pages) > 1)}"]
        for i, card in enumerate(data, 1):
            if card["text"] and (size := maker.points(card["text"], frame)) < maker.READABLE:
                report.append(f"WARNING: the text of card {i} \"{card['name']}\" is only {size:.1f} points in print. Under "
                              f"{maker.READABLE} points is hard to read on paper. Make this text shorter.")
        if bleed:
            report += [f"{name}: bleed {maker.bleed_of(name) / 300 * 25.4:.2f} mm on every side" for name in papers]
        if painted:
            report.append(f"White background painted: card {', '.join(painted)}")
        report = "\n".join([*report, str(run)])
        folder = run.relative_to(output).as_posix()
        return {"ui": {"images": [{"filename": f, "subfolder": folder, "type": "output"} for f in shown]},
                "result": (tensor(done), tensor([back]), [tensor([p]) for p in pages.values()], report)}


NODE_CLASS_MAPPINGS = {"IconForgeItemPrompt": IconForgeItemPrompt, "IconForgeReleaseExport": IconForgeReleaseExport,
                       "BravikronFilmFinish": BravikronFilmFinish,
                       "BravikronPixelGridCleaner": BravikronPixelGridCleaner,
                       "BravikronCardList": BravikronCardList, "BravikronCardMaker": BravikronCardMaker}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IconForgeItemPrompt": "Bravikron RPG Icons · Item Description",
    "IconForgeReleaseExport": "Bravikron RPG Icons · Padding and PNG Export",
    "BravikronFilmFinish": "Bravikron Film Finish",
    "BravikronPixelGridCleaner": "Bravikron Pixel Grid Cleaner",
    "BravikronCardList": "Bravikron Card List",
    "BravikronCardMaker": "Bravikron Card Maker",
}



