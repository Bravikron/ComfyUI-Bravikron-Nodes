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


NODE_CLASS_MAPPINGS = {"IconForgeItemPrompt": IconForgeItemPrompt, "IconForgeReleaseExport": IconForgeReleaseExport,
                       "BravikronFilmFinish": BravikronFilmFinish,
                       "BravikronPixelGridCleaner": BravikronPixelGridCleaner}
NODE_DISPLAY_NAME_MAPPINGS = {
    "IconForgeItemPrompt": "Bravikron RPG Icons · Item Description",
    "IconForgeReleaseExport": "Bravikron RPG Icons · Padding and PNG Export",
    "BravikronFilmFinish": "Bravikron Film Finish",
    "BravikronPixelGridCleaner": "Bravikron Pixel Grid Cleaner",
}



