# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""Chroma-key matte, spill removal and premultiplied resizing for IconForge."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SIZES = (32, 64, 128, 256, 512)

def square_rgba(image, fill=0.82):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    h, w, _ = rgb.shape
    border = np.concatenate((rgb[:4].reshape(-1,3), rgb[-4:].reshape(-1,3),
                             rgb[:, :4].reshape(-1,3), rgb[:, -4:].reshape(-1,3)))
    key = np.median(border, axis=0)
    # The green deficit relative to both red and blue rejects red and blue objects.
    chroma = np.minimum(rgb[...,0], rgb[...,2]) - rgb[...,1]
    key_chroma = min(key[0], key[2]) - key[1]
    if key_chroma < 0.30 or np.mean(np.linalg.norm(border-key, axis=1) < 0.32) < 0.88:
        raise ValueError("Expected a uniform bright magenta background and clear source borders.")
    distance = np.linalg.norm(rgb-key, axis=2)
    foreground = np.maximum(1 - chroma/key_chroma, distance * .85)
    solid = foreground > .57
    labels, _ = ndi.label(solid, structure=np.ones((3,3)))
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    region = labels == counts.argmax()
    if counts.max() < h*w*.015 or counts.max() > h*w*.83:
        raise ValueError("No plausible foreground silhouette.")
    if region[0].any() or region[-1].any() or region[:,0].any() or region[:,-1].any():
        raise ValueError("Subject touches source border.")
    core = ndi.binary_erosion(region,iterations=2)
    if not core.any():
        raise ValueError("Silhouette has no interior.")
    support = ndi.binary_dilation(region,iterations=1)
    alpha = np.clip((foreground-.22)/.53,0,1)*support
    alpha[core] = 1
    alpha[alpha < .03] = 0
    # In the antialias band use nearest clean foreground colors when chroma spill is present.
    yy, xx = ndi.distance_transform_edt(~core,return_distances=False,return_indices=True)
    interior = rgb[yy,xx]
    spill = np.clip((chroma-.12)/.40,0,1)[...,None]
    edge = (~core & support)[...,None]
    rgb = np.where(edge,rgb*(1-spill)+interior*spill,rgb)
    rgba = np.rint(np.dstack((rgb,alpha))*255).astype(np.uint8)
    rgba[rgba[...,3] == 0] = 0
    art = Image.fromarray(rgba)
    crop = art.crop(art.getchannel("A").getbbox())
    canvas_size = max(h,w)
    longest = round(canvas_size*fill)
    dimensions = tuple(max(1, round(d*longest/max(crop.size))) for d in crop.size)
    crop = resize_rgba(crop,dimensions)
    canvas = Image.new("RGBA",(canvas_size,canvas_size))
    canvas.paste(crop,((canvas_size-crop.width)//2,(canvas_size-crop.height)//2))
    return canvas

def resize_rgba(image, size):
    # Pillow's RGBa mode filters premultiplied color along with alpha.
    resized = np.array(image.convert("RGBa").resize(size,Image.Resampling.LANCZOS).convert("RGBA"))
    resized[resized[...,3] <= 4] = 0
    return Image.fromarray(resized)

def save_set(image, output, name, fill=.82):
    output = Path(output)
    master = square_rgba(image,fill)
    results = []
    for label, icon in [("masters",master)] + [
        (str(size),resize_rgba(master,(size,size))) for size in SIZES
    ]:
        directory = output / label
        directory.mkdir(parents=True,exist_ok=True)
        path = directory / (name+".png")
        icon.save(path)
        results.append(path)
    return results


