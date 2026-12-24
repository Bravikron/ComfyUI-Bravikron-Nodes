# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""Deterministic CPU film looks: Retro Film (direct flash, warm cast, halation, grain) and
Instant Film (faded colour, lifted blacks, soft focus, white card). Images are BGR float arrays inside."""
import numpy as np

from .cv import cv2

RETRO, INSTANT = "Retro Film", "Instant Film"
SCENES = ["auto", "flash", "day", "night"]

NIGHT = dict(flash_center=(0.50, 0.44), flash_gain=1.34, flash_edge=0.46, flash_radius=0.70, bg_black=0.02,
             highlight_knee=0.70, highlight_boost=1.30,
             warm_rgb=(1.06, 1.00, 0.89), shadow_green=0.050, highlight_red=0.035,
             halation_thresh=0.78, halation_sigma=0.012, halation_strength=0.38, halation_rgb=(1.0, 0.42, 0.20),
             grain_sigma=0.042, grain_size=1.4, grain_chroma=0.3, vignette=0.22, softness=0.6)
FLASH = dict(NIGHT, grain_sigma=0.024, grain_size=1.0, grain_chroma=0.18,
             bg_gain=0.30, fg_gain=1.19, near_lo=20, near_hi=80, near_power=1.6, flat_gamma=0.22,
             edge_fall=0.14, vignette=0.14)
DAY = dict(NIGHT, grain_sigma=0.022, grain_size=1.0, grain_chroma=0.18,
           highlight_boost=1.08, halation_strength=0.22, vignette=0.10, shadow_green=0.040)
CARD = dict(size=1024, saturation=0.68, black_lift=0.14, white_point=0.95, contrast=0.90,
            soft_sigma=1.6, soft_mix=0.65, warm_high=(0.07, 0.035, -0.06), cool_shadow=(-0.015, 0.012, 0.02),
            vignette=0.12, grain_sigma=0.018, side=0.065, bottom=0.230, card_rgb=(242, 238, 227), paper_sigma=0.022)


def _luma(x):
    return (0.114 * x[..., 0] + 0.587 * x[..., 1] + 0.299 * x[..., 2])[..., None]


def _radius(h, w, cx=0.5, cy=0.5):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt(((x - cx * w) / (w / 2)) ** 2 + ((y - cy * h) / (h / 2)) ** 2)[..., None]


def _noise(rng, h, w, size):
    n = rng.standard_normal((max(1, int(h / size)), max(1, int(w / size)))).astype(np.float32)
    return cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]


def _to_uint8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def retro(img, rng, scene="auto", depth=None, strength=1.0, grain=True):
    """img: BGR uint8. depth: HxW float 0..1, near = bright (only used by the flash scene)."""
    if scene == "auto":
        scene = "day" if depth is None else "flash"
    p = {"night": NIGHT, "day": DAY, "flash": FLASH}[scene]
    source = img.astype(np.float32) / 255
    h, w = source.shape[:2]
    x = cv2.GaussianBlur(source, (0, 0), p["softness"])
    if scene == "night":
        fall = np.exp(-(_radius(h, w, *p["flash_center"]) / p["flash_radius"]) ** 2.6)
        x = x * (p["flash_edge"] + (p["flash_gain"] - p["flash_edge"]) * fall)
        x = np.clip((x - p["bg_black"]) / (1 - p["bg_black"]), 0, None)
    elif scene == "flash":
        if depth is None:
            raise ValueError("The flash scene needs a depth map (near = bright). Connect depth or pick day/night.")
        d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        lo, hi = np.percentile(d, (p["near_lo"], p["near_hi"]))
        near = np.clip((d - lo) / max(hi - lo, 1e-3), 0, 1)
        near = cv2.GaussianBlur(near, (0, 0), 1.5)[..., None]
        x = np.clip(x, 0, 1) ** (1 - p["flat_gamma"] * near)
        x = x * (p["bg_gain"] + (p["fg_gain"] - p["bg_gain"]) * near ** p["near_power"])
        x = x * (1 - p["edge_fall"] * np.clip(_radius(h, w, *p["flash_center"]) - 0.45, 0, 1))
    k = p["highlight_knee"]
    x = np.clip(np.where(x > k, k + (x - k) * p["highlight_boost"], x), 0, 1)
    r, g, b = p["warm_rgb"]
    x = x * np.array([b, g, r], np.float32)
    l = np.clip(_luma(x), 0, 1)
    x = x + (1 - l) ** 3 * np.array([0.0, p["shadow_green"], -0.008], np.float32)
    x = x + l ** 2 * np.array([-0.012, 0.0, p["highlight_red"]], np.float32)
    mask = np.clip((_luma(np.clip(x, 0, 1)) - p["halation_thresh"]) / (1 - p["halation_thresh"]), 0, 1)
    glow = cv2.GaussianBlur(mask, (0, 0), p["halation_sigma"] * max(h, w))[..., None]
    hr, hg, hb = p["halation_rgb"]
    x = 1 - (1 - np.clip(x, 0, 1)) * (1 - p["halation_strength"] * glow * np.array([hb, hg, hr], np.float32))
    x = x * (1 - p["vignette"] * np.clip(_radius(h, w) - 0.55, 0, 1))
    if grain:
        l = np.clip(_luma(x), 0, 1)
        amp = p["grain_sigma"] * (0.45 + 1.1 * np.sqrt(l * (1 - l)))
        chroma = np.stack([_noise(rng, h, w, p["grain_size"])[..., 0] for _ in range(3)], -1)
        x = x + amp * (0.8 * _noise(rng, h, w, p["grain_size"]) + p["grain_chroma"] * chroma)
    x = np.clip(x, 0, 1)
    return _to_uint8(source + (x - source) * strength)


def instant(img, rng, strength=1.0, grain=True, frame=True, crop_top=0.15):
    """With frame: square crop (crop_top places it on portrait images) on a white card.
    Without frame: the same look on the whole image at its own size."""
    p = CARD
    h, w = img.shape[:2]
    if frame:
        s, S = min(h, w), p["size"]
        x0 = (w - s) // 2
        y0 = int(round((h - s) * crop_top))
        source = cv2.resize(img[y0:y0 + s, x0:x0 + s], (S, S), interpolation=cv2.INTER_LANCZOS4)
    else:
        source = img
    source = np.clip(source.astype(np.float32) / 255, 0, 1)
    ph, pw = source.shape[:2]
    x = source * (1 - p["soft_mix"]) + cv2.GaussianBlur(source, (0, 0), p["soft_sigma"]) * p["soft_mix"]
    x = _luma(x) + (x - _luma(x)) * p["saturation"]
    x = 0.5 + (x - 0.5) * p["contrast"]
    x = p["black_lift"] + np.clip(x, 0, 1) * (p["white_point"] - p["black_lift"])
    l = _luma(x)
    wr, wg, wb = p["warm_high"]
    cr, cg, cb = p["cool_shadow"]
    x = x + l ** 2 * np.array([wb, wg, wr], np.float32) + (1 - l) ** 2 * np.array([cb, cg, cr], np.float32)
    x = x * (1 - p["vignette"] * np.clip(_radius(ph, pw) - 0.6, 0, 1))
    if grain:
        x = x + p["grain_sigma"] * _noise(rng, ph, pw, 1.3)
    x = source + (x - source) * strength
    if not frame:
        return _to_uint8(x)
    side, bottom = int(S * p["side"]), int(S * p["bottom"])
    H, W = S + side + bottom, S + 2 * side
    paper = p["paper_sigma"] * (0.55 * _noise(rng, H, W, 1) + 0.45 * _noise(rng, H, W, 3)) + 0.008 * _noise(rng, H, W, 48)
    card = np.array(p["card_rgb"][::-1], np.float32) / 255 + paper
    ramp = np.minimum(np.arange(S), np.arange(S)[::-1]).astype(np.float32)
    dist = np.minimum(ramp[None, :], ramp[:, None])
    edge = (1 - 0.045 * np.exp(-(dist / 7.0) ** 2))[..., None].astype(np.float32)
    card[side:side + S, side:side + S] = x * edge + 0.35 * paper[side:side + S, side:side + S]
    return _to_uint8(card)
