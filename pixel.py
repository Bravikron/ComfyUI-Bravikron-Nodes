# SPDX-FileCopyrightText: 2026 Bravikron Labs
# SPDX-License-Identifier: MIT

"""Turn generated "pixel art" into true pixels: grid search, one colour per cell, flat background removal."""
import numpy as np

MIXED = 60  # RGB distance (sum of channels) at which a pixel disagrees with its cell colour


def _background(image, band):
    """Most common colour of the image border and the share of the border it covers."""
    edge = np.concatenate((image[:band].reshape(-1, 3), image[-band:].reshape(-1, 3),
                           image[:, :band].reshape(-1, 3), image[:, -band:].reshape(-1, 3)))
    _, index, counts = np.unique(edge // 32, axis=0, return_inverse=True, return_counts=True)
    colour = np.median(edge[index.ravel() == counts.argmax()], axis=0)
    return colour, float((np.abs(edge - colour).sum(1) < 90).mean())


def _cells(image, cell, dx, dy, fill):
    """Cut the image into cells after moving the grid by (dx, dy). Returns rows, columns, pixels, RGB."""
    h, w = image.shape[:2]
    left, top = (cell - dx) % cell, (cell - dy) % cell
    rows, cols = -(-(h + top) // cell), -(-(w + left) // cell)
    canvas = np.empty((rows * cell, cols * cell, 3), dtype=np.int32)
    canvas[:] = np.rint(fill).astype(np.int32)
    canvas[top:top + h, left:left + w] = image
    return canvas.reshape(rows, cell, cols, cell, 3).swapaxes(1, 2)


def _inner(cells):
    trim = cells.shape[2] // 8  # ignore soft cell borders
    end = cells.shape[2] - trim
    return cells[:, :, trim:end, trim:end].reshape(cells.shape[0], cells.shape[1], -1, 3)


def _mixed(cells):
    inner = _inner(cells)
    middle = np.median(inner, axis=2, keepdims=True)
    return int(((np.abs(inner - middle).sum(3) > MIXED).mean(2) > .15).sum())


def find_grid(image, cell, fill):
    """Best grid offset. Returns dx, dy and the number of cells that hold more than one colour."""
    steps = sorted({0, cell // 4, cell // 2, cell * 3 // 4})
    score = {(x, y): _mixed(_cells(image, cell, x, y, fill)) for y in steps for x in steps}
    best = min(score, key=score.get)
    if score[best] > score[0, 0] * .9:  # keep the plain grid unless another one is clearly better
        best = (0, 0)
    return (*best, score[best])


def _colours(cells, background):
    """Dominant colour of every cell. Near ties go to the drawing, then to the outline, then to the background."""
    inner = _inner(cells)
    out = np.empty((*inner.shape[:2], 3))
    for y, row in enumerate(inner):
        for x, pixels in enumerate(row):
            _, index, counts = np.unique(pixels // 24, axis=0, return_inverse=True, return_counts=True)
            index = index.ravel()
            best, best_score = pixels[0], -1
            for group in counts.argsort()[::-1][:4]:
                colour = np.median(pixels[index == group], axis=0)
                near = (np.abs(pixels - colour).sum(1) < MIXED).sum()
                weight = 1.
                if background is not None and np.abs(colour - background).sum() < 110:
                    weight = .9
                elif colour.sum() > 120:
                    weight = 1.15
                if near * weight > best_score:
                    best, best_score = colour, near * weight
            out[y, x] = best
    return out


def _reach(mask):
    """Cells of the mask that are connected to the border."""
    seen = np.zeros_like(mask)
    seen[0], seen[-1], seen[:, 0], seen[:, -1] = mask[0], mask[-1], mask[:, 0], mask[:, -1]
    while True:
        grown = seen.copy()
        grown[1:] |= seen[:-1]
        grown[:-1] |= seen[1:]
        grown[:, 1:] |= seen[:, :-1]
        grown[:, :-1] |= seen[:, 1:]
        grown &= mask
        if (grown == seen).all():
            return seen
        seen = grown


def _beside(mask):
    """Cells that touch the mask, corners included."""
    pad = np.pad(mask, 1)
    h, w = mask.shape
    return np.any([pad[y:y + h, x:x + w] for y in range(3) for x in range(3)], axis=0)


def _cut(grid, background):
    """Solid cells, and the grid with background tint removed from the outline."""
    distance = np.abs(grid - background).sum(2)
    empty = _reach(distance < 110) | (distance < 60)
    # A cell on the edge that is a darker shade of the background is outline mixed with background.
    shade = (grid @ background) / max(background @ background, 1.)
    off = np.abs(grid - shade[..., None] * background).sum(2)
    grid = grid.copy()
    if background.max() - background.min() > 80:  # grey backgrounds look like grey outlines, leave those alone
        tint = (off < 40) & (shade > .12)
        for _ in range(3):
            edge = tint & ~empty & _beside(empty)
            empty |= edge & (shade > .6)
            grid[edge & ~empty] = 0
    return ~empty, grid


def reduce_colours(grid, solid, limit):
    """Merge the closest colours, weighted by use, until at most `limit` remain."""
    pixels = np.rint(grid[solid]).astype(np.int64)
    if not limit or not len(pixels):
        return grid
    key = pixels if len(np.unique(pixels, axis=0)) <= 700 else pixels // 12
    _, index, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    index, weight = index.ravel(), counts.astype(float)
    colours = np.stack([np.bincount(index, pixels[:, c], len(weight)) for c in range(3)], 1) / weight[:, None]
    target = np.arange(len(weight))

    def cost(i):
        d = ((colours - colours[i]) ** 2).sum(1) * weight * weight[i] / (weight + weight[i])
        d[i] = np.inf
        d[weight == 0] = np.inf
        return d

    with np.errstate(invalid="ignore", divide="ignore"):
        table = np.stack([cost(i) for i in range(len(weight))])
        for _ in range(len(weight) - limit):
            i, j = np.unravel_index(table.argmin(), table.shape)
            total = weight[i] + weight[j]
            colours[i] = (colours[i] * weight[i] + colours[j] * weight[j]) / total
            weight[i], weight[j] = total, 0
            target[target == j] = i
            table[j] = table[:, j] = np.inf
            table[i] = table[:, i] = cost(i)
    out = grid.copy()
    out[solid] = colours[target[index]]
    return out


def clean(rgb, grid_size, colours, remove_background, center, padding):
    """RGB uint8 image -> RGBA uint8 sprite of grid_size + 2 * padding pixels, and a short report."""
    h, w = rgb.shape[:2]
    if h != w or w % grid_size or w // grid_size < 8:
        raise ValueError(f"Pixel Grid Cleaner needs a square image whose side is a multiple of grid_size, at least "
                         f"8 pixels per cell. Got {w} x {h} with grid_size {grid_size}. For 32 use 1024 x 1024.")
    image, cell = rgb.astype(np.int32), w // grid_size
    background, share = _background(image, max(2, cell // 4))
    flat = share >= .35
    dx, dy, mixed = find_grid(image, cell, background)
    cells = _cells(image, cell, dx, dy, background)
    grid = _colours(cells, background if flat else None)
    notes = [f"grid offset {dx},{dy} px", f"{mixed} unclear cells"]
    solid = np.ones(grid.shape[:2], bool)
    if remove_background and flat:
        solid, grid = _cut(grid, background)
    elif remove_background:
        notes.append("background is not flat, kept")
    grid = reduce_colours(grid, solid, colours)

    art = np.dstack((np.rint(grid), solid * 255)).clip(0, 255).astype(np.uint8)
    art[~solid] = 0
    if not solid.any():
        raise ValueError("Pixel Grid Cleaner found only background in the image.")
    out = np.zeros((grid_size + 2 * padding,) * 2 + (4,), np.uint8)
    ys, xs = np.where(solid)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # With a moved grid the first row or column of cells starts outside the image.
    place = []
    for start, stop, offset in ((y0, y1, dy), (x0, x1, dx)):
        size = stop - start
        if size > grid_size + 2 * padding:
            notes.append("sprite is one pixel wider than the canvas and was trimmed")
            start += (size - grid_size - 2 * padding) // 2
            stop = start + grid_size + 2 * padding
            size = stop - start
        room = grid_size + 2 * padding - size
        spot = room // 2 if center else min(max(start + padding - (offset > 0), 0), room)
        place.append((start, stop, spot))
    (a, b, top), (c, d, left) = place
    out[top:top + b - a, left:left + d - c] = art[a:b, c:d]
    used = len(np.unique(out[out[..., 3] > 0][:, :3], axis=0))
    return out, ", ".join([f"{x1 - x0} x {y1 - y0} px sprite", f"{used} colours", *notes])
