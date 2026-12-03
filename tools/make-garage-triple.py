#!/usr/bin/env python3
"""Make the triple garage's overlays for the card's `garage: triple` from the card's own photos.

As make-garage.py's double garage, with a third bay to the left of the second: the existing bay moved two bays along the
front in perspective (the transform applied twice), with the second bay's left wall as the wall between the two. The main
roof is lengthened over both new bays, and the solar panels extended by seven columns. Nothing is generated: every pixel
comes from the card's photos, so day and night match.

    python3 tools/make-garage-triple.py garage/triple

writes garage/triple-day.avif and garage/triple-night.avif (the changed area only, transparent elsewhere) and
garage/triple-preview.png (the garage with a car in each bay), and prints the constants the card needs.
"""

import argparse
import importlib.util
import pathlib

import numpy as np
from PIL import Image, ImageFilter

spec = importlib.util.spec_from_file_location('garage', pathlib.Path(__file__).with_name('make-garage.py'))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
embed = g.embed
ROWS, WIDTH = g.ROWS, embed.WIDTH

# The roof's left edge moves over the third bay's left wall: u of the existing left wall's top less the third's.
SHIFT, ADDED = 295, 7
# The wall corner the copies of the bay start at when another bay stands left of them: no trees come along.
INNER = 429


def apply(matrix, x, y):
    q = matrix @ np.array([x, y, 1.0])
    return q[0] / q[2], q[1] / q[2]


def layer(src, matrix, copy, soft_left):
    """The bay in [copy] moved by [matrix], with soft edges into the sky above and the paving below (and the trees on the
    left when [soft_left])."""
    a = np.asarray(src).copy()
    x0, y0, x1, y1 = copy
    a[..., 3] = 0
    a[y0:y1, x0:x1, 3] = 255
    out = np.asarray(g.warp(Image.fromarray(a), matrix)).astype(np.float32)
    ys, xs = np.mgrid[0:ROWS, 0:WIDTH]
    alpha = out[..., 3] / 255
    inside = alpha > 0.5
    left = np.where(inside.any(1), inside.argmax(1), WIDTH)[:, None]
    top = np.where(inside.any(0), inside.argmax(0), ROWS)[None, :]
    bottom = np.where(inside.any(0), ROWS - inside[::-1].argmax(0), 0)[None, :]
    m = alpha * np.clip((ys - top + 1) / 3, 0, 1)
    if soft_left:
        m *= np.clip((xs - left + 1) / 20, 0, 1)
    m *= 1 - (ys >= g.PAVING) * np.clip((ys - g.PAVING) / np.maximum(bottom - g.PAVING, 1), 0, 1)
    m *= 1 - (ys >= g.PAVING) * np.clip((xs - (g.TL[0] - 40)) / 40, 0, 1)
    out[..., 3] = m * 255
    return Image.fromarray(out.astype(np.uint8))


def fix_curb(out, matrix, x_from, x_to):
    """Dark nicks where two aprons' curbs meet, filled from the curb 12 units further left, along its line (the curb's
    line moved by [matrix])."""
    d = np.asarray(out).copy()
    lum = d[..., :3].mean(2)
    def curb(x):
        sx, _ = apply(np.linalg.inv(matrix), x, 300)
        return apply(matrix, sx, g.curb_y(sx))[1]
    for x in range(x_from, x_to):
        c = round(curb(x))
        ref = np.median([lum[round(curb(x - k)) + dy, x - k] for k in range(12, 20) for dy in (-1, 0, 1)])
        for y in range(c - 2, c + 3):
            if lum[y, x] < ref - 35:
                d[y, x] = d[y + round(curb(x - 12)) - c, x - 12]
    return Image.fromarray(d)


def bays(src, time, matrix):
    """The photo with the second and third bays added."""
    a = np.asarray(src).copy()
    # The leaves and planting bed at the pillar's base: covered with the floor beside them (as make-garage.py).
    f = a[..., :3].astype(np.float32)
    for x in range(588, 617):
        rows = slice(max(round(g.floor_y(x)) + 4, 318), 387)
        offset = f[rows, 584:588].mean(1) - f[rows, 560:564].mean(1)
        w = min(1, (x - 587) / 6)
        f[rows, x] = (1 - w) * f[rows, x] + w * (f[rows, x - 28] + offset)
    a[..., :3] = np.clip(f, 0, 255).astype(np.uint8)
    cleaned = Image.fromarray(a)
    twice = matrix @ matrix
    x0, y0, x1, y1 = g.COPY
    out = src.copy()
    # Farthest first: the third bay (with the trees beside it), then the second (from its left wall on), then the
    # existing left wall in front of the second bay's floor.
    out.alpha_composite(layer(cleaned, twice, g.COPY, True))
    out = fix_curb(out, twice, round(apply(twice, 400, 0)[0]) - 5, round(apply(twice, 440, 0)[0]) + 5)
    out.alpha_composite(layer(cleaned, matrix, (INNER, y0, x1, y1), False))
    out = fix_curb(out, matrix, round(apply(matrix, 400, 0)[0]) - 5, round(apply(matrix, 440, 0)[0]) + 5)
    out = fix_curb(out, np.eye(3), 400, 440)
    out.alpha_composite(src.crop(g.WALL), g.WALL[:2])
    if time == 'night':
        # The downpipes glowed from the uplit tree behind them, which is gone between the bays: the existing one, and
        # the second bay's copy of it (now in front of the third bay).
        d = np.asarray(out).astype(np.float32)
        for m in (np.eye(3), matrix):
            p0 = round(apply(m, g.PIPE[0], 300)[0])
            p1 = max(p0 + 2, round(apply(m, g.PIPE[1], 300)[0]))
            top = round(apply(m, g.WALL[0], g.WALL[1])[1])
            bottom = round(apply(m, g.WALL[0], g.WALL[3])[1])
            rows = slice(top, bottom)
            level = d[rows, p1:p1 + 4, :3].mean((1, 2))[:, None, None] / np.maximum(d[rows, p0:p1, :3].mean(2, keepdims=True), 1)
            d[rows, p0:p1, :3] *= np.clip(level, 0.15, 1) * 0.6
        out = Image.fromarray(np.clip(d, 0, 255).astype(np.uint8))
    return out


def roof(image, src, day, time, matrix):
    """The main roof lengthened over both new bays, its panels extended (make-garage.py's roof with a longer SHIFT)."""
    saved = g.SHIFT, g.ADDED
    g.SHIFT, g.ADDED = SHIFT, ADDED
    try:
        return g.roof(image, src, day, time, matrix)
    finally:
        g.SHIFT, g.ADDED = saved


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out', help='output path without the -day.avif / -night.avif suffix')
    parser.add_argument('--cars', nargs=3, metavar=('RIGHT', 'MIDDLE', 'LEFT'),
                        default=('byd-atto3-orange', 'model-y-glacier-blue', 'polestar-2-storm'), help='the cars in the preview, from cars/')
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    matrix = g.transform()
    twice = matrix @ matrix
    fit1, error1 = g.affine(matrix)
    fit2, error2 = g.affine(twice)
    day = g.source('day')
    results = {}
    for time in ('day', 'night'):
        src = day if time == 'day' else g.source('night')
        results[time] = (src, roof(bays(src, time, matrix), src, day, time, matrix))
    masks = {}
    for time, (src, image) in results.items():
        diff = np.abs(np.asarray(image, np.int16) - np.asarray(src.convert('RGB'), np.int16)).max(2) > g.DIFF
        masks[time] = Image.fromarray(diff.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
    boxes = [mask.getbbox() for mask in masks.values()]
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    previews = []
    for time, (src, image) in results.items():
        overlay = image.convert('RGBA')
        overlay.putalpha(masks[time])
        overlay.crop(box).save(out.with_name(f'{out.name}-{time}.avif'), 'AVIF', quality=embed.OVERLAY_QUALITY, speed=embed.SPEED)
        preview = src.copy()
        preview.alpha_composite(overlay.crop(box), box[:2])
        right, middle, left = (Image.open(embed.ROOT / 'cars' / f'{car}-{time}.avif').convert('RGBA') for car in args.cars)
        for car, m in ((left, twice), (middle, matrix)):
            c = Image.new('RGBA', preview.size)
            c.alpha_composite(car, g.CAR)
            preview.alpha_composite(g.warp(c, m))
        preview.alpha_composite(right, g.CAR)
        previews.append(preview.convert('RGB').crop((max(0, box[0] - 40), box[1], box[2] + 120, box[3])))
    sheet = Image.new('RGB', (previews[0].width, previews[0].height * 2 + 10), 'white')
    for i, preview in enumerate(previews):
        sheet.paste(preview, (0, i * (preview.height + 10)))
    sheet.save(out.with_name(f'{out.name}-preview.png'))
    print(f'wrote {out.name}-day.avif, {out.name}-night.avif and {out.name}-preview.png in {out.parent}')
    s = embed.EXTRA_TOP
    def svg(fit):
        (a, c, e), (b, d, f) = fit
        return f'[{a:.5f}, {b:.5f}, {c:.5f}, {d:.5f}, {e - c * s:.3f}, {f + s * (1 - d):.3f}]'
    print(f'card: TRIPLE_GARAGE = {{ at: [{box[0]}, {box[1] + s}], size: [{box[2] - box[0]}, {box[3] - box[1]}], '
          f'car: {svg(fit1)}, car3: {svg(fit2)} }}')
    print(f'the cars\' affine transforms are off their perspective by at most {error1:.2f} and {error2:.2f} units')


if __name__ == '__main__':
    main()
