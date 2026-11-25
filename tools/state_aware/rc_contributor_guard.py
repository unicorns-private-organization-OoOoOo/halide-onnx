import math

import numpy as np


def quantize_weights(weights, scale):
    error = 0.
    for w in weights:
        v = w * scale + error
        q = math.copysign(math.floor(abs(v) + .5), v)
        yield q / scale
        error = v - q


def footprint(size, vertical):
    scale = 4096 if vertical else 16384
    analysis = (np.array([-9, -27, 77, 279, 279, 77, -27, -9]) / 640 if vertical else
                np.array([-3, 0, 23, 40, 23, 0, -3, 0]) / 80)
    analysis = tuple(quantize_weights(analysis, scale))
    radius = 10
    table = np.zeros((2*radius+1, size))
    for o in range(size):
        center = (o - (.5 if vertical else 0)) / 2
        taps = np.arange(7) + math.floor(center-3) + 1
        d = taps - center
        w = np.where(abs(d) < 3, np.sinc(d)*np.sinc(d/3), 0.)
        w /= w.sum()
        taps = np.clip(taps, 0, size//2-1)
        for k in range(1, len(w)):
            if taps[k] == taps[k-1]:
                w[k] += w[k-1]
                w[k-1] = 0
        for j, weight in zip(taps, quantize_weights(w, scale)):
            if not weight:
                continue
            for k, a in enumerate(analysis):
                x = min(size-1, max(0, 2*j-3+k))
                table[radius+x-o, o] += a*weight
    if not np.allclose(table.sum(axis=0), 1, atol=1e-12, rtol=0):
        raise ValueError('composed chroma footprint lost DC gain')
    return table


def ray_scale(rgb, reconstructed, wx, wy, target):
    c, y, x = np.nonzero(reconstructed > target)
    h, w = rgb.shape[1:]
    field = np.ones((h, w), np.float32)
    if not len(c):
        return field
    # d(PQ)/d(log ray scale); common positive constants cancel when ranking contributors.
    p = (rgb.astype(np.float64)/10000)**.1593017578125
    a, b = .8359375+18.8515625*p, 1+18.6875*p
    slope = (a/b)**78.84375*p/(a*b)
    luma = np.einsum('c,cyx->yx', [.2627, .6780, .0593], slope)
    chroma = slope-luma
    best = np.zeros(len(c))
    winner = np.zeros(len(c), dtype=np.intp)
    for iy, weights_y in enumerate(wy):
        dy = iy-len(wy)//2
        yy = np.clip(y+dy, 0, h-1)
        for ix, weights_x in enumerate(wx):
            dx = ix-len(wx)//2
            xx = np.clip(x+dx, 0, w-1)
            score = weights_y[y]*weights_x[x]*chroma[c, yy, xx]
            if not dx and not dy:
                score += luma[y, x]
            take = score > best
            best[take] = score[take]
            winner[take] = (yy[take]*w+xx[take])
    selected = best > 0
    np.minimum.at(field.ravel(), winner[selected], target/reconstructed[c[selected], y[selected], x[selected]])
    return field
