# appearance perturbations for E2 (method 7c: rely less on appearance, more on shape)
# every function takes and returns a uint8 H x W x 3 RGB image and never moves pixels,
# so the segmentation mask stays valid
#
# training ops (random):
#   color  - one global color change: hue rotation, channel shuffle, grayscale, inversion,
#            or strong brightness / contrast / saturation jitter
#   region - split the image into random Voronoi regions (unrelated to the labels) and apply
#            a different random color change to each region
#   smooth - repeated bilateral filtering: removes fine texture, keeps object outlines
#
# test ops (deterministic, for the shape-reliance diagnostic): gray, invert, smooth

import random

import cv2
import numpy as np


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def hue_rotate(img, shift):
    # shift in OpenCV hue units (0-180)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0].astype(np.int32) + shift) % 180

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def grayscale(img):
    return np.repeat(_gray(img)[..., None], 3, axis=2)


def invert(img):
    return 255 - img


def jitter(img, brightness, contrast, saturation):
    x = img.astype(np.float32)
    gray = _gray(img).astype(np.float32)[..., None]

    x = gray + (x - gray) * saturation
    x = (x - x.mean()) * contrast + x.mean()
    x = x * brightness

    return np.clip(x, 0, 255).astype(np.uint8)


def color(img):
    op = random.randrange(5)

    if op == 0:
        return hue_rotate(img, random.randint(30, 150))

    if op == 1:
        perm = random.choice([(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)])

        return np.ascontiguousarray(img[..., perm])

    if op == 2:
        return grayscale(img)

    if op == 3:
        return invert(img)

    return jitter(img, random.uniform(0.6, 1.4), random.uniform(0.6, 1.4),
                  random.uniform(0.0, 2.0))


def region(img, min_regions=4, max_regions=12):
    h, w = img.shape[:2]
    k = random.randint(min_regions, max_regions)

    # Voronoi partition on a 4x coarser grid, then nearest-neighbor upsampling;
    # the regions ignore the labels, so region borders are not affordance borders
    gh, gw = h // 4, w // 4
    seeds = np.stack([np.random.uniform(0, gh, k), np.random.uniform(0, gw, k)], 1)
    yy, xx = np.mgrid[0:gh, 0:gw]
    d = (yy[..., None] - seeds[:, 0]) ** 2 + (xx[..., None] - seeds[:, 1]) ** 2
    cells = cv2.resize(d.argmin(-1).astype(np.uint8), (w, h),
                       interpolation=cv2.INTER_NEAREST)

    out = img.copy()

    for c in range(k):
        mask = cells == c
        ys, xs = np.nonzero(mask)

        if len(ys) == 0:
            continue

        # recolor only the bounding box of the region, then copy the region's pixels
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        box = color(np.ascontiguousarray(img[y0:y1, x0:x1]))
        m = mask[y0:y1, x0:x1]
        out[y0:y1, x0:x1][m] = box[m]

    return out


def smooth(img, passes=2):
    for _ in range(passes):
        img = cv2.bilateralFilter(img, 7, 60, 60)

    return img


TRAIN_OPS = {
    'color': [color],
    'all': [color, region, smooth]
}

TEST_AUGS = {
    'gray': grayscale,
    'invert': invert,
    'smooth': smooth
}


class AppearanceAug:
    # with probability p, apply one op chosen uniformly from the preset

    def __init__(self, name, p=0.8):
        if name not in TRAIN_OPS:
            raise ValueError(f'unknown appearance aug {name}; choose from {list(TRAIN_OPS)}')

        self.ops = TRAIN_OPS[name]
        self.p = p

    def __call__(self, img):
        if random.random() >= self.p:
            return img

        return random.choice(self.ops)(img)
