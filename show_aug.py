# figure of the E2 appearance perturbations on a few training frames
# usage: python show_aug.py --data-root <part-affordance-dataset> --out aug_examples.png

import argparse
import os
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from appearance_aug import color, region, smooth
from umd_data import DEFAULT_LISTS, load_label, read_list


COLUMNS = [
    ('original', lambda img: img),
    ('color', color),
    ('color', color),
    ('region', region),
    ('smooth', smooth)
]


def crop_box(lab, h, w, margin=40):
    # crop around the labeled object so the effect is visible
    ys, xs = np.nonzero(lab)

    if len(ys) == 0:
        return 0, h, 0, w

    return (max(ys.min() - margin, 0), min(ys.max() + margin, h),
            max(xs.min() - margin, 0), min(xs.max() + margin, w))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--lists-dir', default=DEFAULT_LISTS)
    p.add_argument('--split', default='train')
    p.add_argument('--n', type=int, default=4, help='number of frames (rows)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='aug_examples.png')
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    stems = read_list(args.lists_dir, args.split)
    # spread rows over different tools
    by_tool = {}

    for s in stems:
        by_tool.setdefault(s.split('/')[1], []).append(s)

    tools = random.sample(sorted(by_tool), min(args.n, len(by_tool)))
    rows = [random.choice(by_tool[t]) for t in tools]

    fig, axes = plt.subplots(len(rows), len(COLUMNS),
                             figsize=(2.6 * len(COLUMNS), 2.2 * len(rows)), squeeze=False)

    for r, stem in enumerate(rows):
        base = os.path.join(args.data_root, stem)
        img = np.array(Image.open(base + '_rgb.jpg').convert('RGB'))
        y0, y1, x0, x1 = crop_box(load_label(base + '_label.mat'), *img.shape[:2])

        for c, (title, fn) in enumerate(COLUMNS):
            # perturb the full frame (as in training), then crop for display
            axes[r, c].imshow(fn(img)[y0:y1, x0:x1])
            axes[r, c].axis('off')

            if r == 0:
                axes[r, c].set_title(title, fontsize=10)

    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
