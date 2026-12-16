# evaluate a trained checkpoint on val / seen_test / unseen_test
# writes results.json and results.md (per-affordance IoU, seen vs unseen, delta)
# usage: python evaluate.py --ckpt runs/unet_r50/best.pt --data-root <part-affordance-dataset>

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from appearance_aug import TEST_AUGS
from metrics import ConfusionMatrix
from models import build_model
from umd_data import AFF, DEFAULT_LISTS, UMDDataset, collate_eval


# one fixed color per class for figures (background black)
PALETTE = np.array([
    [0, 0, 0],
    [230, 25, 75],
    [60, 180, 75],
    [255, 225, 25],
    [0, 130, 200],
    [245, 130, 48],
    [145, 30, 180],
    [70, 240, 240]
], dtype=np.uint8)


@torch.no_grad()
def predict(model, x, out_size):
    # logits at input size -> upsample to label size -> class map
    logits = model(x)
    logits = F.interpolate(logits, size=out_size, mode='bilinear', align_corners=False)

    return logits.argmax(1)


@torch.no_grad()
def evaluate(model, loader, device, amp=False):
    model.eval()
    cm = ConfusionMatrix()

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)

        with torch.autocast(device.type, enabled=amp):
            pred = predict(model, x, y.shape[-2:])

        cm.update(pred, y)

    return cm


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    args = ckpt['args']
    model = build_model(args['model'], pretrained=False)
    model.load_state_dict(ckpt['model'])

    return model.to(device).eval(), args


def results_table(results):
    # markdown table: rows are affordances, columns are seen / unseen / delta
    lines = [
        '| affordance | seen IoU | unseen IoU | delta (seen - unseen) |',
        '|---|---:|---:|---:|'
    ]

    def row(name, s, u):
        lines.append(f'| {name} | {s:.4f} | {u:.4f} | {s - u:+.4f} |')

    seen = results['seen_test']
    unseen = results['unseen_test']

    for name in AFF[1:]:
        row(name, seen['per_class_iou'][name], unseen['per_class_iou'][name])

    row('**fg mIoU**', seen['fg_miou'], unseen['fg_miou'])

    return '\n'.join(lines) + '\n'


def save_examples(model, dataset, data_root, device, path, n, seed=0, test_aug=None):
    # grid of n random frames: image | ground truth | prediction
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    rng = random.Random(seed)
    idx = rng.sample(range(len(dataset)), min(n, len(dataset)))

    fig, axes = plt.subplots(len(idx), 3, figsize=(9, 2.4 * len(idx)), squeeze=False)

    for r, i in enumerate(idx):
        x, y, stem = dataset[i]
        pred = predict(model, x[None].to(device), y.shape)[0].cpu().numpy()
        img = np.array(Image.open(os.path.join(data_root, stem + '_rgb.jpg')).convert('RGB'))

        if test_aug is not None:
            img = test_aug(img)

        panels = [img, PALETTE[y.numpy()], PALETTE[pred]]
        titles = [stem.split('/')[-1], 'ground truth', 'prediction']

        for c in range(3):
            axes[r, c].imshow(panels[c])
            axes[r, c].set_title(titles[c], fontsize=8)
            axes[r, c].axis('off')

    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[k] / 255) for k in range(len(AFF))]
    fig.legend(handles, AFF, loc='lower center', ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data-root', required=True, help='extracted part-affordance-dataset folder')
    p.add_argument('--lists-dir', default=DEFAULT_LISTS)
    p.add_argument('--out', default=None, help='default: folder of the checkpoint')
    p.add_argument('--splits', nargs='+', default=['val', 'seen_test', 'unseen_test'])
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--limit', type=int, default=0, help='use only the first N frames (smoke test)')
    p.add_argument('--vis', type=int, default=6, help='example figures per split (0 = none)')
    p.add_argument('--test-aug', default=None, choices=list(TEST_AUGS),
                   help='shape-reliance diagnostic: evaluate on perturbed test images')
    p.add_argument('--tag', default='',
                   help='added to output file names, e.g. "last" for last.pt -> results_last.json')
    args = p.parse_args()

    test_aug = TEST_AUGS[args.test_aug] if args.test_aug else None
    suffix = ''.join(f'_{s}' for s in [args.tag, args.test_aug] if s)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, train_args = load_checkpoint(args.ckpt, device)
    out = args.out or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out, exist_ok=True)

    results = {}

    for split in args.splits:
        ds = UMDDataset(args.data_root, split, args.lists_dir, size=tuple(train_args['size']),
                        appearance_aug=test_aug)

        if args.limit:
            ds = Subset(ds, range(min(args.limit, len(ds))))

        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                            collate_fn=collate_eval)
        results[split] = evaluate(model, loader, device, amp=device.type == 'cuda').summary()
        print(f'{split:<12} fg mIoU {results[split]["fg_miou"]:.4f}')

        if args.vis:
            save_examples(model, ds, args.data_root, device,
                          os.path.join(out, f'examples_{split}{suffix}.png'), args.vis,
                          test_aug=test_aug)

    with open(os.path.join(out, f'results{suffix}.json'), 'w', encoding='utf-8') as f:
        json.dump({'checkpoint': os.path.abspath(args.ckpt), 'train_args': train_args,
                   'tag': args.tag, 'test_aug': args.test_aug, 'results': results}, f, indent=2)

    if 'seen_test' in results and 'unseen_test' in results:
        table = results_table(results)

        with open(os.path.join(out, f'results{suffix}.md'), 'w', encoding='utf-8') as f:
            f.write(table)

        print(table)


if __name__ == '__main__':
    main()
