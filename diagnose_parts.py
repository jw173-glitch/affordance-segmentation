# part-context diagnostic (no training): does the model recognize a part by its own shape,
# or does it need the rest of the object around it?
#
# for every test frame with at least two affordance parts, and every part k in that frame:
#   clean    - the original frame
#   isolated - only part k is left; the other parts are inpainted from the table
#              (their labels become background)
#   control  - the same inpainted shape, moved onto empty table away from the object: the object
#              stays intact, but the image has the same amount of inpainting
# for part k we compare its IoU and recall (share of its pixels still predicted as k) across views:
#   isolated << clean and control ~ clean  ->  the model relies on object context
#   isolated ~ clean                        ->  it already judges parts on their own
#
# usage: python diagnose_parts.py --ckpt <run>/last.pt --data-root <dataset> --tag last
# writes results_parts_<tag>.json / .md and parts_examples_<split>_<tag>.png next to the checkpoint

import argparse
import json
import os
import random

import cv2
import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from evaluate import PALETTE, load_checkpoint
from umd_data import AFF, DEFAULT_LISTS, NUM_CLASSES, read_list, to_tensor


VIEWS = ['clean', 'isolated', 'control']


def erase_others(img, lab, keep):
    # keep part `keep`, inpaint every other labeled part; returns image, label, inpainted mask
    erase = (lab != 0) & (lab != keep)

    # grow the erased area a little so part edges do not leave a visible outline
    mask = cv2.dilate(erase.astype(np.uint8), np.ones((7, 7), np.uint8))
    mask[lab == keep] = 0

    img = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    lab = lab.copy()
    lab[erase] = 0

    return img, lab, mask


def load_pair(data_root, stem):
    from PIL import Image

    base = os.path.join(data_root, stem)
    img = np.array(Image.open(base + '_rgb.jpg').convert('RGB'))
    lab = scipy.io.loadmat(base + '_label.mat')['gt_label'].astype(np.int64)

    return img, lab


def control_mask(lab, mask, rng, tries=200):
    # move the inpainted shape onto table pixels at least 15 px away from the object
    ys, xs = np.nonzero(mask)

    if len(ys) == 0:
        return None

    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ch, cw = crop.shape
    h, w = lab.shape

    if ch >= h or cw >= w:
        return None

    forbidden = cv2.dilate((lab != 0).astype(np.uint8), np.ones((31, 31), np.uint8))

    for _ in range(tries):
        ty = int(rng.integers(0, h - ch + 1))
        tx = int(rng.integers(0, w - cw + 1))

        if not (forbidden[ty:ty + ch, tx:tx + cw] & crop).any():
            out = np.zeros_like(mask)
            out[ty:ty + ch, tx:tx + cw] = crop

            return out

    return None


def make_views(img, lab, k, seed):
    iso_img, iso_lab, mask = erase_others(img, lab, k)
    ctrl = control_mask(lab, mask, np.random.default_rng(seed))
    ctrl_img = img if ctrl is None else cv2.inpaint(img, ctrl, 5, cv2.INPAINT_TELEA)

    return iso_img, iso_lab, ctrl_img, ctrl is not None


class PartViews(Dataset):
    # one item per (frame, part k): the three views and their labels

    def __init__(self, data_root, stems, pairs, size):
        self.data_root = data_root
        self.stems = stems
        self.pairs = pairs
        self.size = size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        fi, k = self.pairs[i]
        img, lab = load_pair(self.data_root, self.stems[fi])
        iso_img, iso_lab, ctrl_img, has_ctrl = make_views(img, lab, k, seed=i)
        xs = []

        for im in [img, iso_img, ctrl_img]:
            x = to_tensor(im)

            if tuple(x.shape[1:]) != tuple(self.size):
                x = F.interpolate(x[None], size=self.size, mode='bilinear',
                                  align_corners=False)[0]

            xs.append(x)

        return (torch.stack(xs), torch.from_numpy(lab), torch.from_numpy(iso_lab), k,
                has_ctrl)


class ListLabels(Dataset):
    # affordance parts present in each frame (read in parallel by the DataLoader)

    def __init__(self, data_root, stems):
        self.data_root = data_root
        self.stems = stems

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        lab = scipy.io.loadmat(os.path.join(self.data_root, self.stems[i] + '_label.mat'))
        parts = [int(k) for k in np.unique(lab['gt_label']) if k != 0]

        return i, parts


def find_pairs(data_root, stems, workers):
    loader = DataLoader(ListLabels(data_root, stems), batch_size=None, num_workers=workers)
    pairs = []

    for i, parts in loader:
        if len(parts) >= 2:
            pairs += [(i, k) for k in parts]

    return pairs


@torch.no_grad()
def run_split(model, data_root, stems, pairs, size, device, batch_size, workers):
    amp = device.type == 'cuda'
    # per view and part k: tp, fp, fn; and what part-k pixels are predicted as
    stats = {v: np.zeros((NUM_CLASSES, 3)) for v in VIEWS + ['clean_ctrl']}
    hist = {v: np.zeros((NUM_CLASSES, NUM_CLASSES)) for v in VIEWS}
    n_pairs = np.zeros(NUM_CLASSES, dtype=int)
    n_ctrl = 0

    loader = DataLoader(PartViews(data_root, stems, pairs, size), batch_size=batch_size,
                        num_workers=workers)

    for x, lab, iso_lab, ks, has_ctrl in loader:
        b = x.shape[0]
        x = x.flatten(0, 1).to(device, non_blocking=True)

        with torch.autocast(device.type, enabled=amp):
            logits = model(x)

        logits = F.interpolate(logits.float(), size=lab.shape[-2:], mode='bilinear',
                               align_corners=False)
        pred = logits.argmax(1).view(b, 3, *lab.shape[-2:])
        lab, iso_lab = lab.to(device), iso_lab.to(device)

        for j in range(b):
            k = int(ks[j])
            n_pairs[k] += 1
            gts = {'clean': lab[j], 'isolated': iso_lab[j], 'control': lab[j]}
            views = VIEWS if has_ctrl[j] else VIEWS[:2]
            n_ctrl += int(has_ctrl[j])

            for vi, v in enumerate(VIEWS):
                if v not in views:
                    continue

                g = gts[v] == k
                p = pred[j, vi] == k
                tp, fp, fn = (g & p).sum().item(), (p & ~g).sum().item(), (g & ~p).sum().item()
                stats[v][k] += [tp, fp, fn]

                if v == 'clean' and has_ctrl[j]:
                    stats['clean_ctrl'][k] += [tp, fp, fn]

                hist[v][k] += torch.bincount(pred[j, vi][g], minlength=NUM_CLASSES).cpu().numpy()

    def iou(s):
        return s[:, 0] / np.maximum(s.sum(1), 1)

    def recall(s):
        return s[:, 0] / np.maximum(s[:, 0] + s[:, 2], 1)

    out = {'pairs': int(len(pairs)), 'pairs_with_control': int(n_ctrl), 'per_class': {}}

    for k in range(1, NUM_CLASSES):
        if n_pairs[k] == 0:
            continue

        out['per_class'][AFF[k]] = {
            'pairs': int(n_pairs[k]),
            **{f'{v}_iou': float(iou(stats[v])[k]) for v in VIEWS + ['clean_ctrl']},
            **{f'{v}_recall': float(recall(stats[v])[k]) for v in VIEWS},
            **{f'{v}_pred_share': (hist[v][k] / max(hist[v][k].sum(), 1)).tolist()
               for v in VIEWS},
        }

    pc = out['per_class'].values()
    out['mean'] = {key: float(np.mean([c[key] for c in pc]))
                   for key in ['clean_iou', 'isolated_iou', 'control_iou', 'clean_ctrl_iou',
                               'clean_recall', 'isolated_recall']}

    return out


def table(res):
    lines = ['| affordance | pairs | clean IoU | isolated IoU | control IoU | isolated / clean '
             '| control / clean | clean recall | isolated recall |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']

    def ratio(a, b):
        return f'{a / b:.2f}' if b > 0 else '-'

    rows = list(res['per_class'].items()) + [('**mean**', dict(res['mean'], pairs=res['pairs']))]

    for name, c in rows:
        lines.append(f"| {name} | {c['pairs']} | {c['clean_iou']:.4f} | {c['isolated_iou']:.4f} "
                     f"| {c['control_iou']:.4f} | {ratio(c['isolated_iou'], c['clean_iou'])} "
                     f"| {ratio(c['control_iou'], c['clean_ctrl_iou'])} "
                     f"| {c['clean_recall']:.4f} | {c['isolated_recall']:.4f} |")

    lines += ['', 'Isolated view: what the kept part\'s pixels are predicted as (%)', '',
              '| part | ' + ' | '.join(AFF) + ' |', '|---|' + '---:|' * NUM_CLASSES]

    for name, c in res['per_class'].items():
        lines.append(f'| {name} | ' + ' | '.join(f'{100 * s:.1f}'
                                                 for s in c['isolated_pred_share']) + ' |')

    return '\n'.join(lines) + '\n'


def overlay(img, lab):
    out = img.astype(np.float32)
    fg = lab > 0
    out[fg] = 0.35 * out[fg] + 0.65 * PALETTE[lab[fg]]

    return out.astype(np.uint8)


@torch.no_grad()
def save_examples(model, data_root, stems, pairs, size, device, path, n, seed=0):
    # rows: (frame, part); columns: each view with its prediction overlaid
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ds = PartViews(data_root, stems, pairs, size)
    idx = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    fig, axes = plt.subplots(len(idx), 4, figsize=(13, 2.8 * len(idx)), squeeze=False)

    for r, i in enumerate(idx):
        x, lab, _, k, has_ctrl = ds[i]
        fi, _ = pairs[i]
        img, lab_np = load_pair(data_root, stems[fi])
        iso_img, _, ctrl_img, _ = make_views(img, lab_np, k, seed=i)
        logits = model(x.to(device))
        pred = F.interpolate(logits.float(), size=lab.shape, mode='bilinear',
                             align_corners=False).argmax(1).cpu().numpy()

        # crop around the object and the control patch
        changed = (lab_np > 0) | (np.abs(ctrl_img.astype(int) - img.astype(int)).sum(2) > 0)
        ys, xs = np.nonzero(changed)
        y0, y1 = max(ys.min() - 40, 0), min(ys.max() + 40, lab.shape[0])
        x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 40, lab.shape[1])

        panels = [overlay(img, lab_np), overlay(img, pred[0]), overlay(iso_img, pred[1]),
                  overlay(ctrl_img, pred[2]) if has_ctrl else ctrl_img]
        titles = ['ground truth', 'clean: prediction', f'only {AFF[k]}: prediction',
                  'control: prediction' if has_ctrl else 'control: none']

        for c, panel in enumerate(panels):
            axes[r, c].imshow(panel[y0:y1, x0:x1])
            axes[r, c].axis('off')
            axes[r, c].set_title(titles[c], fontsize=9)

    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[k] / 255) for k in range(1, len(AFF))]
    fig.legend(handles, AFF[1:], loc='lower center', ncol=7, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--lists-dir', default=DEFAULT_LISTS)
    p.add_argument('--out', default=None, help='default: folder of the checkpoint')
    p.add_argument('--splits', nargs='+', default=['seen_test', 'unseen_test'])
    p.add_argument('--stride', type=int, default=2,
                   help='use every n-th frame (neighboring video frames are nearly identical)')
    p.add_argument('--limit', type=int, default=0, help='use only the first N pairs (smoke test)')
    p.add_argument('--batch-size', type=int, default=8, help='pairs per batch (3 images each)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--vis', type=int, default=6, help='example rows per split (0 = none)')
    p.add_argument('--tag', default='')
    args = p.parse_args()

    suffix = f'_{args.tag}' if args.tag else ''
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, train_args = load_checkpoint(args.ckpt, device)
    size = tuple(train_args['size'])
    out = args.out or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out, exist_ok=True)

    results = {}
    md = []

    for split in args.splits:
        stems = read_list(args.lists_dir, split)[::args.stride]
        pairs = find_pairs(args.data_root, stems, args.workers)

        if args.limit:
            pairs = pairs[:args.limit]

        res = run_split(model, args.data_root, stems, pairs, size, device,
                        args.batch_size, args.workers)
        results[split] = res
        m = res['mean']
        print(f"{split:<12} {res['pairs']} pairs  part IoU clean {m['clean_iou']:.4f}  "
              f"isolated {m['isolated_iou']:.4f}  control {m['control_iou']:.4f}", flush=True)
        md += [f'## {split}', '', table(res)]

        if args.vis:
            save_examples(model, args.data_root, stems, pairs, size, device,
                          os.path.join(out, f'parts_examples_{split}{suffix}.png'), args.vis)

    with open(os.path.join(out, f'results_parts{suffix}.json'), 'w', encoding='utf-8') as f:
        json.dump({'checkpoint': os.path.abspath(args.ckpt), 'stride': args.stride,
                   'results': results}, f, indent=2)

    with open(os.path.join(out, f'results_parts{suffix}.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))

    print('\n'.join(md))


if __name__ == '__main__':
    main()
