# compare several runs: seen / unseen / delta, unseen IoU per affordance,
# and (if evaluated with --test-aug) how much unseen mIoU survives appearance changes
# runs that share a name (e.g. the same experiment with different seeds) are pooled:
# tables show mean +/- sample std and the number of runs, the bar chart shows std error bars
# main tables use the checkpoint chosen by --tag: "last" (last epoch, results_last*.json, default)
# or "" (best validation epoch, results*.json); a final table compares the selection rules
# usage: python compare.py runs/A0_s0 runs/A0_s1 runs/A2_s0 runs/A2_s1 --names A0 A0 A2 A2 --out-dir runs/compare

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from appearance_aug import TEST_AUGS
from umd_data import AFF


def load(run, suffix=''):
    path = os.path.join(run, f'results{suffix}.json')

    if not os.path.exists(path):
        return None

    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)['results']


def last_k_unseen(run, k=10):
    # mean unseen mIoU over the last k logged epochs (runs trained with --log-test only)
    path = os.path.join(run, 'log.csv')

    if not os.path.exists(path):
        return None

    with open(path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    if not rows or 'unseen_test_fg_miou' not in rows[0] or len(rows) < k:
        return None

    return float(np.mean([float(r['unseen_test_fg_miou']) for r in rows[-k:]]))


def stats(values):
    # mean and sample std over runs (std is 0 for a single run)
    v = np.array(values, dtype=float)
    std = v.std(ddof=1) if len(v) > 1 else 0.0

    return v.mean(), std


def fmt(values, scale=100, digits=2):
    m, s = stats(values)

    if len(values) == 1:
        return f'{m * scale:.{digits}f}'

    return f'{m * scale:.{digits}f} ± {s * scale:.{digits}f}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--names', nargs='+', default=None,
                   help='one name per run; runs with the same name are pooled')
    p.add_argument('--out-dir', default='.')
    p.add_argument('--tag', default='last',
                   help='checkpoint for the main tables: "last" (last epoch) or "" (best validation)')
    args = p.parse_args()
    tag = f'_{args.tag}' if args.tag else ''

    names = args.names or [os.path.basename(os.path.normpath(r)) for r in args.runs]

    if len(names) != len(args.runs):
        raise SystemExit('--names must match the number of runs')

    os.makedirs(args.out_dir, exist_ok=True)

    # group runs by name, keeping first-appearance order
    groups = {}

    for name, run in zip(names, args.runs):
        groups.setdefault(name, []).append(run)

    missing = [r for r in args.runs if load(r, tag) is None]

    if missing:
        raise SystemExit(f'no results{tag}.json in: {missing}')

    clean = {name: [load(r, tag) for r in runs] for name, runs in groups.items()}
    which = 'last-epoch checkpoint' if args.tag == 'last' else (
        'best-validation checkpoint' if not args.tag else f'checkpoint tag "{args.tag}"')
    lines = [f'Main tables: {which}. Values are percentages; with several runs per name: '
             'mean ± sample std.', '']

    # 1. main table
    lines += ['## Seen vs unseen (foreground mIoU)', '',
              '| run | n | seen | unseen | delta (seen - unseen) |', '|---|---:|---:|---:|---:|']

    for name, res in clean.items():
        seen = [r['seen_test']['fg_miou'] for r in res]
        unseen = [r['unseen_test']['fg_miou'] for r in res]
        gap = [s - u for s, u in zip(seen, unseen)]
        lines.append(f'| {name} | {len(res)} | {fmt(seen)} | {fmt(unseen)} | {fmt(gap)} |')

    # 2. unseen IoU per affordance
    lines += ['', '## Unseen IoU per affordance', '',
              '| run | ' + ' | '.join(AFF[1:]) + ' |', '|---|' + '---:|' * (len(AFF) - 1)]

    for name, res in clean.items():
        cells = [fmt([r['unseen_test']['per_class_iou'][a] for r in res], digits=1)
                 for a in AFF[1:]]
        lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')

    # 3. shape-reliance diagnostic: unseen mIoU on perturbed images
    augs = [a for a in TEST_AUGS if any(load(r, f'{tag}_{a}') for r in args.runs)]

    if augs:
        lines += ['', '## Unseen mIoU under test-time appearance changes', '',
                  'Retention = perturbed / clean; higher means less reliance on appearance. '
                  'Only runs evaluated with that change are included.', '',
                  '| run | clean | ' + ' | '.join(f'{a} | {a} retention' for a in augs) + ' |',
                  '|---|---:|' + '---:|---:|' * len(augs)]

        for name, runs in groups.items():
            u = [load(r, tag)['unseen_test']['fg_miou'] for r in runs]
            cells = []

            for a in augs:
                pairs = [(load(r, f'{tag}_{a}'), c) for r, c in zip(runs, u)]
                pairs = [(p['unseen_test']['fg_miou'], c) for p, c in pairs
                         if p is not None and 'unseen_test' in p]

                if not pairs:
                    cells += ['-', '-']
                else:
                    cells += [fmt([v for v, _ in pairs]),
                              fmt([v / c for v, c in pairs], scale=1)]

            lines.append(f'| {name} | {fmt(u)} | ' + ' | '.join(cells) + ' |')

    # 4. checkpoint selection rules side by side (unseen fg mIoU)
    lines += ['', '## Unseen mIoU under different checkpoint rules', '',
              'best val = epoch with the highest validation mIoU; last = final epoch; '
              'last-10 mean = mean of the per-epoch unseen log over the last 10 epochs '
              '(analysis only, not a single model).', '',
              '| run | n | best val | last | last-10 mean |', '|---|---:|---:|---:|---:|']

    for name, runs in groups.items():
        cols = []

        for results in ([load(r) for r in runs], [load(r, '_last') for r in runs]):
            values = [v['unseen_test']['fg_miou'] for v in results if v is not None]
            cols.append(fmt(values) if values else '-')

        lastk = [v for v in (last_k_unseen(r) for r in runs) if v is not None]
        cols.append(fmt(lastk) if lastk else '-')
        lines.append(f'| {name} | {len(runs)} | ' + ' | '.join(cols) + ' |')

    table = '\n'.join(lines) + '\n'

    with open(os.path.join(args.out_dir, 'compare.md'), 'w', encoding='utf-8') as f:
        f.write(table)

    print(table)

    # bar chart: unseen IoU per affordance, one bar per name, std error bars when n > 1
    fig, ax = plt.subplots(figsize=(10, 3.8))
    width = 0.8 / len(groups)
    pos = np.arange(len(AFF) - 1)

    for i, (name, res) in enumerate(clean.items()):
        ms = [stats([r['unseen_test']['per_class_iou'][a] for r in res]) for a in AFF[1:]]
        yerr = [s for _, s in ms] if len(res) > 1 else None
        ax.bar(pos + i * width, [m for m, _ in ms], width, yerr=yerr, capsize=2,
               label=f'{name} (n={len(res)})')

    ax.set_xticks(pos + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(AFF[1:])
    ax.set_ylabel('unseen IoU')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(args.out_dir, 'compare_unseen.png')
    fig.savefig(out, dpi=120)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
