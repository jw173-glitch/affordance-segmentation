# plot training loss and a per-epoch mIoU column from one or more runs
# usage: python plot_curves.py runs/unet_r50 [runs/other ...] --out curves.png
#        python plot_curves.py runs/A0_ep15 runs/A0_ep30 --metric unseen_test_fg_miou --out unseen.png
# (seen_test_fg_miou / unseen_test_fg_miou exist only for runs trained with --log-test)

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_log(run_dir):
    with open(os.path.join(run_dir, 'log.csv'), 'r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs', nargs='+')
    p.add_argument('--names', nargs='+', default=None)
    p.add_argument('--metric', default='val_fg_miou',
                   help='val_fg_miou, seen_test_fg_miou or unseen_test_fg_miou')
    p.add_argument('--out', default='curves.png')
    args = p.parse_args()

    names = args.names or [os.path.basename(os.path.normpath(r)) for r in args.runs]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))

    for run, name in zip(args.runs, names):
        rows = read_log(run)

        if args.metric not in rows[0]:
            print(f'skipping {run}: no {args.metric} column')
            continue

        epochs = [int(r['epoch']) for r in rows]
        ax1.plot(epochs, [float(r['train_loss']) for r in rows], label=name)
        ax2.plot(epochs, [float(r[args.metric]) for r in rows], label=name)

    ax1.set_xlabel('epoch')
    ax1.set_ylabel('train loss')
    ax2.set_xlabel('epoch')
    ax2.set_ylabel(args.metric.replace('_', ' '))
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
