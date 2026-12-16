# train a segmentation model on the UMD novel-split training set
# model selection: best validation foreground mIoU (val = seen categories only)
# usage: python train.py --data-root <part-affordance-dataset> --out runs/unet_r50

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from appearance_aug import TRAIN_OPS, AppearanceAug
from evaluate import evaluate
from models import build_model
from umd_data import DEFAULT_LISTS, UMDDataset, collate_eval


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def symmetric_kl(logits_a, logits_b):
    # per-pixel symmetric KL between the two views' class distributions
    la = F.log_softmax(logits_a.float(), 1)
    lb = F.log_softmax(logits_b.float(), 1)
    kl_ab = (la.exp() * (la - lb)).sum(1).mean()
    kl_ba = (lb.exp() * (lb - la)).sum(1).mean()

    return 0.5 * (kl_ab + kl_ba)


def save_atomic(obj, path):
    # write to a temp file first so a disconnect never leaves a half-written checkpoint
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True, help='extracted part-affordance-dataset folder')
    p.add_argument('--lists-dir', default=DEFAULT_LISTS)
    p.add_argument('--train-list', default='train', help='train or train_e2_half')
    p.add_argument('--out', required=True)
    p.add_argument('--model', default='unet_r50')
    p.add_argument('--no-pretrained', action='store_true', help='train from scratch')
    p.add_argument('--size', type=int, nargs=2, default=[480, 640], help='H W, multiples of 32')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--limit', type=int, default=0, help='use only the first N frames (smoke test)')
    p.add_argument('--aug', default='none', choices=['none'] + list(TRAIN_OPS),
                   help='E2 appearance augmentation: none (baseline), color, all')
    p.add_argument('--aug-p', type=float, default=0.8,
                   help='probability of perturbing a training image (without --consistency)')
    p.add_argument('--consistency', type=float, default=0.0,
                   help='weight of the clean/perturbed consistency loss; >0 trains on pairs')
    p.add_argument('--log-test', action='store_true',
                   help='also log seen/unseen test mIoU every epoch (analysis only; '
                        'checkpoints are still selected on validation)')
    p.add_argument('--resume', action='store_true',
                   help='continue from <out>/last.pt if it exists (e.g. after a Colab disconnect)')
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'

    paired = args.consistency > 0

    if paired and args.aug == 'none':
        raise SystemExit('--consistency needs --aug color or --aug all')

    if args.aug == 'none':
        aug = None
    else:
        # with pairs, the second view is always perturbed and the first never is
        aug = AppearanceAug(args.aug, p=1.0 if paired else args.aug_p)

    train_ds = UMDDataset(args.data_root, args.train_list, args.lists_dir,
                          size=tuple(args.size), train=True, appearance_aug=aug,
                          paired=paired)
    val_ds = UMDDataset(args.data_root, 'val', args.lists_dir, size=tuple(args.size))

    if args.limit:
        train_ds = Subset(train_ds, range(min(args.limit, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.limit, len(val_ds))))

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=amp, drop_last=True,
                              worker_init_fn=seed_worker, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers,
                            collate_fn=collate_eval)

    # optional per-epoch test logging, never used for checkpoint selection
    test_loaders = {}

    if args.log_test:
        for split in ['seen_test', 'unseen_test']:
            ds = UMDDataset(args.data_root, split, args.lists_dir, size=tuple(args.size))

            if args.limit:
                ds = Subset(ds, range(min(args.limit, len(ds))))

            test_loaders[split] = DataLoader(ds, batch_size=args.batch_size,
                                             num_workers=args.workers,
                                             collate_fn=collate_eval)

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                    total_steps=total_steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=amp)

    log_path = os.path.join(args.out, 'log.csv')
    last_path = os.path.join(args.out, 'last.pt')
    best = -1.0
    start_epoch = 1

    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        best = state['best']
        start_epoch = state['epoch'] + 1

        # drop log rows written after the last saved checkpoint
        with open(log_path, 'r', newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))

        with open(log_path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:]
                                                 if int(r[0]) <= state['epoch']])

        print(f'resumed from epoch {state["epoch"]} (best val fg mIoU {best:.4f})')
    else:
        with open(os.path.join(args.out, 'args.json'), 'w', encoding='utf-8') as f:
            json.dump(vars(args), f, indent=2)

        with open(log_path, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'val_fg_miou', 'lr', 'seconds']
                                   + [f'{s}_fg_miou' for s in test_loaders])

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        total, n = 0.0, 0

        for batch in train_loader:
            batch = [b.to(device, non_blocking=True) for b in batch]

            if paired:
                x, x_aug, y = batch

                with torch.autocast(device.type, enabled=amp):
                    logits, logits_aug = model(torch.cat([x, x_aug])).chunk(2)
                    loss = 0.5 * (criterion(logits, y) + criterion(logits_aug, y))
                    loss = loss + args.consistency * symmetric_kl(logits, logits_aug)
            else:
                x, y = batch

                with torch.autocast(device.type, enabled=amp):
                    loss = criterion(model(x), y)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total += loss.item() * x.shape[0]
            n += x.shape[0]

        val = evaluate(model, val_loader, device, amp).summary()
        secs = time.time() - t0
        lr = optimizer.param_groups[0]['lr']
        tests = [evaluate(model, loader, device, amp).summary()['fg_miou']
                 for loader in test_loaders.values()]
        extra = ''.join(f'  {s.split("_")[0]} {v:.4f}' for s, v in zip(test_loaders, tests))
        print(f'epoch {epoch:3d}  loss {total / n:.4f}  val fg mIoU {val["fg_miou"]:.4f}'
              f'{extra}  ({secs:.0f}s)', flush=True)

        with open(log_path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([epoch, total / n, val['fg_miou'], lr, round(secs, 1)]
                                   + tests)

        ckpt = {'model': model.state_dict(), 'args': vars(args), 'epoch': epoch,
                'val': val}

        if val['fg_miou'] > best:
            best = val['fg_miou']
            save_atomic(ckpt, os.path.join(args.out, 'best.pt'))

        # last.pt also carries the training state needed by --resume
        save_atomic(dict(ckpt, optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                         best=best), last_path)

    print(f'best val fg mIoU {best:.4f}')


if __name__ == '__main__':
    main()
