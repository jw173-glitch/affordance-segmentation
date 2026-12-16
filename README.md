# Appearance-Robust Affordance Segmentation

Can a segmentation model find the functional parts of a tool (handle, blade, head) on object categories it never saw during training, and does it help to stop the model from relying on color?

This repository contains the training and evaluation code I wrote for a group project in CMU 18-794 (Introduction to Deep Learning and Pattern Recognition for Computer Vision, Fall 2026). Group members: Yian Jin, Tiffany Guo, Jiemi Niu, Leo Zeng, and Jiawen Li. The code here covers the baseline, the appearance augmentations A1–A3 with paired consistency training, evaluation, and the diagnostics. The data split and the class-guided augmentations (A4/A5) were done by teammates and are not included.

## Task

Pixel-wise affordance segmentation on the UMD Part Affordance Dataset (Myers et al., ICRA 2015): 7 affordances (grasp, cut, scoop, contain, pound, support, wrap-grasp) plus background. Training uses 8 object categories; the unseen test set has 9 other categories (cup, ladle, pot, saw, scoop, shears, shovel, tenderizer, trowel), so the model must transfer affordances such as "cut" from knives and scissors to a saw.

## Method

- **Model**: U-Net with a ResNet-50 encoder (ImageNet weights) via `segmentation_models_pytorch`, trained at the native 480 × 640 resolution.
- **Appearance augmentations** (`appearance_aug.py`) change pixel values but never positions, so the masks stay valid:
  - `color`: hue rotation, channel shuffle, grayscale, inversion, or strong brightness / contrast / saturation jitter
  - `region`: random Voronoi regions, each with its own color change (independent of the labels)
  - `smooth`: two bilateral-filter passes that remove fine texture but keep outlines
- **Paired consistency**: a clean and a perturbed view of the same crop, cross-entropy on both plus a per-pixel symmetric KL term between their predictions.

| Run | Training |
|---|---|
| A0 | Baseline: flip, zoom, crop only |
| A1 | Global color, p = 0.8 |
| A2 | One of color / region / smooth, p = 0.8 |
| A3 | Clean view + always-perturbed A2 view, cross-entropy + consistency (λ = 1) |

All runs: AdamW, lr 1e-4, one-cycle schedule, batch 8, 30 epochs, mixed precision, seeds 0/1/2, final-epoch checkpoint.

## Results

Foreground mIoU (%) on the final checkpoint, mean ± std over 3 seeds:

| Run | Seen | Unseen | Unseen, grayscale (retention) |
|---|---|---|---|
| A0 | 73.93 ± 2.43 | 41.23 ± 2.73 | 24.75 (0.60) |
| A1 | 63.14 ± 2.30 | 37.22 ± 2.44 | 34.88 (0.94) |
| A2 | 69.16 ± 4.91 | 40.43 ± 3.34 | 35.37 (0.88) |
| A3 | 69.70 ± 5.32 | 40.92 ± 0.78 | 38.47 (0.94) |

Findings:

- There is a seen/unseen gap of about 26–33 points in every setting.
- Color augmentation makes the model much less color dependent (grayscale retention 0.60 → 0.88–0.94) but does **not** improve clean unseen mIoU.
- The mean hides large per-class changes: on unseen tools, cut drops from 52.5% to 11.7–15.9% (blades are partly recognized by color), while pound rises from 2.9% to 11.3–15.3%.
- Paired consistency lowers the seed-to-seed standard deviation of unseen mIoU from 3.34 to 0.78.
- Failure cases suggest that unfamiliar part shape, rather than color, limits transfer.

## Files

| File | Purpose |
|---|---|
| `umd_data.py` | Reads frame lists, loads `_rgb.jpg` / `_label.mat`, spatial augmentation, paired views |
| `models.py` | Model factory (`unet_r50`, `deeplabv3plus_r50`) |
| `appearance_aug.py` | `color`, `region`, `smooth` perturbations and test-time perturbations |
| `train.py` | Training, optional augmentation and consistency loss, `--resume` |
| `evaluate.py` | Pooled-confusion IoU on val / seen / unseen, per-affordance tables, example figures, `--test-aug` robustness tests |
| `metrics.py` | Confusion matrix and IoU |
| `compare.py` | Multi-run, multi-seed tables and bar charts |
| `plot_curves.py` | Training loss and validation mIoU curves |
| `show_aug.py` | Figure of the augmentations |
| `diagnose_parts.py` | Part-context diagnostic: isolates each part at test time |
| `demo.py` | Gradio demo (inference only) |
| `aws_setup.sh` | Installs packages and downloads / verifies the dataset |

## Setup

```bash
pip install -r requirements.txt
```

Download the [UMD archive](https://obj.umiacs.umd.edu/part-affordance/part-affordance-dataset-tools.tar.gz) (about 3 GB) and extract it, or run `bash aws_setup.sh ~/data`. `--data-root` is the extracted `part-affordance-dataset` folder.

The code reads frame lists (`train.txt`, `val.txt`, `seen_test.txt`, `unseen_test.txt`, one frame stem such as `tools/bowl_01/bowl_01_00000001` per line) from `lists/`, or from `--lists-dir`. See `lists/README.md`.

```bash
DATA=/path/to/part-affordance-dataset

# smoke test
python train.py --data-root $DATA --out runs/smoke --limit 32 --epochs 1

# A0 baseline and A1-A3
python train.py --data-root $DATA --out runs/A0_s0 --seed 0 --aug none
python train.py --data-root $DATA --out runs/A1_s0 --seed 0 --aug color
python train.py --data-root $DATA --out runs/A2_s0 --seed 0 --aug all
python train.py --data-root $DATA --out runs/A3_s0 --seed 0 --aug all --consistency 1.0

# evaluate the final checkpoint, clean and grayscale
python evaluate.py --ckpt runs/A0_s0/last.pt --data-root $DATA --tag last
python evaluate.py --ckpt runs/A0_s0/last.pt --data-root $DATA --tag last --splits unseen_test --vis 0 --test-aug gray

# compare runs
python compare.py runs/A0_s0 runs/A1_s0 runs/A2_s0 runs/A3_s0 --names A0 A1 A2 A3 --out-dir runs/compare
```

Training at 480 × 640 needs a GPU. On Windows, use `--workers 0` if the DataLoader hangs.
