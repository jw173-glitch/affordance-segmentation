# UMD part-affordance dataset for the baseline
# reads frame lists from lists/ (override with --lists-dir) and returns (image, mask) pairs

import os
import random

import numpy as np
import scipy.io
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


AFF = [
    'background',
    'grasp',
    'cut',
    'scoop',
    'contain',
    'pound',
    'support',
    'wrap-grasp'
]

NUM_CLASSES = len(AFF)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LISTS = os.path.join(HERE, 'lists')

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_list(lists_dir, name):
    # read frame stems such as tools/bowl_01/bowl_01_00000001
    path = os.path.join(lists_dir, name + '.txt')

    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def load_label(path):
    # read gt_label (480 x 640, values 0-7) from a UMD .mat file
    lab = scipy.io.loadmat(path)['gt_label']
    lab = np.asarray(lab)

    if lab.min() < 0 or lab.max() >= NUM_CLASSES:
        raise ValueError(f'{path}: label values outside 0-{NUM_CLASSES - 1}')

    return lab.astype(np.int64)


def to_tensor(img):
    # uint8 HxWx3 -> float 3xHxW, ImageNet-normalized
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    x = x.permute(2, 0, 1)

    return (x - IMAGENET_MEAN) / IMAGENET_STD


class UMDDataset(Dataset):
    # train=True: standard augmentation (random zoom-in crop, horizontal flip)
    # train=False: resize to `size` if needed; the full-resolution mask is kept for evaluation
    # objects cover only ~1% of a frame, so the default size is the native 480 x 640
    #
    # appearance_aug: optional callable on a uint8 HxWx3 numpy image that must not
    # move pixels (E2/E3; None for the baseline)
    # paired=True (training only): return (clean view, perturbed view, mask) with the same
    # crop and flip, for the consistency loss; appearance_aug is applied to the second view

    def __init__(self, data_root, split, lists_dir=DEFAULT_LISTS, size=(480, 640),
                 train=False, appearance_aug=None, paired=False):
        if paired and (not train or appearance_aug is None):
            raise ValueError('paired=True needs train=True and an appearance_aug')

        self.data_root = data_root
        self.stems = read_list(lists_dir, split)
        self.size = size
        self.train = train
        self.appearance_aug = appearance_aug
        self.paired = paired

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        base = os.path.join(self.data_root, stem)

        img = np.array(Image.open(base + '_rgb.jpg').convert('RGB'))
        lab = load_label(base + '_label.mat')

        if img.shape[:2] != lab.shape:
            raise ValueError(f'{stem}: image {img.shape[:2]} vs label {lab.shape}')

        y = torch.from_numpy(lab)

        if self.paired:
            # both views share one crop and flip: stack them as 6 channels
            x = torch.cat([to_tensor(img), to_tensor(self.appearance_aug(img))])
            x, y = self.random_scale_crop_flip(x, y)

            return x[:3], x[3:], y

        if self.appearance_aug is not None:
            img = self.appearance_aug(img)

        x = to_tensor(img)

        if self.train:
            x, y = self.random_scale_crop_flip(x, y)

            return x, y

        if tuple(x.shape[1:]) != tuple(self.size):
            x = F.interpolate(x[None], size=self.size, mode='bilinear',
                              align_corners=False)[0]

        return x, y, stem

    def random_scale_crop_flip(self, x, y):
        h, w = self.size

        # fit the image to the target size, zoom in by 1.0-1.5, then crop
        s = random.uniform(1.0, 1.5) * max(h / x.shape[1], w / x.shape[2])
        nh = max(h, round(x.shape[1] * s))
        nw = max(w, round(x.shape[2] * s))

        x = F.interpolate(x[None], size=(nh, nw), mode='bilinear',
                          align_corners=False)[0]
        y = F.interpolate(y[None, None].float(), size=(nh, nw),
                          mode='nearest')[0, 0].long()

        top = random.randint(0, nh - h)
        left = random.randint(0, nw - w)
        x = x[:, top:top + h, left:left + w]
        y = y[top:top + h, left:left + w]

        if random.random() < 0.5:
            x = x.flip(-1)
            y = y.flip(-1)

        return x, y


def collate_eval(batch):
    # masks stay at full resolution; all UMD frames are 480 x 640
    xs, ys, stems = zip(*batch)

    return torch.stack(xs), torch.stack(ys), list(stems)
