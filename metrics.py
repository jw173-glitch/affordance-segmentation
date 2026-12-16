# confusion-matrix based IoU for affordance segmentation
# main metric: foreground mIoU = mean IoU over the 7 affordances (background excluded)

import numpy as np
import torch

from umd_data import AFF, NUM_CLASSES


class ConfusionMatrix:
    def __init__(self, n=NUM_CLASSES):
        self.n = n
        self.mat = torch.zeros(n, n, dtype=torch.int64)

    def update(self, pred, target):
        # pred, target: integer tensors of the same shape
        pred = pred.reshape(-1).cpu()
        target = target.reshape(-1).cpu()
        idx = target * self.n + pred
        self.mat += torch.bincount(idx, minlength=self.n * self.n).view(self.n, self.n)

    def iou(self):
        # IoU per class; nan if the class appears in neither GT nor prediction
        m = self.mat.double()
        tp = m.diag()
        union = m.sum(0) + m.sum(1) - tp
        iou = tp / union
        iou[union == 0] = float('nan')

        return iou.numpy()

    def summary(self):
        iou = self.iou()

        return {
            'fg_miou': float(np.nanmean(iou[1:])),
            'miou_with_bg': float(np.nanmean(iou)),
            'pixel_acc': float(self.mat.diag().sum() / self.mat.sum()),
            'per_class_iou': {AFF[k]: float(iou[k]) for k in range(self.n)}
        }
