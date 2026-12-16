# model factory; the baseline is R50-U-Net with ImageNet weights
# other models for E1 can be added here so every experiment shares train.py / evaluate.py

import segmentation_models_pytorch as smp

from umd_data import NUM_CLASSES


def build_model(name='unet_r50', pretrained=True):
    weights = 'imagenet' if pretrained else None

    if name == 'unet_r50':
        return smp.Unet('resnet50', encoder_weights=weights, classes=NUM_CLASSES)

    if name == 'deeplabv3plus_r50':
        return smp.DeepLabV3Plus('resnet50', encoder_weights=weights,
                                 classes=NUM_CLASSES)

    raise ValueError(f'unknown model {name}')
