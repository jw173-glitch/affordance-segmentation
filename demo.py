# live demo (no training): run trained models on test frames, change the appearance of the
# image, or keep only one part and erase the others, and compare the predictions
#
#   python demo.py prepare --data-root <part-affordance-dataset> --out <frames dir>
#       once: copies a few seen / unseen test frames and their labels (a few MB), so later
#       sessions do not need the 3 GB dataset
#   python demo.py serve --frames <frames dir> --ckpt "U-Net=<run>/last.pt" --ckpt "DeepLabV3+=..."
#       starts a Gradio page; on Colab it prints a public link (share=True)

import argparse
import json
import os
import shutil

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from appearance_aug import grayscale, hue_rotate, invert, smooth
from diagnose_parts import erase_others, load_pair, overlay
from evaluate import PALETTE, load_checkpoint
from umd_data import AFF, DEFAULT_LISTS, read_list, to_tensor


SPLITS = {'unseen': 'unseen_test', 'seen': 'seen_test'}
ALL_PARTS = 'all parts'

APPEARANCE = {
    'original': lambda img: img,
    'grayscale': grayscale,
    'hue shift': lambda img: hue_rotate(img, 90),
    'invert colors': invert,
    'smooth texture': smooth,
}


def parts_of(lab):
    return [int(k) for k in np.unique(lab) if k != 0]


# ---------------------------------------------------------------- prepare

def prepare(args):
    index = []

    for short, split in SPLITS.items():
        by_tool = {}

        for stem in read_list(args.lists_dir, split):
            by_tool.setdefault(stem.split('/')[1], []).append(stem)

        for tool, stems in sorted(by_tool.items()):
            # evenly spaced candidates (different viewpoints); prefer frames with several parts
            step = max(1, len(stems) // (4 * args.per_tool))
            cands = []

            for stem in stems[::step]:
                _, lab = load_pair(args.data_root, stem)
                cands.append((-len(parts_of(lab)), len(cands), stem))

            for _, _, stem in sorted(cands)[:args.per_tool]:
                name = stem.split('/')[-1]
                dst = os.path.join(args.out, short)
                os.makedirs(dst, exist_ok=True)

                img_src = os.path.join(args.data_root, stem + '_rgb.jpg')
                shutil.copy(img_src, os.path.join(dst, name + '.jpg'))
                _, lab = load_pair(args.data_root, stem)
                cv2.imwrite(os.path.join(dst, name + '_label.png'), lab.astype(np.uint8))

                index.append({'split': short, 'tool': tool, 'name': name,
                              'parts': [AFF[k] for k in parts_of(lab)]})

        print(short, sum(e['split'] == short for e in index), 'frames')

    with open(os.path.join(args.out, 'index.json'), 'w') as f:
        json.dump(index, f, indent=1)

    print('saved to', args.out)


# ---------------------------------------------------------------- serve

def crop_box(lab, margin=60):
    ys, xs = np.nonzero(lab)

    if len(ys) == 0:
        return 0, lab.shape[0], 0, lab.shape[1]

    return (max(ys.min() - margin, 0), min(ys.max() + margin, lab.shape[0]),
            max(xs.min() - margin, 0), min(xs.max() + margin, lab.shape[1]))


def enlarge(img, min_side=360):
    h, w = img.shape[:2]
    s = min_side / min(h, w)

    if s <= 1:
        return img

    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_NEAREST)


def to_model_size(img, size=(480, 640)):
    # center-crop to 4:3 and resize, for uploaded photos
    h, w = img.shape[:2]
    th, tw = size

    if h * tw > w * th:
        nh = w * th // tw
        img = img[(h - nh) // 2:(h - nh) // 2 + nh]
    else:
        nw = h * tw // th
        img = img[:, (w - nw) // 2:(w - nw) // 2 + nw]

    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)


def legend_html():
    items = []

    for k in range(1, len(AFF)):
        r, g, b = PALETTE[k]
        items.append(f'<span style="display:inline-block;margin:2px 10px 2px 0">'
                     f'<span style="display:inline-block;width:14px;height:14px;'
                     f'background:rgb({r},{g},{b});vertical-align:middle;margin-right:4px">'
                     f'</span>{AFF[k]}</span>')

    return '<div>' + ''.join(items) + '</div>'


class Demo:

    def __init__(self, frames_dir, ckpts, device):
        self.frames_dir = frames_dir
        self.device = device

        with open(os.path.join(frames_dir, 'index.json')) as f:
            self.index = json.load(f)

        self.by_label = {self.label(e): e for e in self.index}
        self.models = {}

        for spec in ckpts:
            name, path = spec.split('=', 1)
            self.models[name], _ = load_checkpoint(path, device)
            print('loaded', name, 'from', path)

    @staticmethod
    def label(e):
        return f"{e['tool']} / {e['name'].split('_')[-1]}  ({', '.join(e['parts'])})"

    def labels(self, split):
        return [self.label(e) for e in self.index if e['split'] == split]

    def load(self, e):
        base = os.path.join(self.frames_dir, e['split'], e['name'])
        img = cv2.cvtColor(cv2.imread(base + '.jpg'), cv2.COLOR_BGR2RGB)
        lab = cv2.imread(base + '_label.png', cv2.IMREAD_UNCHANGED).astype(np.int64)

        return img, lab

    @torch.no_grad()
    def predict(self, model, img):
        x = to_tensor(img)[None].to(self.device)

        with torch.autocast(self.device.type, enabled=self.device.type == 'cuda'):
            logits = model(x)

        logits = F.interpolate(logits.float(), size=img.shape[:2], mode='bilinear',
                               align_corners=False)

        return logits.argmax(1)[0].cpu().numpy()

    def stats(self, lab, preds, keep):
        names = list(self.models)
        lines = ['IoU on this frame (%):', '',
                 '| affordance | ' + ' | '.join(names) + ' |',
                 '|---|' + '---:|' * len(names)]

        for k in parts_of(lab):
            cells = []

            for p in preds:
                inter = ((p == k) & (lab == k)).sum()
                union = ((p == k) | (lab == k)).sum()
                cells.append(f'{100 * inter / union:.0f}')

            lines.append(f'| {AFF[k]} | ' + ' | '.join(cells) + ' |')

        if keep:
            lines += ['', f'Pixels of the kept **{AFF[keep]}** part are predicted as:', '']

            for name, p in zip(names, preds):
                share = np.bincount(p[lab == keep], minlength=len(AFF)) / max((lab == keep).sum(), 1)
                top = np.argsort(-share)[:3]
                lines.append(f'- {name}: ' + ', '.join(f'{AFF[c]} {100 * share[c]:.0f}%'
                                                      for c in top if share[c] > 0))

        return '\n'.join(lines)

    def run_frame(self, frame, appearance, part):
        if frame not in self.by_label:
            return [None] * (2 + len(self.models)) + ['']

        e = self.by_label[frame]
        img, lab = self.load(e)
        y0, y1, x0, x1 = crop_box(lab)
        keep = AFF.index(part) if part in e['parts'] else 0

        if keep:
            img, lab, _ = erase_others(img, lab, keep)

        img = APPEARANCE[appearance](img)
        preds = [self.predict(m, img) for m in self.models.values()]
        panels = [img, overlay(img, lab)] + [overlay(img, p) for p in preds]
        panels = [enlarge(p[y0:y1, x0:x1]) for p in panels]

        return panels + [self.stats(lab, preds, keep)]

    def run_upload(self, image, appearance):
        if image is None:
            return [None] * (1 + len(self.models))

        image = np.asarray(image, dtype=np.uint8)

        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)

        img = APPEARANCE[appearance](np.ascontiguousarray(to_model_size(image[..., :3])))

        return [img] + [overlay(img, self.predict(m, img)) for m in self.models.values()]

    def build(self):
        import gradio as gr

        first = self.labels('unseen')[0]
        names = list(self.models)

        with gr.Blocks(title='Part affordance demo') as ui:
            gr.Markdown('# Cross-category part affordance segmentation\n'
                        'Trained on 8 object categories; **unseen** objects come from 9 new '
                        'categories. Change the appearance or keep only one part to see what '
                        'the models rely on.')
            gr.HTML(legend_html())

            with gr.Tab('Test frames'):
                with gr.Row():
                    split = gr.Radio(list(SPLITS), value='unseen', label='objects')
                    frame = gr.Dropdown(self.labels('unseen'), value=first, label='frame')

                with gr.Row():
                    appearance = gr.Radio(list(APPEARANCE), value='original',
                                          label='appearance (changed at test time)')
                    part = gr.Radio([ALL_PARTS] + self.by_label[first]['parts'], value=ALL_PARTS,
                                    label='keep only one part (the others are erased)')

                with gr.Row():
                    shown = [gr.Image(label='input'), gr.Image(label='ground truth')]

                with gr.Row():
                    shown += [gr.Image(label=n) for n in names]

                stats = gr.Markdown()
                outputs = shown + [stats]

                def on_split(s):
                    labels = self.labels(s)
                    return gr.Dropdown(choices=labels, value=labels[0])

                def on_frame(f):
                    parts = self.by_label[f]['parts'] if f in self.by_label else []
                    return gr.Radio(choices=[ALL_PARTS] + parts, value=ALL_PARTS)

                inputs = [frame, appearance, part]
                split.change(on_split, split, frame)
                frame.change(on_frame, frame, part).then(self.run_frame, inputs, outputs)
                appearance.change(self.run_frame, inputs, outputs)
                part.input(self.run_frame, inputs, outputs)
                ui.load(self.run_frame, inputs, outputs)

            with gr.Tab('Your own photo'):
                gr.Markdown('Tip: the training photos show one tool on a plain table, about 1 m '
                            'away, seen from above. Photos like that work best.')

                with gr.Row():
                    image = gr.Image(label='upload a photo', type='numpy')
                    up_app = gr.Radio(list(APPEARANCE), value='original', label='appearance')

                with gr.Row():
                    up_out = [gr.Image(label='input (resized)')] + [gr.Image(label=n) for n in names]

                image.change(self.run_upload, [image, up_app], up_out)
                up_app.change(self.run_upload, [image, up_app], up_out)

        return ui


def serve(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    demo = Demo(args.frames, args.ckpt, device)
    demo.build().launch(share=not args.no_share, server_port=args.port)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    pp = sub.add_parser('prepare', help='copy a few test frames for the demo (needs the dataset)')
    pp.add_argument('--data-root', required=True)
    pp.add_argument('--out', required=True)
    pp.add_argument('--lists-dir', default=DEFAULT_LISTS)
    pp.add_argument('--per-tool', type=int, default=2)

    ps = sub.add_parser('serve', help='start the demo page')
    ps.add_argument('--frames', required=True)
    ps.add_argument('--ckpt', action='append', required=True, help='"name=path/to/last.pt"')
    ps.add_argument('--port', type=int, default=7860)
    ps.add_argument('--no-share', action='store_true', help='no public link')

    args = p.parse_args()
    prepare(args) if args.cmd == 'prepare' else serve(args)


if __name__ == '__main__':
    main()
