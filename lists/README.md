# Frame lists

Put the split files here, or pass another folder with `--lists-dir`:

- `train.txt`, `val.txt`, `seen_test.txt`, `unseen_test.txt`
- one frame stem per line, for example `tools/bowl_01/bowl_01_00000001`
  (the code appends `_rgb.jpg` and `_label.mat`)

The project used a tool-level split of the 9,632 manually labeled frames that follows the
dataset's official novel-category split: 52 training tools (4,743 frames), 8 validation
tools (826), 16 seen-test tools (1,402), and 29 unseen-test tools in 9 held-out categories
(2,661). All frames of one physical tool stay in the same subset.
