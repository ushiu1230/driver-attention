# Historical project notes

Archived from the previous README. These notes contain superseded commands,
conflicting experiment labels and references to unavailable files. They are
not the current runbook or a verified reproduction protocol. See ../README.md.

---

# Active E0–E2 and mirror ROI protocol

See `docs/UNIFIED_PROTOCOL.md` (not present in this checkout) for the controlled training, reviewed ROI contract, manual CLI, cleanup and limitations. Architecture-comparison material below is historical context; the active scope is fixed-architecture training strategies plus mirror-ROI detection.

# Driver Attention Saliency

The project has one active training pipeline: `main.py` parses the training
arguments and calls the `Trainer` in root-level `train.py`. The trainer builds
`DriverGazeNet` via `models/model_factory.py` and uses `DG360LiteDataset`.
The archived `legacy/` directory is not imported by the active pipeline.
Training runs on one device; it avoids the old DDP/NCCL launcher, which is not
suitable for this Windows setup.

```text
dataset/
  dataset.py            Clip loading, preprocessing and valid-pixel mask
  audit_drivergaze360.py  Dataset validation
models/
  drivergaze_net.py     MobileNet encoder, TSM and temporal pooling
  model_factory.py      Model and experiment configuration
  saliency_decoder.py   Multi-scale saliency decoder
legacy/
  ...                   Archived pre-current training code
utils/
  losses.py             Mask-aware KLD-CC objective with optional MSE/NSS terms
  metrics.py            Mask-aware KLD, CC, SIM and NSS metrics
  tflogger.py           Saliency TensorBoard logging
scripts/
  check_backbone.py       Backbone inspection
  check_saliency.py       Dataset saliency inspection
  dataset_download.py     Dataset download utility
  prepare_dataset.sh      Dataset preparation
main.py                   Training CLI and argument validation
train.py                  Training loop and checkpoint selection
infer.py                  Checkpoint inference and heatmap export
benchmark_efficiency.py   Checkpoint parameter/FLOPs/latency/VRAM benchmark
```

## Training
Start TensorBoard from the project root in a separate terminal:

```powershell
python -m tensorboard.main --logdir .\checkpoints --port 6006
```

The baseline is the default and uses one frame at the matching target time.
Training defaults to AdamW (`betas=(0.9, 0.999)`) with a fixed learning rate
of `1e-4`, weight decay `0.01`, batch size 4, and up to 20 epochs. Early
stopping monitors validation loss (default patience 7; the paper does not
specify patience). Augmentation and decoder dropout are disabled by default:
gradient clipping is also disabled by default because it is not part of the
reported author setup. Use `--accumulation-steps 2` with batch size 2 to get
an effective batch size of 4 when GPU memory is limited; this does not change
the number of training samples.

```powershell
python main.py --experiment baseline --name baseline `
  --train-path .\data\raw\drivergaze360\trainval\dataset\train `
  --val-path .\data\raw\drivergaze360\trainval\dataset\val `
  --num-epochs 20 --batch-size 2 --accumulation-steps 2 `
  --num-workers 0 --use-amp
```

Run temporal shift or temporal mean pooling with the same CLI:

```powershell
python main.py --experiment tsm --name tsm `
  --train-path .\data\raw\drivergaze360\trainval\dataset\train `
  --val-path .\data\raw\drivergaze360\trainval\dataset\val `
  --num-epochs 20 --batch-size 4 --num-workers 0 --use-amp
python main.py --experiment temporal_mean_pool --name temporal-mean `
  --train-path .\data\raw\drivergaze360\trainval\dataset\train `
  --val-path .\data\raw\drivergaze360\trainval\dataset\val `
  --num-epochs 20 --batch-size 4 --num-workers 0 --use-amp
```

The experiment definitions select clip length, TSM, pooling mode, and target
frame offset. The `tsm_attn_pool` experiment uses 16 frames and
`target_offset=0`. Training requires explicit `--train-path` and `--val-path`; the commands
above use the downloader's driver-disjoint training set and its
sampled source validation set. Validation reports KLD, CC, SIM, and
NSS; the best checkpoint is selected by validation loss.

Training uses consecutive input frames (`--frame-stride 1`) and defaults to a
16-frame clip-start step to reduce overlap between samples. Resize mode
defaults to direct stretching to `224 x 1120` (`--resize-mode stretch`) for
the paper-style panorama geometry; use `--resize-mode pad` to preserve aspect
ratio instead. Training augmentation (horizontal flip and mild color jitter)
is disabled by default and can be enabled for an ablation with `--augment`; it
applies only to training clips. Decoder dropout defaults to `0.0` and can be
set with `--dropout`.

Example augmentation ablation (keep all other settings and the split fixed):

```powershell
python main.py --experiment tsm_attn_pool --name tsm-attn-aug-seed123 `
  --train-path .\data\raw\drivergaze360\trainval\dataset\train `
  --val-path .\data\raw\drivergaze360\trainval\dataset\val `
  --num-epochs 20 --batch-size 1 --accumulation-steps 4 --num-workers 2 `
  --lr 1e-4 --weight-decay 1e-2 --clip-step 16 --resize-mode stretch `
  --seed 123 --use-amp --augment
```

Compare it with an otherwise identical run without `--augment`. Use the same
split and report validation loss together with KLD, CC, SIM, and NSS; lower
validation loss alone does not establish generalization to unseen drivers
because the current split shares some drivers between train and validation.

### Controlled architecture comparisons

When comparing temporal architectures, keep the train/validation/test
recording split and split manifests, 16 input frames, `target_offset=0`,
saliency target, valid-pixel mask, direct resize and normalization,
augmentation policy, loss weights, evaluation metrics, and training budget
fixed. The decoder uses sigmoid saliency output with `KLD + (1 - CC)`; validation
reports KLD, CC, SIM, and NSS. Keep batch size or effective batch size
(`batch-size * accumulation-steps`), epoch
limit, early-stopping patience, and seed fixed as well. The learning rate is
fixed; no LR scheduler is used.
Record hardware and `num_workers`.

For internal ablations, compare `temporal_attn_pool` with
`tsm_attn_pool` to isolate TSM under attention pooling, and compare
`temporal_mean_pool` with `temporal_attn_pool` to isolate attention versus
mean pooling without TSM. These contrasts use the existing 16-frame
experiments; they do not measure an interaction between TSM and pooling.
The temporal models now use TSM and temporal pooling without a positional
encoding. Legacy checkpoints containing temporal PE weights remain loadable;
the unused PE tensor is ignored by the current architecture.

For the E1/E2 source-compatible training comparison, `--paper-protocol` uses
the author's end-exclusive clip starts and filters samples without saliency or
fixation. `--loss-profile drivergaze360` uses the source KLD and `1 - CC`
saliency objective; the default weights keep MSE/NSS disabled, and the
segmentation term is omitted because this model has no segmentation head.
`--freeze-backbone-stages 12` freezes early MobileNet feature blocks and their
BatchNorm statistics. `--backbone-lr-scale 0.1` applies one tenth of the main
learning rate to the backbone.
Treat `baseline` as a separate single-frame reference, not as a controlled
16-frame architecture ablation.

External paper comparisons need two distinct categories. Compare against the
paper's saliency-only Attention baseline only when its model configuration,
split, targets, preprocessing, objective, and evaluation protocol can be
matched or their differences are stated. The full AttObjSeg system includes
additional object-level targets/tasks; report it as context, not as a
like-for-like saliency-only result. Do not select settings using the test
split or describe results as unseen-driver generalization without a verified
participant-disjoint split.

### Efficiency benchmark

Measure inference on a trained checkpoint using a synthetic input tensor
with the same input shape, batch size, precision, and hardware for every
model. The script runs model
forward-pass timing (excluding image decoding/preprocessing and saliency
postprocessing), reports parameters, `fvcore` FLOPs, synchronized latency,
and peak CUDA allocated/reserved memory, and writes optional JSON output:

```powershell
python benchmark_efficiency.py `
  --checkpoint .\checkpoints\dg360_tsm_attn_pool_kld_cc\best.pt `
  --device cuda `
  --batch-size 1 `
  --warmup 20 `
  --iterations 100 `
  --precision fp32 `
  --output-json .\results\efficiency\tsm_attn_pool.json
```

By default, the benchmark uses the input size saved in the checkpoint (or
`224 x 1120` when absent) and the checkpoint experiment's frame count. Use
`--img-size HEIGHT WIDTH` to override the size, and `--precision fp16` for
CUDA autocast. FLOPs follow `fvcore`'s operator-counting convention. The JSON
reports unsupported operators and whether the count is complete; when
unsupported operators are present, interpret the reported count as partial.
CPU runs do not report CUDA memory. Record GPU/CPU, PyTorch/CUDA versions,
precision, input shape, batch size, warm-up, and repetitions with any
published efficiency result.

The decoder applies sigmoid to its output. Saliency targets are normalized
over valid pixels to form probability distributions inside KLD. The default
objective is `1 * KLD + 1 * (1 - CC)`, with weights
`--w-sal 1 --w-kld 1 --w-cc 1 --w-mse 0 --w-nss 0`; weights can be changed
through the CLI. CC measures spatial correlation. Masked MSE is available as
an optional term with `--w-mse`. The NSS loss term is optional (`--w-nss`); gaze
coordinates are converted to a binary fixation map using the same resize
geometry as RGB and saliency. NSS is also reported as an evaluation metric
whenever valid target-frame fixations are available. If NSS loss is enabled,
samples without a valid fixation are excluded from that loss batch and
reported.
Validation reports KLD, CC, SIM, and NSS. Inference saves both
`_saliency.npy` (the softmax density) and `_prob.npy` (the same
sum-normalized density).

## Dataset splits

Training reads extracted JPG/JPEG frames from each recording's `rgb/` and
`saliency/` directories, alongside `sim_gaze_df.csv`. Extract source videos
with `scripts/prepare_dataset.sh` before training. Resize to the configured
`--img-size` happens in the data loader, preserving source dimensions for gaze
mapping. Direct video training and the `--storage`/`--video-*` options have
been removed. Worker prefetching remains available via `--prefetch-factor`.

`scripts/dataset_download.py` downloads RGB, saliency, and gaze metadata for
every selected recording. Depth (`dt.mp4`) and instance segmentation
(`is.tar`) are intentionally excluded. It holds out exactly one eligible
driver from source `train` who is absent from the entire source `val` split.
Selection is reproducible (seed 42), or explicit with `--test-driver C021`
(the ID must satisfy this condition). All recordings
from the held-out driver go to a separate test directory; remaining drivers are eligible for
training. It downloads every source split in full by default, including the
complete official `val` split. Use `--val-fraction` only when intentionally
creating a smaller quick-test subset. `--train-fraction` selects a
reproducible subset of the remaining training recordings:

```bash
python scripts/dataset_download.py --val-only
python scripts/dataset_download.py --train-fraction 1.0 --val-fraction 1.0
python scripts/dataset_download.py --train-fraction 0.20 --val-fraction 1.0
```

Use `--val-only` to fill the validation directory without re-downloading or
changing the train/test selection. It downloads the full official validation
split by default. After downloading, extract the new recordings under the
existing train/validation root with `scripts/prepare_dataset.sh`.

By default, train/validation downloads go to
`data/raw/drivergaze360/trainval`, and held-out test data goes to
`data/raw/drivergaze360/test`. Do not copy held-out test recordings into a
training split. After downloading, extract the video frames separately for
each root. From Git Bash or WSL, run:

```bash
bash scripts/prepare_dataset.sh data/raw/drivergaze360/trainval
bash scripts/prepare_dataset.sh data/raw/drivergaze360/test
```

The training paths are
`data/raw/drivergaze360/trainval/dataset/train` and
`data/raw/drivergaze360/trainval/dataset/val`. The test loader can use
`data/raw/drivergaze360/test` as its root because it discovers recording
folders recursively.

These are participant-disjoint downloader partitions, not a verified
map-based Town split. The recording hierarchy labels `C###` as participants;
the local `sim_gaze_df.csv` metadata does not provide Town IDs. Do not infer
Town from a `C###` folder or describe these results as using a Town-based
author split without mapping each recording to its CARLA Town from an
authoritative source.

Checkpoints and TensorBoard logs are written to
`checkpoints/<run-name>/`; both `best.pt` and `last.pt` are saved.
Use `--init-weights <checkpoint>` to start a new run from compatible model
weights only; this does not restore optimizer, epoch, or early-stopping state.
The checkpoint experiment must match. Legacy checkpoints trained with a
different output activation can initialize the model weights, but their
prediction calibration changes. This option cannot be combined with `--resume`.
Resume with `--resume --ckpt <path-to-last.pt>`. Resume restores model,
optimizer, scaler, and early-stopping state and requires the same
loss weights and model/data settings as the checkpoint. Early-stopping
patience may be increased, but not decreased, when extending a run. Legacy PE
checkpoint weights are discarded when loading into the current architecture.
Resume migration is supported for the original single-parameter-group
optimizer layout. Back up the checkpoint before resuming because `last.pt` is
overwritten. To train with a different objective, start a new run name rather
than silently changing the loss mid-run. For inference, either provide a target frame from an extracted
recording, or provide a video / folder containing RGB frames. Temporal models
use the final T frames of a supplied clip:

```powershell
python infer.py `
  --checkpoint .\checkpoints\dg360_tsm_attn_pool_kld_cc\best.pt `
  --clip .\data\raw\drivergaze360\test\C001\001\001-1\rgb.mp4 `
  --out-dir .\results\test_inference
```

For DriverGaze360 recordings, the matching `saliency.mp4` and
`sim_gaze_df.csv` are detected next to `rgb.mp4` automatically. The inference
saves a side-by-side comparison image and reports KLD, CC, SIM, and NSS when
gaze annotations are available. For other clips, pass the matching
ground-truth image or video with `--ground-truth`.

For an extracted frame, inference instead loads its preceding frames from the
same recording:

```powershell
python infer.py `
  --checkpoint .\checkpoints\dg360_tsm_attn_pool_kld_cc\best.pt `
  --image "C:\path\to\recording\rgb\000040.jpg" `
  --out-dir .\results\test_inference
```
# Shared saliency configuration

Prepare RGB/saliency JPEG frames at H=224/W=1120:

```bash
bash scripts/prepare_dataset.sh ./data/raw/drivergaze360/trainval/dataset 2
```

CSV and source videos stay unchanged; gaze uses the original 6400x720 canvas
configured in hparams. ImageNet normalization remains in the loader. Existing
full-size outputs are regenerated from source videos; matching exports are
skipped using a preparation marker and frame count. DT/IS are not extracted.
FFmpeg bilinear resize plus JPEG encoding differs numerically from full-size
JPEG then torchvision resize; use the same prepared data for all experiments.
Actual disk savings and throughput require measurement on real recordings.

Each prepared recording includes `preprocessing.json`, which records stored
image dimensions separately from the unchanged CSV gaze canvas. The loader
uses this canvas to scale gaze exactly once and rejects conflicting explicit
settings, mismatched image dimensions, and missing metadata for marked exports.
Rerun prepare to add metadata to existing exports (matching JPEGs are reused).
For a CSV genuinely using a different canvas, set `GAZE_SOURCE_HEIGHT` and
`GAZE_SOURCE_WIDTH` when preparing and use matching `--gaze-source-size H W`.
These are declared coordinate conventions, not inferred from the range of gaze
values: the true CSV canvas still needs confirmation from the data source.

`main.py` loads `configs/hparams.json` by default (resolved relative to the
repository). Use `--hparams path.json` for another configuration; explicit CLI
arguments override the file. Dataset paths in JSON are relative to the working
directory. Unknown keys and invalid types/choices fail before training.

```bash
python main.py --name E2 --experiment baseline
python main.py --name E3 --experiment tsm_attn_pool
python main.py --name E4 --experiment tsm_attn_pool --weighted-samples
```

E1 uses the training dataset's `get_avg_saliency()` without model training.
For T4 memory constraints, override `--batch-size 1 --accumulation-steps 4`;
gradient accumulation does not reproduce batch-4 BatchNorm statistics.

The saliency preset follows the [author's dataset implementation](https://github.com/dfki-av/drivergaze360/blob/main/dataset/dataset.py):
stretch resize to H=224/W=1120, RGB float scaling and ImageNet normalization,
saliency float scaling without ImageNet normalization, last-frame saliency,
skip first 30 frames, end-exclusive sampling, and current-plus-future gaze.
CSV coordinates use H=720/W=6400 independently of decoded JPEG dimensions;
override `--gaze-source-size H W` only if the CSV uses another coordinate canvas.
Paper fixation mapping rounds before rejecting out-of-bounds points.

For the project's E2 offset=15 ablation, sampling and fixation windows use the
same reference 16-frame span as E3/E4: the RGB and target are the final frame,
not a prediction 15 frames into the future. This alignment is a project adaptation.
`--no-paper-protocol` disables source sampling/fixation-window behavior.
JPEG decoding remains on CPU for multi-worker loading; no DT/IS tasks are loaded.
Mean prior remains sum-normalized; the source max-normalizes its display prior,
then sum-normalizes again for KLD weighting. E4 retains project weight clipping.
MobileNet, AMP, early-stopping patience and clip step are project choices;
this preset is not a full reproduction of the multitask paper.
