# Driver Attention Saliency

PyTorch research project for DriverGaze360 saliency prediction and mirror ROI
analysis. Training starts in `main.py`, uses `Trainer` in `train.py`, and builds
`DriverGazeNet` through `models/model_factory.py`.

## Project layout

| Path | Responsibility |
| --- | --- |
| `main.py`, `train.py` | Training CLI, validation and checkpoint lifecycle |
| `infer.py` | Checkpoint inference and saliency export |
| `dataset/` | Dataset loading and geometry |
| `models/` | Model definitions and experiment factory |
| `utils/` | Losses, metrics, logging and mirror ROI geometry |
| `configs/` | Versioned hyperparameters and ROI configuration |
| `scripts/` | Download, preparation, experiment runs and mirror ROI / mean-prior evaluation |
| `scripts/audit/` | One-off dataset, backbone and batch inspection tools |
| `scripts/archive/` | Superseded E0/E1/E2 protocol wrappers |
| `tests/` | Regression tests and preprocessing smoke check |
| `docs/` | Development guide and historical research notes |
| `data/`, `checkpoints/`, `results/` | Local inputs and generated outputs; ignored by Git |
| `legacy/`, `papers/` | Local reference material; ignored by Git |

## Setup

Run commands from the repository root in a dedicated Python environment.
The code uses Python 3.10+ syntax; this is a syntax minimum, not a tested
compatibility matrix. Install a PyTorch/torchvision build suitable for your
hardware, then install the remaining declared dependencies:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`requirements.txt` is not a lockfile. Record the environment used for each
reported experiment; see [development guidance](docs/DEVELOPMENT.md).
Dataset extraction additionally requires Bash, FFmpeg and ffprobe (Git Bash
or WSL on Windows).

## Prepare data

```powershell
python scripts/dataset_download.py --help
```

The downloader defaults to `data/raw/drivergaze360/trainval` and a separate
held-out test directory. Review its selection options before a large download.
After downloading, extract frames in Bash:

```bash
bash scripts/prepare_dataset.sh data/raw/drivergaze360/trainval/dataset 2
```

Keep `preprocessing.json` with each prepared recording: it describes stored
image geometry and the gaze coordinate canvas. Train/validation driver
separation must be checked from the actual split; do not infer it from names.

## Train and infer

`configs/hparams.json` supplies the default settings. CLI arguments override
JSON values. Dataset/output paths are relative to the working directory.
The default experiment is `baseline`; the full registry is in
`models/model_factory.py`.

```powershell
python main.py --help
python main.py --hparams configs/hparams.json --name baseline-seed123
python infer.py --checkpoint checkpoints/baseline-seed123/best.pt --image data/path/to/rgb/000040.jpg --out-dir results/example
python -m tensorboard.main --logdir checkpoints --port 6006
```

Replace the inference input with an existing frame. Temporal models also need
preceding frames. `configs/hparams_e4_final.json` is the E4 preset with paths
relative to the repository root; `configs/hparams_e4_final_colab.json` has the
same settings with absolute Google Colab/Drive paths. Both initialize from the
E3 checkpoint, which must exist first. Keep their non-path settings identical.
The E4 preset changes several training settings; it is not
an isolated ablation of weighted sampling. Use a new run name for each run.
`--init-weights` loads model weights for a new run; `--resume --ckpt PATH`
restores training state. They cannot be combined.

For sequential runs with existing-run protection:

```powershell
python scripts/run_experiments.py baseline-seed123=baseline -- --hparams configs/hparams.json
```

## Development and research records

See [DEVELOPMENT.md](docs/DEVELOPMENT.md) for checks, module boundaries and
contribution conventions. [Historical notes](docs/HISTORICAL_NOTES.md) preserve
the previous README for reference, including superseded experiments.

Run audit and archived Python tools as modules from the repository root, for
example `python -m scripts.audit.check_saliency --help`.

The older `scripts/archive/run_experiment.ps1` and
`scripts/archive/summarize_experiments.py` implement a separate E0/E1/E2 protocol with a specific initialization checkpoint.
Their labels are not interchangeable with the presets above. The efficiency
benchmark is absent from this working tree; no runnable benchmark is advertised.
