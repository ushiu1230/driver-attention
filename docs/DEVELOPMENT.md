# Development guide

## Module boundaries

Keep CLI parsing in entry points, training orchestration in `train.py`, dataset
and coordinate transformations in `dataset/`, network components in `models/`,
and shared numerical functions in `utils/`. Scripts should call these modules
instead of copying loss, metric or preprocessing implementations.

The existing root-level module layout is intentional for this maintenance pass.
Moving to a `src/` package requires a separate migration of imports, CLI commands,
script paths and checkpoint compatibility checks.

## Working on a change

1. Inspect `git status --short` and preserve unrelated work.
2. Use a branch and keep each change focused on one behavior.
3. Put reusable code in the appropriate module; put run settings in JSON.
4. Add regression coverage when changing numerical behavior, geometry,
   configuration or checkpoint handling.
5. Run the checks below and review `git diff --check` and `git diff`.
6. Commit source, tests and relevant configuration together.

Source and tests are visible to Git by default. New files still require explicit
staging; review them before committing. Local data, checkpoints, results,
reference papers and archived code stay outside version control.
Do not use `git clean -fdx` as a cleanup shortcut: it would remove ignored
research artifacts. `scripts/archive/manage_checkpoints.py` has a preview mode, but its
removal policy belongs to an older experiment protocol and needs review before
any use of `--apply`.

## Checks

From the repository root, using the environment with project dependencies:

```powershell
python -m unittest discover -s tests -v
python main.py --help
python infer.py --help
python scripts/run_experiments.py --help
git diff --check
```

The tests use the standard-library unittest runner; pytest is not required.
Run the preprocessing smoke check separately in Bash with FFmpeg and ffprobe:

```bash
bash tests/check_prepare.sh
```

These tests do not establish model quality or validate the real dataset split.
Heavy training, full dataset downloads and checkpoint deletion are not part of
routine verification. Scripts in `scripts/audit/` and `scripts/archive/` may have
historical assumptions; validate each before making it part of a workflow.

## Reproducible experiments

Use descriptive unique run names, not an E-number without a protocol definition.
Record the Git revision and dirty diff, exact CLI, resolved hyperparameters,
seed, data split manifest, preparation geometry, initialization checkpoint hash,
Python/dependency versions and hardware. Capture the environment inside the run:

```powershell
python -m pip freeze > checkpoints/<existing-run>/environment.txt
```

Dependencies are currently unpinned; do not claim a reproducible installation
until a tested environment has been captured. Keep train, validation and test
roles explicit. Compare architectures only under matched data, target alignment,
preprocessing, objectives and training budgets. Gradient accumulation does not
guarantee identical BatchNorm behavior to a larger physical batch.

## Known maintenance boundaries

- `models/author_drivergaze360.py` is separate from the active factory; its
  presence does not establish equivalence to an external author implementation.
- Historical E0/E1/E2 wrappers and the E4 preset describe different protocols.
- The old README is retained as historical notes, not authoritative guidance.
- Runtime dependencies and full training must be verified in a suitable ML
  environment; syntax checks alone are insufficient.
