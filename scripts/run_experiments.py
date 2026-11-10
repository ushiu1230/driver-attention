"""Run one or more DriverGazeNet experiments from the command line.

Example:
    python scripts/run_experiments.py baseline=baseline tsm=tsm -- \
        --train-path data/train --val-path data/val --num-epochs 10
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_experiment(
    name: str,
    experiment: str,
    *,
    save_dir: Path,
    common_cli: list[str],
    weighted: bool = False,
) -> None:
    """Run a single experiment, refusing to overwrite an existing run."""
    run_dir = save_dir / name
    if run_dir.exists():
        raise FileExistsError(
            f"Run already exists: {run_dir}.\n"
            "Use a different name or choose a new run directory."
        )

    command = [
        sys.executable,
        "-u",
        str(PROJECT_ROOT / "main.py"),
        *common_cli,
        "--name",
        name,
        "--experiment",
        experiment,
        "--save-dir",
        str(save_dir),
    ]
    if weighted:
        command.append("--weighted-samples")

    print(" ".join(command), flush=True)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        cwd=PROJECT_ROOT,
    )

    if process.stdout is None:
        raise RuntimeError("Failed to capture subprocess output")

    while chunk := process.stdout.read(1):
        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
        sys.stdout.flush()

    if process.wait() != 0:
        raise subprocess.CalledProcessError(process.returncode, command)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run DriverGazeNet experiments sequentially.",
    )
    parser.add_argument(
        "runs",
        nargs="+",
        metavar="NAME=EXPERIMENT",
        help="Output run name and main.py experiment type",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints",
        help="Directory containing experiment outputs",
    )
    parser.add_argument(
        "--weighted-samples",
        action="store_true",
        help="Enable weighted sampling for every requested run",
    )
    args, common_cli = parser.parse_known_args()
    if common_cli[:1] == ["--"]:
        common_cli = common_cli[1:]
    return args, common_cli


def main() -> None:
    args, common_cli = parse_args()
    for run in args.runs:
        try:
            name, experiment = run.split("=", maxsplit=1)
        except ValueError as error:
            raise ValueError(
                f"Invalid run specification {run!r}; expected NAME=EXPERIMENT"
            ) from error
        if not name or not experiment:
            raise ValueError(
                f"Invalid run specification {run!r}; name and experiment are required"
            )
        run_experiment(
            name,
            experiment,
            save_dir=args.save_dir.resolve(),
            common_cli=common_cli,
            weighted=args.weighted_samples,
        )


if __name__ == "__main__":
    main()
