"""Command-line arguments and run directories used by every example."""

import argparse
from pathlib import Path


PAPER_SEEDS = (11, 29, 47, 71, 89)


def parse_args(description, parameter_flag, parameter_choices):
    parser = argparse.ArgumentParser(description=description)
    flag = parameter_flag.lstrip("-")
    parser.add_argument(f"--{flag}", type=float, choices=parameter_choices, required=True)
    parser.add_argument("--seed", type=int, default=11, choices=PAPER_SEEDS)
    parser.add_argument("--method", choices=("standard", "augmented", "both"), default="both")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    return parser.parse_args()


def methods(method):
    return ("standard", "augmented") if method == "both" else (method,)


def run_directory(output, example, parameter, seed, method):
    directory = Path(output) / example / f"{parameter:g}" / f"seed_{seed}" / method
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Run directory already exists: {directory}. "
            "Use a new --output directory for a fresh run."
        ) from None
    return directory
