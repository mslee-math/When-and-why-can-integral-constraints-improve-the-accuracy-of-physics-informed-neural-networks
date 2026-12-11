"""Run all parameter values and paired seeds for one example or the whole paper."""

import argparse
from pathlib import Path
import subprocess
import sys

from common.cli import PAPER_SEEDS


PARAMETERS = {
    "neumann": ("--epsilon", (1, 0.1, 0.01, 0.001)),
    "helmholtz": ("--epsilon", (1, 0.1, 0.01, 0.001)),
    "burgers": ("--epsilon", (1, 0.1, 0.01)),
    "reaction_diffusion": ("--time", (4, 8, 16)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=["all", *PARAMETERS], default="all")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for example, (flag, values) in PARAMETERS.items():
        if args.example not in ("all", example):
            continue
        for value in values:
            for seed in PAPER_SEEDS:
                command = [
                    sys.executable, "-m", f"examples.{example}.run", flag, str(value),
                    "--seed", str(seed), "--method", "both", "--device", args.device,
                    "--output", str(args.output.resolve()),
                ]
                print(f"{example} {flag} {value} seed {seed}", flush=True)
                subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
