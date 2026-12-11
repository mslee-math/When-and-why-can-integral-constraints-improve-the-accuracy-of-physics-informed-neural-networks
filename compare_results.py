"""Compare completed runs against the same example, parameter, method and seed."""

import argparse
import csv
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    cases = Path(__file__).with_name("paper_results.csv")
    count = 0
    print("example              param seed method       relative L2   paper L2      loss       paper loss")
    with cases.open(newline="", encoding="utf-8-sig") as stream:
        for ref in csv.DictReader(stream):
            example, method = ref["example"], ref["method"]
            parameter, seed = float(ref["parameter"]), int(ref["seed"])
            folder = args.output / example / f"{parameter:g}" / f"seed_{seed}" / method
            if not (folder / "result.json").is_file():
                continue
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            actual = (result.get("example", example), result.get("epsilon", result.get("time")),
                      result["seed"], result["method"])
            if actual != (example, parameter, seed, method):
                raise ValueError(f"Run identity differs from directory: {folder}")
            err, loss = result["relative_l2"], result["loss"]
            if not all(math.isfinite(x) and x >= 0 for x in (err, loss)):
                raise ValueError(f"Invalid final error or loss: {folder}")
            print(f"{example:<20} {parameter:5g} {seed:4} {method:<10} "
                  f"{err:11.4e} {float(ref['relative_l2']):11.4e} "
                  f"{loss:11.4e} {float(ref['loss']):11.4e}")
            count += 1
    if not count:
        parser.exit(1, f"No completed paper runs found under {args.output}\n")
    print(f"Compared {count} completed runs.")


if __name__ == "__main__":
    main()
