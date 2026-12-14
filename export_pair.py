"""Export a benchmark input as a label-free NPZ for the single-pair predictor."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from cast_final import ROOT, SOURCE
from run_benchmark import Inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", type=int, required=True)
    parser.add_argument("--indoor", type=Path)
    parser.add_argument("--hybrid", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (ROOT / "config/test_inputs.jsonl").open() as manifest:
        row = next(
            (r for line in manifest if (r := json.loads(line))["id"] == args.id), None
        )
    if row is None:
        parser.error("Unknown input ID")
    sys.path.insert(0, str(SOURCE))
    ref, src, *_ = Inputs(args.indoor, args.hybrid).get(row)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, ref_points=ref, src_points=src)
    print(
        f"Input {args.id}: seed {row['input_seed']}, {len(src)} source / {len(ref)} reference points"
    )


if __name__ == "__main__":
    main()
