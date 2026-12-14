"""Estimate a source-to-reference pose from two XYZ arrays without labels."""

import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from erasure_recovery import MAX_NATIVE_SUPPORT, choose_translation_recovery, recover


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("package", "input", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--seed", default=11, type=int)
    args = parser.parse_args()
    package = args.package.resolve()
    sys.path[:0] = [str(package), str(package / "cast")]
    cast = importlib.import_module("cast_final")
    cast.configure()
    model, _ = cast.cast_model(cast.WEIGHTS / "augmented_cast.pt")
    with np.load(args.input, allow_pickle=False) as points:
        src = cast.xyz(points["src_points"])
        ref = cast.xyz(points["ref_points"])
    baseline = cast.native_pose(model, ref, src, args.seed)
    candidates = recover(
        ref,
        src,
        baseline,
        lambda r, s, _: cast.native_pose(model, r, s, args.seed),
        max_native_support=MAX_NATIVE_SUPPORT,
    )
    pose, replacement = choose_translation_recovery(baseline, candidates)
    with args.output.open("x") as out:
        json.dump(
            dict(
                valid=pose is not None,
                source_to_reference=pose.tolist() if pose is not None else None,
                baseline=baseline.tolist() if baseline is not None else None,
                replacement=replacement,
                alternatives=len(candidates),
            ),
            out,
            indent=2,
        )


if __name__ == "__main__":
    main()
