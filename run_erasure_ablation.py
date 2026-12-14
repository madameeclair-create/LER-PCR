"""Compare neighborhoods, point fractions and erasure budgets with a shared initial estimate."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

from erasure_recovery import (
    MAX_NATIVE_SUPPORT,
    choose_translation_recovery,
    erase_regions,
    recover,
)
from geometry_verification import GeometryWitness
from run_final_benchmark import erase_random_points

FRACTIONS = (0.12, 0.18, 0.24)
BUDGETS = (2, 4, 6)
SUCCESS = "success_5deg_20cm"


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("package", "indoor", "input-ids", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--side-scoring",
        action="store_true",
        help="On the standard candidate bank, compare bilateral and single-side rules.",
    )
    controls.add_argument(
        "--center-layout",
        action="store_true",
        help="Compare the standard center pool and a core-restricted center pool.",
    )
    args = parser.parse_args()
    package = args.package.resolve()
    sys.path[:0] = [str(package), str(package / "cast")]
    from cast_final import WEIGHTS, cast_model, configure, native_pose
    from run_benchmark import Inputs, metrics

    configure()
    model, _ = cast_model(WEIGHTS / "augmented_cast.pt")
    manifest = {
        item["id"]: item
        for line in (package / "config/test_inputs.jsonl").open()
        if (item := json.loads(line))
    }
    ids = list(map(int, args.input_ids.read_text().split()))
    assert len(set(ids)) == len(ids)
    assert all(
        manifest[i]["suite"] == "dynamic"
        and (args.side_scoring or manifest[i]["condition"] == "local_motion_25")
        for i in ids
    )
    completed = set()
    if args.output.exists():
        for line in args.output.open():
            item = json.loads(line)
            ident = item["input"]["id"]
            if (
                ident in completed
                or ident not in ids
                or item.get("side_scoring", False) != args.side_scoring
                or item.get("center_layout", False) != args.center_layout
            ):
                raise ValueError(
                    f"Cannot resume incompatible results for input {ident}"
                )
            completed.add(ident)

    inputs = Inputs(args.indoor, None)
    with args.output.open("a", buffering=1) as stream:
        for ident in ids:
            if ident in completed:
                continue
            item = manifest[ident]
            seed = item["input_seed"]
            ref, source, truth, cov, native = inputs.get(item)
            initial = native_pose(model, ref, source, seed)
            baseline = metrics(initial, truth, cov, native)
            variants = {}
            fractions = (
                (0.18,) if args.side_scoring or args.center_layout else FRACTIONS
            )
            masks = {
                f"spatial-{int(fraction * 100)}": erase_regions(
                    source, fraction=fraction
                )
                for fraction in fractions
            }
            if args.center_layout:
                masks["core-18"] = erase_regions(source, center_fraction=0.25)
                _, original_source, *_ = inputs.get({**item, "condition": "baseline"})
                moved = np.linalg.norm(source - original_source, axis=1) > 0.001
                assert len(moved) // 4 == moved.sum()
            elif not args.side_scoring:
                masks["uniform-18"] = list(erase_random_points(source, seed))

            for design, design_masks in masks.items():
                cached = {}

                def predict(reference, masked_source, index):
                    if index not in cached:
                        cached[index] = native_pose(
                            model, reference, masked_source, seed
                        )
                    return cached[index]

                budgets = (
                    BUDGETS
                    if design == "spatial-18"
                    and not (args.side_scoring or args.center_layout)
                    else (6,)
                )
                for budget in budgets:
                    options = recover(
                        ref,
                        source,
                        initial,
                        predict,
                        max_native_support=MAX_NATIVE_SUPPORT,
                        make_erasures=lambda _: design_masks[:budget],
                    )
                    final, used = choose_translation_recovery(initial, options)
                    variants[f"{design}-{budget}"] = {
                        "forwards": len(cached),
                        "success": metrics(final, truth, cov, native)[SUCCESS],
                        "coverage": baseline[SUCCESS]
                        or any(
                            metrics(np.asarray(x["pose"]), truth, cov, native)[SUCCESS]
                            for x in options
                        ),
                        "swapped": used is not None,
                    }
                    if args.center_layout:
                        erased = ~np.array(design_masks[:budget])
                        variants[f"{design}-{budget}"].update(
                            moved_point_coverage=float(
                                erased[:, moved].any(axis=0).mean()
                            ),
                            per_trial_moved_coverage=erased[:, moved]
                            .mean(axis=1)
                            .tolist(),
                            source_point_coverage=float(erased.any(axis=0).mean()),
                        )
                    if args.side_scoring:
                        witness = GeometryWitness(source, ref) if options else None
                        base = (
                            witness.regional_support(witness.observations(initial))
                            if options
                            else None
                        )
                        side_options = [[], []]
                        for option in options:
                            support = witness.regional_support(
                                witness.observations(np.asarray(option["pose"]))
                            )
                            for side, (updated, original) in enumerate(
                                zip(support, base)
                            ):
                                delta = updated - original
                                margin = float(
                                    delta.mean() - max(0, delta.max()) / len(delta)
                                )
                                side_options[side].append(
                                    {
                                        **option,
                                        "margin": margin,
                                        "witnesses": int((delta > 0.025).sum()),
                                    }
                                )
                        for side, name in enumerate(("source-only", "reference-only")):
                            pose, selected = choose_translation_recovery(
                                initial, side_options[side]
                            )
                            variants[name] = {
                                **variants[f"{design}-{budget}"],
                                "success": metrics(pose, truth, cov, native)[SUCCESS],
                                "swapped": selected is not None,
                            }
            stream.write(
                json.dumps(
                    {
                        "input": item,
                        "initial": baseline,
                        "variants": variants,
                        "side_scoring": args.side_scoring,
                        "center_layout": args.center_layout,
                    },
                    allow_nan=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
