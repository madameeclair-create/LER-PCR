"""Run fixed-protocol comparisons, with durable per-input scores and timing."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np

from erasure_recovery import (
    MAX_NATIVE_SUPPORT,
    choose_translation_recovery,
    erase_regions,
    recover,
)

CAST_METHODS = ("recovery", "random_erasure", "initial")
OTHER_METHODS = ("SC2PCR", "MAC_basic", "MAC_linux", "TEASER", "GeoTransformer")
MOTION_SCENARIOS = ("rotate15", "rotate30", "rotate30-move60")
SUCCESS = "success_5deg_20cm"


def erase_random_points(points, seed):
    """Match spatial erasure's trial count and cardinality without its spatial structure."""
    rng = np.random.default_rng(seed + 17311)
    removed = max(1, int(len(points) * 0.18))
    for _ in range(6):
        keep = np.ones(len(points), dtype=bool)
        keep[rng.choice(len(points), removed, replace=False)] = False
        yield keep


def rotate_source_region(cast, source, index, scenario):
    """Use the original movable region and axis, and rotate about its own centroid."""
    from scipy.spatial.transform import Rotation

    translated = cast.three_views(source, index, 0.15)["local_motion_25"]
    delta = translated - source
    region = np.linalg.norm(delta, axis=1) > 0.001
    displacement = delta[region].mean(axis=0, dtype=np.float64)
    angle = 15 if scenario == "rotate15" else 30
    direction = displacement / np.linalg.norm(displacement)
    rotation = Rotation.from_rotvec(np.deg2rad(angle) * direction)
    center = source[region].mean(axis=0)
    moved = source.copy()
    moved[region] = rotation.apply(source[region] - center) + center
    if scenario == "rotate30-move60":
        moved[region] += displacement
    return moved


def load_native_cache(path, manifest, allowed):
    """Read archived baseline poses for this exact set of evaluation inputs."""
    digest = hashlib.sha256()
    poses = {}
    with path.open("rb") as entries:
        for line in entries:
            digest.update(line)
            record = json.loads(line)
            ident = record["input"]["id"]
            if ident not in allowed:
                continue
            if (
                ident in poses
                or record["input"] != manifest[ident]
                or record["method"] != "recovery"
                or record.get("recovery_checkpoint", "augmented") != "augmented"
                or record.get("translation_distance_m") is not None
                or record.get("motion_scenario") is not None
            ):
                raise ValueError(f"Incompatible native cache record for input {ident}")
            value = record["baseline_pose"]
            pose = None if value is None else np.asarray(value, dtype=np.float32)
            if pose is None:
                valid = False
            else:
                valid = pose.shape == (4, 4) and np.isfinite(pose).all()
                if not valid:
                    raise ValueError(f"Malformed native cache pose for input {ident}")
            if bool(record["baseline"]["valid"]) != valid:
                raise ValueError(
                    f"Inconsistent native cache pose validity for input {ident}"
                )
            poses[ident] = pose
    if missing := allowed - poses.keys():
        raise ValueError(
            f"Native cache is missing {len(missing)} inputs, including {min(missing)}"
        )
    return poses, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "input-ids", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--indoor", type=Path)
    parser.add_argument("--hybrid", type=Path)
    parser.add_argument(
        "--method",
        choices=CAST_METHODS + OTHER_METHODS + ("HybridReg",),
        default="recovery",
    )
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument(
        "--translation-distance",
        type=float,
        help="Override the translation magnitude for indoor moved inputs (metres).",
    )
    motion.add_argument(
        "--motion-scenario",
        choices=MOTION_SCENARIOS,
        help="Replace the standard translation with a local rotation or mixed motion.",
    )
    parser.add_argument(
        "--recovery-checkpoint",
        choices=("indoor", "augmented"),
        default="augmented",
        help="Checkpoint used by the recovery matcher.",
    )
    parser.add_argument(
        "--save-candidates",
        action="store_true",
        help="Save all distinct erasure candidates and their evaluation metrics.",
    )
    parser.add_argument(
        "--native-cache",
        type=Path,
        help="Reuse initial poses from an archived augmented recovery JSONL.",
    )
    args = parser.parse_args()
    distance = args.translation_distance
    scenario = args.motion_scenario
    if distance is not None and (not np.isfinite(distance) or distance <= 0):
        parser.error("--translation-distance must be finite and positive")
    package = args.package.resolve()
    sys.path[:0] = [str(package), str(package / "cast")]
    cast = importlib.import_module("cast_final")
    bench = importlib.import_module("run_benchmark")
    cast.configure()
    method = args.method
    checkpoint = args.recovery_checkpoint
    if checkpoint != "augmented" and method not in ("recovery", "random_erasure"):
        parser.error("--recovery-checkpoint only applies to recovery methods")
    if args.native_cache is not None and (
        method != "recovery"
        or checkpoint != "augmented"
        or distance is not None
        or scenario is not None
    ):
        parser.error(
            "--native-cache requires augmented recovery and the default perturbations"
        )
    if method in CAST_METHODS:
        name = (
            "cast_initial.pth.tar"
            if method == "initial" or checkpoint == "indoor"
            else "augmented_cast.pt"
        )
        model, _ = cast.cast_model(cast.WEIGHTS / name)

        def predict(ref, src, seed):
            return cast.native_pose(model, ref, src, seed)
    elif method == "HybridReg":
        from hybridreg_adapter import HybridReg

        predict = HybridReg(os.environ["HYBRIDREG_RUNTIME"])
    elif method == "GeoTransformer":
        predict = bench.GeoTransformer()
    else:
        predict = bench.SharedSolver(method)

    manifest = {
        r["id"]: r
        for r in map(
            json.loads, (package / "config/test_inputs.jsonl").read_text().splitlines()
        )
    }
    ids = list(map(int, args.input_ids.read_text().split()))
    allowed = set(ids)
    if len(allowed) != len(ids):
        raise ValueError("Input list has duplicates")
    if (distance is not None or scenario is not None) and any(
        manifest[i]["suite"] != "dynamic"
        or manifest[i]["condition"] != "local_motion_25"
        for i in ids
    ):
        parser.error("Motion overrides require indoor local-motion inputs")
    cached_poses, cache_digest = (None, None)
    if args.native_cache is not None:
        cached_poses, cache_digest = load_native_cache(
            args.native_cache, manifest, allowed
        )
    completed = set()
    if args.output.exists():
        with args.output.open() as previous:
            for line in previous:
                record = json.loads(line)
                ident = record["input"]["id"]
                if (
                    record["method"] != method
                    or record.get("translation_distance_m") != distance
                    or record.get("motion_scenario") != scenario
                    or record.get("recovery_checkpoint", "augmented") != checkpoint
                    or ("candidates" in record) != args.save_candidates
                    or record.get("native_cache_sha256") != cache_digest
                    or ident not in allowed
                    or ident in completed
                ):
                    raise ValueError("Resume results are from an incompatible run")
                completed.add(ident)
    inputs = bench.Inputs(args.indoor, args.hybrid)
    with args.output.open("a", buffering=1) as out:
        for ident in ids:
            if ident in completed:
                continue
            row = manifest[ident]
            if distance is None and scenario is None:
                ref, src, truth, cov, native = inputs.get(row)
            else:
                ref, src, truth, cov, native = inputs.get(
                    {**row, "condition": "baseline"}
                )
                if distance is not None:
                    src = cast.three_views(src, row["parent"], distance / 4)[
                        "local_motion_25"
                    ]
                else:
                    src = rotate_source_region(cast, src, row["parent"], scenario)
            seed = row["input_seed"]
            if method in OTHER_METHODS:
                seed = (
                    row["parent"]
                    + row["seed"]
                    + (
                        1279
                        if method == "GeoTransformer"
                        and row["suite"] == "dynamic"
                        and row["dataset"] == "3DLoMatch"
                        else 0
                    )
                )
            if cached_poses is None:
                start = perf_counter()
                original = predict(ref, src, seed)
                native_elapsed = perf_counter() - start
            else:
                original = cached_poses[ident]
                native_elapsed = 0.0
            start = perf_counter()
            count = [0]

            def trial(ref, src, _):
                count[0] += 1
                return predict(ref, src, seed)

            if method in ("recovery", "random_erasure"):

                def random_erasures(points):
                    return erase_random_points(points, seed)

                make_erasures = (
                    random_erasures if method == "random_erasure" else erase_regions
                )
                options = recover(
                    ref,
                    src,
                    original,
                    trial,
                    max_native_support=MAX_NATIVE_SUPPORT,
                    make_erasures=make_erasures,
                )
                final, selected = choose_translation_recovery(original, options)
            else:
                final, selected, options = original, None, []
            extra = perf_counter() - start
            score = bench.metrics(final, truth, cov, native)
            base_score = bench.metrics(original, truth, cov, native)

            def candidate_metrics(candidate):
                return bench.metrics(np.asarray(candidate["pose"]), truth, cov, native)

            override = {} if distance is None else {"translation_distance_m": distance}
            if scenario is not None:
                override["motion_scenario"] = scenario
            if checkpoint != "augmented":
                override["recovery_checkpoint"] = checkpoint
            if args.save_candidates:
                saved_candidates = [
                    dict(x, metrics=candidate_metrics(x)) for x in options
                ]
                candidate_scores = (x["metrics"] for x in saved_candidates)
                override["candidates"] = saved_candidates
            else:
                candidate_scores = map(candidate_metrics, options)
            pool = base_score[SUCCESS] or any(x[SUCCESS] for x in candidate_scores)
            if cache_digest is not None:
                override["native_cache_sha256"] = cache_digest
            out.write(
                json.dumps(
                    dict(
                        input=row,
                        method=method,
                        baseline=base_score,
                        final=score,
                        baseline_pose=original.tolist()
                        if original is not None
                        else None,
                        pose=final.tolist() if final is not None else None,
                        native_seconds=native_elapsed,
                        extra_seconds=extra,
                        extra_forwards=count[0],
                        replacement=selected,
                        pool_success=pool,
                        **override,
                    ),
                    allow_nan=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
