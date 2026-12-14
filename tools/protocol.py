"""Generate input lists, replay archived scores, or score new prediction logs on CPU."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
REFERENCE = ROOT / "benchmarks"
EXTERNAL = ("initial", "GeoTransformer", "SC2PCR", "TEASER", "MAC_basic", "MAC_linux")
LABELS = {"initial": "Released CAST", "recovery": "Recovery"}
SUCCESS = "success_5deg_20cm"
COHORTS = ("paired", "moved", "indoor", "hybrid", "all")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_protocol():
    manifest = {}
    with (CONFIG / "test_inputs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            idx = item["id"]
            check(idx not in manifest, f"Repeated manifest ID {idx}")
            manifest[idx] = item
    check(set(manifest) == set(range(25035)), "Unexpected test IDs")
    paired = [int(i) for i in (CONFIG / "paired-384.txt").read_text().split()]
    check(len(paired) == len(set(paired)) == 384, "Invalid paired ID list")
    parents = defaultdict(set)
    for idx in paired:
        r = manifest[idx]
        check(r["suite"] == "dynamic", f"Expected a dynamic input at {idx}")
        parents[r["dataset"], r["scene"], r["parent"], r["seed"]].add(r["condition"])
    conditions = {"baseline", "drop_region_25", "local_motion_25"}
    check(len(parents) == 128 and all(v == conditions for v in parents.values()),
          "Expected 128 matched triplets")
    return manifest, paired


def cohort(name, manifest, paired):
    if name == "paired":
        return paired
    if name == "moved":
        return [i for i in paired if manifest[i]["condition"] == "local_motion_25"]
    if name == "all":
        return list(manifest)
    check(name in ("indoor", "hybrid"), f"Unknown cohort {name}")
    return [i for i, r in manifest.items() if (r["suite"] == "HybridMatch") == (name == "hybrid")]


def success(angle, distance):
    # Missing error pairs denote invalid predictions and count as failures.
    if angle == "" and distance == "":
        return False
    a, d = float(angle), float(distance)
    check(math.isfinite(a) and math.isfinite(d) and min(a, d) >= 0, "Invalid errors")
    return a < 5.0 and d < 0.20


def from_log(score):
    check(type(score["valid"]) is bool, "Expected a boolean validity field")
    ok = score["valid"] and success(score["rre_deg"], score["rte_m"])
    check(ok == score[SUCCESS], "Success flag disagrees with errors")
    return ok


def check_ids(rows, expected):
    missing, extra = set(expected) - rows.keys(), rows.keys() - set(expected)
    check(not missing and not extra,
          f"Unexpected cohort. Missing {len(missing)} IDs, extra {len(extra)} IDs")


def archived(path, methods, expected):
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["id"])
            check(idx not in rows, f"Duplicate reference ID {idx}")
            rows[idx] = {m: success(row[m + "_rre_deg"], row[m + "_rte_m"]) for m in methods}
    check_ids(rows, expected)
    return rows


def predictions(paths, manifest, expected):
    rows, method = {}, None
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                idx = r["input"]["id"]
                check(idx not in rows, f"Duplicate prediction ID {idx}")
                check(manifest.get(idx) == r["input"], f"Input metadata mismatch at {idx}")
                check(r.get("motion_scenario") is None and r.get("translation_distance_m") is None
                      and r.get("recovery_checkpoint", "augmented") == "augmented",
                      "This summary supports only the default motion and checkpoint")
                if method is None:
                    method = r["method"]
                check(method in ("recovery", *EXTERNAL, "HybridReg") and method == r["method"],
                      f"Mixed or unsupported methods at {idx}")
                rows[idx] = {method: from_log(r["final"])}
                if method == "recovery":
                    rows[idx]["baseline"] = from_log(r["baseline"])
    check_ids(rows, expected)
    return rows


def gains(manifest, rows):
    buckets = defaultdict(lambda: defaultdict(list))
    for idx, result in rows.items():
        r = manifest[idx]
        if r["suite"] == "dynamic" and r["condition"] == "local_motion_25":
            buckets[r["dataset"]][r["scene"]].append(int(result["recovery"]) - int(result["baseline"]))
    result = {}
    for dataset, n in (("3DMatch", 2558), ("3DLoMatch", 3452)):
        groups = buckets[dataset]
        values = [delta for group in groups.values() for delta in group]
        check(len(groups) == 8 and len(values) == n, f"Incomplete scenes for {dataset}")
        result[dataset] = (100 * mean(mean(g) for g in groups.values()),
                           values.count(1), values.count(-1))
    return result


def summarize(rows, manifest, paired):
    methods = list(next(iter(rows.values())))
    totals = {}
    if set(paired) <= rows.keys():
        for method in methods:
            totals[method] = sum(rows[i][method] for i in paired)
    if {"baseline", "recovery"} <= set(methods) and len(rows) >= 21035:
        scene = gains(manifest, rows)
    else:
        scene = {}
    return totals, scene


def report(args):
    manifest, paired = read_protocol()
    if args.action == "ids":
        ids = cohort(args.group, manifest, paired)
        with args.output.open("x", encoding="ascii", newline="\n") as f:
            f.writelines(f"{idx}\n" for idx in ids)
        print(f"Wrote {len(ids)} IDs to {args.output}")
        return
    if args.action == "reference":
        rows = archived(REFERENCE / "recovery.csv", ("baseline", "recovery"), manifest)
        others = archived(REFERENCE / "comparisons.csv", EXTERNAL, paired)
        totals, scene = summarize(rows, manifest, paired)
        totals.update(summarize(others, manifest, paired)[0])
        check(totals == {"baseline": 291, "recovery": 293, "initial": 285, "GeoTransformer": 273,
                         "SC2PCR": 282, "TEASER": 271, "MAC_basic": 285, "MAC_linux": 280},
              "Reference counts changed")
        check({k: round(v[0], 2) for k, v in scene.items()} == {"3DMatch": 0.75, "3DLoMatch": 0.34},
              "Scene-weighted gains changed")
        print("Archived errors | 25,035 recovery inputs | 384 paired comparisons")
    else:
        expected = cohort(args.group, manifest, paired)
        rows = predictions(args.paths, manifest, expected)
        totals, scene = summarize(rows, manifest, paired)
        print(f"New prediction logs | {len(rows):,} inputs | {args.group}")
    if totals:
        print("\nPaired indoor success (RRE < 5 deg and RTE < 0.20 m)")
        for name, value in totals.items():
            label = LABELS.get(name, "Fine-tuned CAST" if name == "baseline" else name)
            print(f"  {label:18} {value:3}/384")
    if scene:
        print("\nLocal translation | equal scene weights | recovery minus fine-tuned CAST")
        for dataset, (value, rescued, lost) in scene.items():
            print(f"  {dataset:12} {value:+.6f} pp   {rescued} rescued, {lost} regressed")
    if not totals or len(rows) != len(paired):
        print("\nObserved counts by suite and condition (unweighted)")
        grouped = defaultdict(list)
        for idx, value in rows.items():
            r = manifest[idx]
            grouped[r["suite"], r["dataset"], r["condition"]].append(value)
        for key, group in sorted(grouped.items()):
            stats = [f"{k} {sum(g[k] for g in group)}/{len(group)}" for k in group[0]]
            print("  " + " / ".join(key) + "    " + ", ".join(stats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("reference", help="Recalculate results from the supplied error tables")
    a = sub.add_parser("ids", help="Write the selected input IDs to a new file")
    a.add_argument("group", choices=COHORTS)
    a.add_argument("output", type=Path)
    a = sub.add_parser("score", help="Summarize new run_final_benchmark.py JSONL files")
    a.add_argument("group", choices=COHORTS)
    a.add_argument("paths", nargs="+", type=Path)
    try:
        report(p.parse_args())
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
