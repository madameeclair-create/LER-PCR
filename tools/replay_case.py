"""Replay the pose selection for indoor input 18783. Optionally recompute its support."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from erasure_recovery import choose_translation_recovery
from geometry_verification import GeometryWitness
from pose_support import mass, pose_distance, surplus


def ground_truth(scene):
    folder = ROOT / "cast/data/3dmatch_list/benchmark/3DLoMatch" / scene
    lines = (folder / "gt.log").read_text(encoding="ascii").splitlines()
    for i in range(0, len(lines), 5):
        if lines[i].split()[:2] == ["36", "39"]:
            return np.array([row.split() for row in lines[i+1:i+5]], dtype=np.float32)
    raise ValueError("Ground truth for fragments 36 and 39 was not found")


def verify_support(pair, original, candidates):
    with np.load(pair, allow_pickle=False) as z:
        witness = GeometryWitness(z["src_points"], z["ref_points"])
    def support(pose):
        return witness.regional_support(witness.observations(pose))
    base = support(original)
    for candidate in candidates:
        challenger = support(np.asarray(candidate["pose"]))
        gain, wins = surplus(challenger, base)
        np.testing.assert_allclose([mass(base), gain, wins],
                                   [candidate["heldout_baseline"], candidate["margin"],
                                    candidate["witnesses"]], atol=1e-5, rtol=0)
    print("Recomputed both support comparisons from the supplied clouds.")


def replay(pair=None):
    case = json.loads((ROOT / "benchmarks/case-18783.json").read_text(encoding="utf-8"))
    original, candidates = np.array(case["initial"]), case["candidates"]
    angle, distance = pose_distance(*[np.asarray(c["pose"]) for c in candidates])
    if angle >= 5 or distance >= 0.2:
        raise ValueError("Expected a recurrent pose in the archived proposals")
    if pair is not None:
        verify_support(pair, original, candidates)
    final, selected = choose_translation_recovery(original, candidates)
    if selected is None or selected["erasure"] != 3:
        raise ValueError("The archived proposals should select trial 4")
    # Compare with the reference transform only after the selection is complete.
    gt = ground_truth(case["input"]["scene"])
    before, after = (pose_distance(t, gt)[1] for t in (original, final))
    np.testing.assert_array_equal(np.round([before, after], 3), [0.737, 0.031])
    print(f"Archived proposals 4 and 5 differ by {angle:.3f} deg / {distance:.3f} m.")
    print(f"Selected trial 4. Support {selected['heldout_baseline']:.3f}, "
          f"trimmed gain {selected['margin']:.3f}.")
    print(f"Translation error: {before:.3f} m -> {after:.3f} m.")
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, help="Optional NPZ exported for input 18783")
    replay(parser.parse_args().pair)
