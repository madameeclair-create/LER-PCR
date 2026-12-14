"""CPU check of weak-support recovery and the strong-support early exit."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erasure_recovery import MAX_NATIVE_SUPPORT, choose_translation_recovery, recover


def main():
    ref = np.random.default_rng(7).uniform(-1, 1, size=(1000, 3))
    true_pose = np.eye(4)
    wrong_pose = np.eye(4)
    wrong_pose[0, 3] = 5
    calls = []

    def predict(reference, reduced, index):
        calls.append((index, len(reduced)))
        return true_pose

    options = recover(
        ref, ref, wrong_pose, predict, max_native_support=MAX_NATIVE_SUPPORT
    )
    final, selected = choose_translation_recovery(wrong_pose, options)
    np.testing.assert_array_equal(final, true_pose)
    assert selected["agreement"] == 6 and calls == [(i, 820) for i in range(6)]
    options = recover(
        ref, ref, true_pose, predict, max_native_support=MAX_NATIVE_SUPPORT
    )
    assert not options and len(calls) == 6
    assert choose_translation_recovery(true_pose, options)[1] is None
    print("Recovered the translated pose. Skipped all six refits on the aligned pair.")


if __name__ == "__main__":
    main()
