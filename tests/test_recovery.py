"""CPU tests of the public interfaces and the boundaries used in pose selection."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cast_final import three_views, xyz
from erasure_recovery import choose_translation_recovery, MAX_NATIVE_SUPPORT, recover
from pose_support import surplus
from tools import protocol, replay_case


class GeometryTests(unittest.TestCase):
    def test_early_exit_and_six_refits(self):
        points = np.random.default_rng(7).uniform(-1, 1, size=(1000, 3))
        true = np.eye(4)
        wrong = true.copy()
        wrong[0, 3] = 5
        calls = []

        def predict(reference, reduced, index):
            calls.append((index, len(reduced)))
            return true

        def run(pose):
            return recover(points, points, pose, predict, max_native_support=MAX_NATIVE_SUPPORT)

        self.assertEqual(run(None), [])
        self.assertEqual(run(true), [])
        self.assertFalse(calls)
        pose, selected = choose_translation_recovery(wrong, run(wrong))
        np.testing.assert_array_equal(pose, true)
        self.assertEqual(selected["agreement"], 6)
        self.assertEqual(calls, [(i, 820) for i in range(6)])

    def test_exact_limits(self):
        initial = np.eye(4)
        pose = initial.copy()
        pose[0, 3] = 0.20
        good = dict(pose=pose.tolist(), agreement=2, witnesses=2, heldout_baseline=0.18,
                    translation_change_m=0.20, rotation_change_deg=15.0, margin=0.0101)
        self.assertIs(choose_translation_recovery(initial, [good])[1], good)
        for changes in (dict(agreement=1), dict(witnesses=1), dict(heldout_baseline=0.181),
                        dict(translation_change_m=0.199), dict(rotation_change_deg=15.01),
                        dict(margin=0.01)):
            with self.subTest(changes=changes):
                self.assertEqual(choose_translation_recovery(initial, [{**good, **changes}])[1], None)

    def test_single_cell_gain_is_removed(self):
        margin, wins = surplus([np.array([0.5, 0]), np.array([0.6, 0])], [np.zeros(2)] * 2)
        self.assertEqual((margin, wins), (0, 1))

    def test_three_views_share_region(self):
        source = np.random.default_rng(11).normal(size=(200, 3)).astype(np.float32)
        v = three_views(source, 7, 0.15)
        d = np.linalg.norm(v["local_motion_25"] - source, axis=1)
        self.assertEqual(np.count_nonzero(d), 50)
        np.testing.assert_allclose(d[d > 0], 0.6, atol=1e-6)
        np.testing.assert_array_equal(v["drop_region_25"], source[d == 0])
        np.testing.assert_array_equal(v["baseline"], source)
        for bad in (np.empty((0, 3)), np.ones((4, 2)), [[0, 0, float("nan")]]):
            with self.assertRaises(ValueError):
                xyz(bad)

    def test_archived_case(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(replay_case.replay().shape, (4, 4))


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.paired = protocol.read_protocol()

    def test_full_cohort(self):
        m, p = self.manifest, self.paired
        for name, n in [("moved", 128), ("paired", 384), ("indoor", 21035),
                        ("hybrid", 4000), ("all", 25035)]:
            self.assertEqual(len(protocol.cohort(name, m, p)), n)

    def test_archived_counts(self):
        rows = protocol.archived(protocol.REFERENCE / "recovery.csv",
                                 ("baseline", "recovery"), self.manifest)
        counts, gain = protocol.summarize(rows, self.manifest, self.paired)
        self.assertEqual(counts, {"baseline": 291, "recovery": 293})
        self.assertAlmostEqual(gain["3DMatch"][0], 0.746294, places=6)
        self.assertAlmostEqual(gain["3DLoMatch"][0], 0.339644, places=6)
        others = protocol.archived(protocol.REFERENCE / "comparisons.csv",
                                   protocol.EXTERNAL, self.paired)
        self.assertEqual(sum(r["initial"] for r in others.values()), 285)
        self.assertEqual(sum(r["GeoTransformer"] for r in others.values()), 273)

    def test_success_is_strict(self):
        self.assertFalse(protocol.success(5, 0))
        self.assertFalse(protocol.success(0, .2))
        self.assertFalse(protocol.success("", ""))
        self.assertTrue(protocol.success(4.99, .199))
        with self.assertRaises(ValueError):
            protocol.success("nan", 0)

    def test_reject_duplicate_missing_and_incompatible_logs(self):
        idx = self.paired[0]
        record = {"method": "initial", "input": self.manifest[idx],
                  "final": {"valid": False, protocol.SUCCESS: False}}
        with TemporaryDirectory() as root:
            f = Path(root) / "new.jsonl"
            f.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertFalse(protocol.predictions([f], self.manifest, [idx])[idx]["initial"])
            with self.assertRaises(ValueError):
                protocol.predictions([f, f], self.manifest, [idx])
            with self.assertRaises(ValueError):
                protocol.predictions([f], self.manifest, self.paired)
            for change in ({"input": {**record["input"], "input_seed": -1}},
                           {"motion_scenario": "rotate15"}, {"recovery_checkpoint": "indoor"}):
                f.write_text(json.dumps({**record, **change}) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    protocol.predictions([f], self.manifest, [idx])


if __name__ == "__main__":
    unittest.main()
