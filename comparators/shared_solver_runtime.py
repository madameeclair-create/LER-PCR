"""Shared-correspondence solver bindings for the four fixed comparators."""

from pathlib import Path
import sys
import types
import json
import subprocess
import tempfile

import numpy as np
import torch

from benchmark_common import ROOT, read


def solver_for(name):
    inventory = read(ROOT / "snapshot_inventory.json")
    if name == "SC2PCR":
        # Both projects call unrelated packages 'utils'; bind SC2 imports in isolation.
        previous = {
            k: v
            for k, v in sys.modules.items()
            if k == "common" or k == "utils" or k.startswith("utils.")
        }
        for key in previous:
            sys.modules.pop(key)
        package = types.ModuleType("utils")
        package.__path__ = [str(Path(inventory[name]["path"]) / "utils")]
        sys.modules["utils"] = package
        sys.path.insert(0, inventory[name]["path"])
        try:
            from SC2_PCR import Matcher
        finally:
            for key in list(sys.modules):
                if key == "common" or key == "utils" or key.startswith("utils."):
                    sys.modules.pop(key)
            sys.modules.update(previous)
            sys.path.remove(inventory[name]["path"])
        params = dict(
            inlier_threshold=0.1,
            num_node="all",
            use_mutual=False,
            d_thre=0.1,
            num_iterations=10,
            ratio=0.2,
            nms_radius=0.1,
            max_points=8000,
            k1=30,
            k2=20,
        )
        solver = Matcher(**params)

        def solve(corr):
            if len(corr) < 5:
                return None
            return solver.SC2_PCR(
                torch.from_numpy(corr[:, 3:].copy())[None],
                torch.from_numpy(corr[:, :3].copy())[None],
            )[0].numpy()
    elif name == "TEASER":
        sys.path.insert(0, str(ROOT / "build/teaser/python/teaserpp_python"))
        sys.path.insert(0, str(ROOT / "deps"))
        import _teaserpp as teaser
        import teaser_status

        assert read(ROOT / "teaser_status_build_audit.json")["passed"]
        p = teaser.RobustRegistrationSolver.Params()
        p.noise_bound = 0.1
        p.cbar2 = 1
        p.estimate_scaling = False
        p.rotation_estimation_algorithm = teaser.RotationEstimationAlgorithm.GNC_TLS
        p.rotation_gnc_factor = 1.4
        p.rotation_max_iterations = 100
        p.rotation_cost_threshold = 1e-12
        p.max_clique_time_limit = 30
        params = dict(
            parameters=str(p),
            minimum_correspondences=3,
            label="Fixed 30-second-capped indoor configuration; rotation cost threshold 1e-12, not all library defaults",
            solution_valid_read_from_original_CXX=True,
        )

        def solve(corr):
            if len(corr) < 3:
                return None
            solver = teaser.RobustRegistrationSolver(p)
            solver.solve(
                np.ascontiguousarray(corr[:, 3:].T, dtype=np.float64),
                np.ascontiguousarray(corr[:, :3].T, dtype=np.float64),
            )
            s = solver.getSolution()
            if not teaser_status.valid(s):
                return None
            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = s.rotation
            pose[:3, 3] = s.translation
            return pose
    elif name == "MAC_basic":
        sys.path.insert(0, str(ROOT / "deps"))
        from mac_adapter import make_solver

        assert read(ROOT / "mac_helper_equivalence.json")["passed"]
        solver = make_solver(accelerated=True)
        params = read(ROOT / "mac_adapter_audit.json")

        def solve(corr):
            if len(corr) < 3:
                return None
            return solver(corr)[0]
    elif name == "MAC_linux":
        from run_mac_linux import adapter_env, check_pose

        audit, environment = adapter_env()
        params = dict(
            label="Full official Linux C++ MAC core, explicit GT-free orchestration derivative",
            build_audit=audit,
            descriptor_profile="published indoor learned-correspondence branch (predator), not Predator feature extraction",
            added_clique_or_time_caps=False,
            GT_used_for_prediction=False,
        )
        temporary_root = Path(tempfile.gettempdir()) / "cast_mac_solver_tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)

        def solve(corr):
            solve.last_status = dict(
                status="not_completed", n_corr=len(corr), valid=False
            )
            if len(corr) < 3:
                solve.last_status["status"] = "insufficient_correspondences"
                return None
            with tempfile.TemporaryDirectory(
                prefix="shared_", dir=temporary_root
            ) as temporary:
                directory = Path(temporary)
                text = directory / "ref_src.txt"
                np.savetxt(text, corr, fmt="%.17g")
                result = subprocess.run(
                    [
                        audit["executable"],
                        str(text),
                        str(directory / "pose.txt"),
                        str(directory / "status.json"),
                    ],
                    env=environment,
                    cwd=directory,
                    capture_output=True,
                    text=True,
                )
                if result.returncode not in [0, 2]:
                    raise RuntimeError(result.stderr[-3000:] + result.stdout[-3000:])
                status = read(directory / "status.json")
                solve.last_status = status
                if result.returncode == 0 and status["status"] == "ok":
                    return check_pose(directory / "pose.txt").astype(np.float32)
                if status["status"] in [
                    "no_consensus",
                    "insufficient_correspondences",
                    "invalid_SE3",
                ]:
                    return None
                raise RuntimeError(
                    "MAC adapter failure: "
                    + json.dumps(status)
                    + " "
                    + result.stderr[-3000:]
                    + result.stdout[-3000:]
                )
    else:
        raise ValueError(name)
    return solve, params
