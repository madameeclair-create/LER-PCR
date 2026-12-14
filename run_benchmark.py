"""Evaluate one frozen method on the registered indoor input manifest."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from cast_final import (
    CONDITIONS,
    ROOT,
    SOURCE,
    WEIGHTS,
    cast_model,
    configure,
    native_pose,
    seed,
    three_views,
)

BASELINES = ("SC2PCR", "TEASER", "MAC_linux", "MAC_basic", "GeoTransformer")


def metrics(pose, truth, covariance=None, native_xyz=None):
    if pose is None or pose.shape != (4, 4) or not np.isfinite(pose).all():
        return dict(valid=False, official_RR=False, success_5deg_20cm=False)
    from scipy.spatial.transform import Rotation

    cosine = (np.trace(pose[:3, :3].T @ truth[:3, :3]) - 1) / 2
    rre = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    rte = float(np.linalg.norm(pose[:3, 3] - truth[:3, 3]))
    rel = np.linalg.inv(truth) @ pose
    if native_xyz is not None:
        diff = native_xyz @ rel[:3, :3].T + rel[:3, 3] - native_xyz
        rmse = float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))
    else:
        quat = Rotation.from_matrix(rel[:3, :3]).as_quat()[:3].astype(np.float32)
        vector = np.concatenate((rel[:3, 3], quat)).astype(np.float32)
        rmse = float(np.sqrt(max(0.0, vector @ covariance @ vector / covariance[0, 0])))
    return dict(
        valid=True,
        rre_deg=rre,
        rte_m=rte,
        rmse=rmse,
        official_RR=rmse < 0.2,
        success_5deg_20cm=rre < 5 and rte < 0.2,
    )


class Inputs:
    def __init__(self, indoor, hybrid):
        self.datasets = {}
        self.hybrid = hybrid
        self.indoor = indoor

    def get(self, r):
        from data.indoor_data import IndoorTestDataset
        import open3d as o3d

        ds = r["dataset"]
        condition = r["condition"]
        index = r["parent"]
        if r["suite"] == "HybridMatch":
            if self.hybrid is None:
                raise ValueError("--hybrid is required for HybridMatch")
            folder = self.hybrid / "test" / ds / str(index)
            src = np.load(folder / "src.npy", allow_pickle=False).astype(np.float32)
            ref = np.load(
                folder / ("ref.npy" if condition == "animated" else "ref_wo_anim.npy"),
                allow_pickle=False,
            ).astype(np.float32)
            gt = np.load(folder / "relative_transform.npy", allow_pickle=False).astype(
                np.float32
            )

            def voxel(x):
                cloud = o3d.geometry.PointCloud()
                cloud.points = o3d.utility.Vector3dVector(x)
                return np.asarray(
                    cloud.voxel_down_sample(0.025).points, dtype=np.float32
                )

            a, b = voxel(src), voxel(ref)
            rng = np.random.RandomState(r["input_seed"])
            if len(a) >= 30000:
                a = a[rng.choice(len(a), 30000, replace=False)]
            if len(b) >= 30000:
                b = b[rng.choice(len(b), 30000, replace=False)]
            return b, a, gt, None, src
        if self.indoor is None:
            raise ValueError("--indoor is required for 3DMatch / 3DLoMatch")
        if ds not in self.datasets:
            self.datasets[ds] = IndoorTestDataset(
                str(self.indoor),
                ds,
                30000,
                0.025,
                str(SOURCE / "data/3dmatch_list"),
                True,
            )
        np.random.seed(1 + index)
        ref, src, gt, cov = (x.numpy() for x in self.datasets[ds][index])
        if condition != "baseline":
            src = three_views(src, index, 0.15)[condition]
        return ref, src, gt, cov, None


class SharedSolver:
    def __init__(self, method):
        self.model, _ = cast_model(WEIGHTS / "cast_initial.pth.tar")
        sys.path.insert(0, str(ROOT / "comparators"))
        from models.regional.solver import RegionalRegistration
        from fast_diagnosis import install
        from shared_solver_runtime import solver_for

        install(RegionalRegistration)
        self.solve, _ = solver_for(method)

    def __call__(self, ref, src, rng_seed):
        import torch
        from models.utils import apply_transform
        from models.regional.config import RegionalConfig
        from models.regional.solver import RegionalRegistration, generate_hypotheses

        model = self.model
        preprocess, backbone = model.preprocess, model.backbone.forward
        settings = dict(
            hypotheses=128,
            local_hypotheses=24,
            refine_top=4,
            refine_iterations=3,
            deletion_budget=1,
            region_size=0.6,
            exclusion_radius=0.9,
            compatibility_sigma=0.1,
            inlier_radius=0.1,
            equivalent_translation=0.1,
            equivalent_rotation_deg=2.0,
            random_seed=rng_seed,
        )

        def snapshot(points):
            seed(rng_seed)
            h = preprocess(torch.as_tensor(points, device="cuda"))
            return h, backbone(*h)

        with torch.no_grad():
            rh, rf = snapshot(ref)
            sh, sf = snapshot(src)
            lookup = {rh[0][0].data_ptr(): (rh, rf), sh[0][0].data_ptr(): (sh, sf)}
            model.preprocess = lambda p: lookup[p.data_ptr()][0]
            model.backbone.forward = lambda points, *unused: [
                x.clone() for x in lookup[points[0].data_ptr()][1]
            ]
            ref_desc, src_desc = model.descriptor(rf[0]), model.descriptor(sf[0])
            seed(rng_seed)
            try:
                model.configure_regional(RegionalConfig.from_dict(settings))
                output = model(
                    rh[0][0][None], sh[0][0][None], gt_transform=None, use_gt_mask=False
                )
            finally:
                model.preprocess, model.backbone.forward = preprocess, backbone
            c = output["corres"]
            conf = output["corr_confidence"].reshape(-1)
            moving, fixed = c[:, 3:], c[:, :3]
            bank = generate_hypotheses(
                moving,
                fixed,
                RegionalConfig.from_dict(
                    {**settings, "backend": "region", "guard_fine_refinement": False}
                ),
            )
            seed(rng_seed)
            pose = self.solve(c.cpu().numpy())
            if pose is None:
                return None
            coarse = torch.as_tensor(np.asarray(pose, dtype=np.float32), device="cuda")
            aligned = apply_transform(moving, coarse)
            coarse_conf = conf * (
                (aligned - fixed).norm(dim=-1) < model.local_matching_radius
            ).to(conf.dtype)
            aligned_fine = apply_transform(sh[0][1], coarse)
            fine_ref, fine_conf = model.fine_matching(
                rh[0][1], aligned_fine, ref_desc, src_desc
            )
            solver = RegionalRegistration(
                RegionalConfig.from_dict(
                    {**settings, "backend": "point", "guard_fine_refinement": False}
                )
            )
            solver.trace_enabled = True
            final, diag = solver.refine(
                torch.cat([aligned, aligned_fine]),
                torch.cat([fixed, fine_ref]),
                torch.cat([coarse_conf, fine_conf.reshape(-1)]),
                moving,
                fixed,
                conf,
                coarse,
                bank,
            )
            return final.cpu().numpy() if diag["valid"] else None


class GeoTransformer:
    def __init__(self):
        import os
        import torch

        runtime = Path(
            os.environ.get("CAST_BASELINE_RUNTIME", ROOT / "comparators")
        ).resolve()
        folder = next((runtime / "snapshots").glob("GeoTransformer-*"))
        exp = (
            folder
            / "experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"
        )
        sys.path[:0] = [str(exp), str(folder)]
        import geotransformer

        geotransformer.__path__.append(
            str(runtime / "frontend_lib/GeoTransformer/geotransformer")
        )
        from config import make_cfg
        from model import create_model
        from geotransformer.utils.data import registration_collate_fn_stack_mode
        from geotransformer.utils.torch import to_cuda

        self.collate = registration_collate_fn_stack_mode
        self.to_cuda = to_cuda
        self.cfg = make_cfg()
        self.model = create_model(self.cfg).cuda().eval()
        self.model.load_state_dict(
            torch.load(
                Path(
                    os.environ.get(
                        "GEOTRANSFORMER_WEIGHT", WEIGHTS / "geotransformer.pth.tar"
                    )
                ),
                map_location="cpu",
                weights_only=True,
            )["model"],
            strict=True,
        )

    def __call__(self, ref, src, rng_seed):
        import torch

        seed(rng_seed, set_open3d=False)
        data = dict(
            ref_points=ref,
            src_points=src,
            ref_feats=np.ones_like(ref[:, :1]),
            src_feats=np.ones_like(src[:, :1]),
            transform=np.eye(4, dtype=np.float32),
        )
        cfg = self.cfg.backbone
        with torch.no_grad():
            x = self.collate(
                [data],
                cfg.num_stages,
                cfg.init_voxel_size,
                cfg.init_radius,
                [38, 36, 36, 38],
            )
            r = self.model(self.to_cuda(x))
            return r["estimated_transform"].cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method",
        choices=("augmented_cast", "cast_without_finetuning", *BASELINES),
        default="augmented_cast",
    )
    p.add_argument("--indoor", type=Path)
    p.add_argument("--hybrid", type=Path)
    p.add_argument("--suite", choices=("static", "dynamic", "HybridMatch"))
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    configure()
    sys.path.insert(0, str(SOURCE))
    if a.method == "GeoTransformer":
        predict = GeoTransformer()
    elif a.method in BASELINES:
        predict = SharedSolver(a.method)
    else:
        model, _ = cast_model(
            WEIGHTS
            / (
                "augmented_cast.pt"
                if a.method == "augmented_cast"
                else "cast_initial.pth.tar"
            )
        )
        predict = lambda ref, src, s: native_pose(model, ref, src, s)
    data = Inputs(a.indoor, a.hybrid)
    lookup = set(a.ids) if a.ids is not None else None
    with (
        a.output.open("x", encoding="utf-8") as out,
        (ROOT / "config/test_inputs.jsonl").open() as f,
    ):
        for line in f:
            r = json.loads(line)
            if lookup is not None and r["id"] not in lookup:
                continue
            if a.suite and r["suite"] != a.suite:
                continue
            if r["suite"] == "HybridMatch" and (
                a.method in BASELINES or a.hybrid is None
            ):
                continue
            if r["suite"] != "HybridMatch" and a.indoor is None:
                continue
            ref, src, gt, cov, native_xyz = data.get(r)
            rng_seed = r["input_seed"]
            if a.method in BASELINES:
                rng_seed = (
                    r["parent"]
                    + r["seed"]
                    + (
                        1279
                        if a.method == "GeoTransformer"
                        and r["suite"] == "dynamic"
                        and r["dataset"] == "3DLoMatch"
                        else 0
                    )
                )
            try:
                pose = predict(ref, src, rng_seed)
                error = None
            except RuntimeError as exc:
                pose = None
                error = str(exc)
            values = metrics(pose, gt, cov, native_xyz)
            score = {
                k: r[k]
                for k in (
                    "id",
                    "suite",
                    "dataset",
                    "parent",
                    "scene",
                    "condition",
                    "seed",
                )
            }
            out.write(
                json.dumps(
                    {**score, **values, "method": a.method, "runtime_error": error},
                    allow_nan=False,
                )
                + "\n"
            )
            out.flush()


if __name__ == "__main__":
    main()
