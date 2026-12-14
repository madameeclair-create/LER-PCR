"""Augmented CAST: training and inference for a single final model."""

import argparse
import ast
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "cast"
WEIGHTS = Path(os.environ.get("POSE_WEIGHTS", ROOT / "weights")).expanduser().resolve()
CONDITIONS = ("baseline", "drop_region_25", "local_motion_25")
TRAINABLE = ("transformer.", "out_proj.", "overlap_head.")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def xyz(value):
    x = np.asarray(value, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("XYZ must be a finite, nonempty N x 3 array")
    return x


def three_views(source, index, radius):
    """Delete or translate the same source-only region; background GT is unchanged."""
    source = xyz(source)
    centered = source - np.median(source, axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    ids = np.argsort(centered @ axes[index % 3])[: max(1, len(source) // 4)]
    keep = np.ones(len(source), dtype=bool)
    keep[ids] = False
    moved = source.copy()
    moved[ids] += 4 * radius * axes[(index + 1) % 3]
    return dict(baseline=source, drop_region_25=source[keep], local_motion_25=moved)


class Attributes(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def attributes(obj):
    return Attributes(
        {
            key: attributes(value) if isinstance(value, dict) else value
            for key, value in obj.items()
        }
    )


def seed(n, set_open3d=True):
    import torch

    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)
    if set_open3d:
        import open3d as o3d

        o3d.utility.random.seed(n)


def configure():
    import torch

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def cast_model(weight):
    import torch

    sys.path.insert(0, str(SOURCE))
    from runtime_support import configure_voxel_backend

    configure_voxel_backend()
    from models.models.cast import CAST

    cfg = attributes(read(SOURCE / "config/3dmatch.json"))
    model = CAST(cfg.model).cuda().eval()
    model.load_state_dict(
        torch.load(weight, map_location="cpu", weights_only=True)["model"], strict=True
    )
    return model, cfg


def native_pose(model, reference, source, rng_seed):
    import torch

    seed(rng_seed)
    with torch.no_grad():
        output = model(
            torch.as_tensor(xyz(reference), device="cuda")[None],
            torch.as_tensor(xyz(source), device="cuda")[None],
            gt_transform=None,
            use_gt_mask=False,
        )
    pose = output["refined_transform"].cpu().numpy()
    return pose if pose.shape == (4, 4) and np.isfinite(pose).all() else None


def training_functions(cfg):
    import torch
    from engine.three_view_loss import OverallLoss
    from models.utils import apply_transform

    loss = OverallLoss(cfg.loss).cuda()
    file = SOURCE / "models/models/cast.py"
    tree = ast.parse(file.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CAST")
    method = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"
    )
    for i, n in enumerate(method.body):
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Subscript)
            and isinstance(t.slice, ast.Constant)
            and t.slice.value == "coarse_matching_scores"
            for t in n.targets
        ):
            break
    else:
        raise RuntimeError("Cannot locate CAST interaction output")
    method.body = method.body[: i + 1] + [
        ast.Return(value=ast.Name(id="output_dict", ctx=ast.Load()))
    ]
    env = {"torch": torch, "apply_transform": apply_transform}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
            str(file),
            "exec",
        ),
        env,
    )
    return loss, env["forward"]


def train(data, output):
    import torch

    if output.exists():
        raise FileExistsError(output)
    plan = read(ROOT / "config/training.json")
    n0 = plan["training_seed"]
    configure()
    seed(n0)
    model, cfg = cast_model(WEIGHTS / "cast_initial.pth.tar")
    from data.indoor_data import IndoorDataset

    dataset = IndoorDataset(
        str(data),
        "train",
        cfg.data.npoints,
        cfg.data.voxel_size,
        str(SOURCE / "data/3dmatch_list"),
        0,
    )
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(TRAINABLE))
    model.train()
    for name, child in model.named_children():
        if not (name + ".").startswith(TRAINABLE):
            child.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=plan["learning_rate"], weight_decay=plan["weight_decay"]
    )
    loss, prefix = training_functions(cfg)
    preprocess, backbone = model.preprocess, model.backbone.forward
    for epoch in range(1, plan["epochs"] + 1):
        order = np.random.default_rng(n0 + epoch).permutation(plan["fit_parents"])
        for pos, pair in enumerate(order, 1):
            pair = int(pair)
            seed(1 + pair)
            ref, src, gt = dataset[pair]
            views = three_views(src.numpy(), pair, cfg.model.local_matching_radius)
            seed(11 + pair)
            hierarchy = []
            features = []
            with torch.no_grad():
                for v in (ref.numpy(), *(views[c] for c in CONDITIONS)):
                    h = preprocess(torch.as_tensor(v, device="cuda"))
                    hierarchy.append(h)
                    features.append(backbone(*h))
            lookup = {h[0][0].data_ptr(): i for i, h in enumerate(hierarchy)}
            model.preprocess = lambda p: hierarchy[lookup[p.data_ptr()]]

            def frozen(points, *unused):
                v = features[lookup[points[0].data_ptr()]]
                return type(v)(x.clone() for x in v)

            model.backbone.forward = frozen
            seed(n0 + epoch * 100000 + pair)
            opt.zero_grad(set_to_none=True)
            values = []
            for h in hierarchy[1:]:
                result = prefix(
                    model,
                    hierarchy[0][0][0][None],
                    h[0][0][None],
                    gt_transform=gt.cuda()[None],
                    use_gt_mask=False,
                )
                spot, coarse = loss.spot_matching_loss(result)
                values.append(
                    loss.weight_feat_loss * coarse + loss.weight_spot_loss * spot
                )
            score = torch.stack(values).mean()
            score.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, plan["gradient_clip"])
            if not torch.isfinite(norm):
                raise FloatingPointError("Non-finite gradient")
            opt.step()
            if pos % 20 == 0:
                print(
                    json.dumps(dict(epoch=epoch, step=pos, loss=float(score.detach()))),
                    flush=True,
                )
    torch.save(
        {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, output
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    a = sub.add_parser("predict")
    a.add_argument("--input", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--seed", type=int, default=11)
    a = sub.add_parser("train")
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.task == "train":
        return train(a.data.resolve(), a.output.resolve())
    configure()
    model, _ = cast_model(WEIGHTS / "augmented_cast.pt")
    with np.load(a.input, allow_pickle=False) as z:
        pose = native_pose(model, z["ref_points"], z["src_points"], a.seed)
    a.output.write_text(
        json.dumps(
            dict(
                valid=pose is not None,
                source_to_reference=pose.tolist() if pose is not None else None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
