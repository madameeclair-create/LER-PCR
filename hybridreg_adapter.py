"""Adapter to the published HybridReg model, scored by the common manifest."""

from pathlib import Path
import sys
import os

import numpy as np
import torch


class HybridReg:
    def __init__(self, runtime):
        root = Path(runtime).resolve()
        source = root / "hybridreg-release-src"
        experiment = source / "experiments/hybridmatch"
        sys.path[:0] = [str(experiment), str(source)]
        import geotransformer

        geotransformer.__path__.append(str(root / "hybridreg-extension/geotransformer"))
        from config import make_cfg
        from model import create_model
        from geotransformer.utils.data import registration_collate_fn_stack_mode
        from geotransformer.utils.torch import to_cuda

        self.collate, self.to_cuda = registration_collate_fn_stack_mode, to_cuda
        weights = (
            [Path(os.environ["HYBRIDREG_WEIGHT"])]
            if "HYBRIDREG_WEIGHT" in os.environ
            else list((root / "hybridreg-weights").rglob("best.pth.tar"))
        )
        if len(weights) != 1:
            raise FileNotFoundError(
                "Missing or ambiguous official HybridReg checkpoint"
            )
        self.cfg = make_cfg()
        torch.manual_seed(0)
        model = create_model(self.cfg).cuda()
        state = torch.load(weights[0], map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state, strict=True)
        print("HybridReg checkpoint loaded", weights[0], flush=True)
        self.model = model.eval()

    def __call__(self, reference, source, seed):
        torch.manual_seed(seed)
        cfg = self.cfg.backbone
        data = dict(
            ref_points=reference,
            src_points=source,
            ref_feats=np.ones_like(reference[:, :1]),
            src_feats=np.ones_like(source[:, :1]),
            transform=np.eye(4, dtype=np.float32),
        )
        with torch.no_grad():
            stack = self.collate(
                [data],
                cfg.num_stages,
                cfg.init_voxel_size,
                cfg.init_radius,
                [38, 36, 36, 38],
            )
            return self.model(self.to_cuda(stack))["estimated_transform"].cpu().numpy()
