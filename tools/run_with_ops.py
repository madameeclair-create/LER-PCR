"""Run a registration command with a minimal PyTorch3D ops build."""

from pathlib import Path
from types import ModuleType
import importlib.util
import runpy
import sys

import torch

from argparse import ArgumentParser, REMAINDER

parser = ArgumentParser(description=__doc__)
parser.add_argument(
    "--source", type=Path, required=True, help="PyTorch3D source checkout"
)
parser.add_argument("--extension", type=Path, required=True, help="Compiled _C.so")
parser.add_argument("script", type=Path)
parser.add_argument("arguments", nargs=REMAINDER)
args = parser.parse_args()
sys.path.insert(0, str(args.source.resolve()))
import pytorch3d

spec = importlib.util.spec_from_file_location("pytorch3d._C", args.extension.resolve())
extension = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = extension
spec.loader.exec_module(extension)
pytorch3d._C = extension

# Expose only the upstream Python wrappers backed by the compiled kernels.
ops = ModuleType("pytorch3d.ops")
ops.__path__ = [str(Path(pytorch3d.__file__).parent / "ops")]
sys.modules[ops.__name__] = ops
pytorch3d.ops = ops
from pytorch3d.ops.knn import knn_points, knn_gather
from pytorch3d.ops.ball_query import ball_query
from pytorch3d.ops.packed_to_padded import packed_to_padded

ops.knn_points = knn_points
ops.knn_gather = knn_gather
ops.ball_query = ball_query
ops.packed_to_padded = packed_to_padded


script = args.script.resolve()
sys.argv = [str(script), *args.arguments]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
