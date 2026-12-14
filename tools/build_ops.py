"""Build the unmodified PyTorch3D 0.7.9 kernels used by CAST against local CUDA Torch."""

from pathlib import Path
from torch.utils.cpp_extension import load

from argparse import ArgumentParser

parser = ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--build", type=Path, required=True)
args = parser.parse_args()
source = args.source.resolve() / "pytorch3d/csrc"
args.build.mkdir(parents=True, exist_ok=True)
binding = args.build.resolve() / "bindings.cpp"
binding.write_text("""
#include "ball_query/ball_query.h"
#include "knn/knn.h"
#include "packed_to_padded_tensor/packed_to_padded_tensor.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("packed_to_padded", &PackedToPadded);
  m.def("padded_to_packed", &PaddedToPacked);
  m.def("knn_points_idx", &KNearestNeighborIdx);
  m.def("knn_points_backward", &KNearestNeighborBackward);
  m.def("ball_query", &BallQuery);
}
""")
kernels = [
    p
    for name in ("ball_query", "knn", "packed_to_padded_tensor")
    for p in (source / name).iterdir()
    if p.suffix in {".cpp", ".cu"}
]
load(
    "_C",
    sources=list(map(str, [binding, *sorted(kernels)])),
    extra_include_paths=[str(source)],
    extra_cflags=["-O2", "-DWITH_CUDA"],
    extra_cuda_cflags=["-O2", "-DWITH_CUDA"],
    build_directory=str(binding.parent),
    verbose=True,
)
