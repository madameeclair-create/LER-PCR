"""Match the voxel pooling backend used for the reported evaluations."""

import collections
import collections.abc


def configure_voxel_backend():
    # MinkowskiEngine 0.5.4 still references the pre-Python-3.10 alias.
    if not hasattr(collections, "Sequence"):
        collections.Sequence = collections.abc.Sequence
    from models import utils

    if getattr(utils.grid_subsample_gpu, "_cpu_sparse", False):
        return
    sparse_average = utils.grid_subsample_gpu

    def pool(points, lengths, size):
        samples, counts = sparse_average(points.cpu(), lengths.cpu(), size)
        return samples.to(points.device), counts.to(points.device)

    pool._cpu_sparse = True
    utils.grid_subsample_gpu = pool
