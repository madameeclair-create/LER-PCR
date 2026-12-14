"""Torch-only geometry. All transforms map source -> reference."""
import torch


def check_correspondences(src, ref, weight=None):
    if src.ndim != 2 or src.shape[-1] != 3 or ref.shape != src.shape:
        raise ValueError('src/ref must both be (N,3) in corresponding order')
    if not src.is_floating_point() or not ref.is_floating_point():
        raise TypeError('Coordinates must be floating point')
    if src.device != ref.device or src.dtype != ref.dtype:
        raise ValueError('src/ref must have identical device and dtype')
    if not torch.isfinite(src).all() or not torch.isfinite(ref).all():
        raise ValueError('Nonfinite coordinates')
    if weight is not None:
        if weight.numel() != len(src):
            raise ValueError('Expected one weight per correspondence')
        if not torch.isfinite(weight).all() or (weight < 0).any():
            raise ValueError('Weights must be finite and nonnegative')


def apply_pose(points, pose):
    return points @ pose[..., :3, :3].transpose(-1, -2) + pose[..., :3, 3].unsqueeze(-2)


def inverse_pose(pose):
    out = torch.zeros_like(pose)
    out[..., :3, :3] = pose[..., :3, :3].transpose(-1, -2)
    out[..., :3, 3] = -(out[..., :3, :3] @ pose[..., :3, 3, None]).squeeze(-1)
    out[..., 3, 3] = 1
    return out


def weighted_kabsch(src, ref, weights):
    """Batched proper rigid fit; return (pose, identifiable).

    Three noncollinear pairs suffice. Planar point-to-point geometry is NOT
    automatically degenerate. Float64 is used for the small covariance SVD.
    """
    single = src.ndim == 2
    if single:
        src, ref, weights = src[None], ref[None], weights.reshape(1, -1)
    if src.ndim != 3 or src.shape != ref.shape or src.shape[-1] != 3:
        raise ValueError('Expected matching (N,3) or (B,N,3) tensors')
    if weights.shape != src.shape[:2]:
        raise ValueError('Weight shape mismatch')
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid weights')
    if not torch.isfinite(src).all() or not torch.isfinite(ref).all():
        raise ValueError('Nonfinite coordinates')
    x, y, w = src.double(), ref.double(), weights.double()
    total = w.sum(-1, keepdim=True)
    normalized = w / total.clamp_min(1e-15)
    cx = (x * normalized[..., None]).sum(-2)
    cy = (y * normalized[..., None]).sum(-2)
    cov = (x - cx[:, None]).transpose(-1, -2) @ ((y - cy[:, None]) * normalized[..., None])
    u, s, vh = torch.linalg.svd(cov, full_matrices=False)
    v = vh.transpose(-1, -2)
    sign = torch.linalg.det(v @ u.transpose(-1, -2))
    diag = torch.ones((len(x), 3), device=x.device, dtype=x.dtype)
    diag[:, 2] = torch.where(sign < 0, -1., 1.)
    r = (v * diag[:, None, :]) @ u.transpose(-1, -2)
    t = cy - (r @ cx[..., None]).squeeze(-1)
    pose = torch.eye(4, device=x.device, dtype=x.dtype).repeat(len(x), 1, 1)
    pose[:, :3, :3], pose[:, :3, 3] = r, t
    valid = ((w > 0).sum(-1) >= 3) & (total.squeeze(-1) > 1e-15)
    valid &= (s[:, 0] > 1e-14) & (s[:, 1] > s[:, 0] * 1e-7)
    pose = pose.to(src.dtype)
    return (pose[0], valid[0]) if single else (pose, valid)


@torch.no_grad()
def voxel_groups(points, cell_size):
    """Fixed-origin metric cells. Not exactly rotation/translation invariant.

    IDs group points within a cloud; they are NOT cross-cloud region matches.
    Set scale on development data, not from evaluation labels.
    """
    if cell_size <= 0:
        raise ValueError('cell_size must be positive')
    if len(points) == 0:
        return torch.empty(0, device=points.device, dtype=torch.long), points.new_empty(0)
    _, labels, counts = torch.unique(torch.floor(points / cell_size).long(), dim=0,
                                    sorted=True, return_inverse=True, return_counts=True)
    return labels, counts.to(points.dtype)


def region_normalized_weights(confidence, labels):
    """Each positive-confidence cell has total mass 1/G.

    Normalize BEFORE residual gating; never grant a cell's full mass anew to a
    lone surviving point in each IRLS iteration. Zero-confidence cells get zero.
    """
    c = confidence.reshape(-1).clamp_min(0)
    if not len(c):
        return c
    sums = c.new_zeros(int(labels.max()) + 1)
    sums.scatter_add_(0, labels, c)
    return c / sums[labels].clamp_min(1e-15) / (sums > 0).sum().clamp_min(1)


def bilateral_region_weights(src, ref, confidence, size):
    gs, _ = voxel_groups(src, size)
    gr, _ = voxel_groups(ref, size)
    return .5 * (region_normalized_weights(confidence, gs) +
                 region_normalized_weights(confidence, gr)), gs, gr


def group_means(values, confidence, labels):
    single = values.ndim == 1
    if single:
        values = values[None]
    groups = int(labels.max()) + 1 if len(labels) else 0
    result = values.new_zeros((len(values), groups))
    sums = values.new_zeros(groups)
    sums.scatter_add_(0, labels, confidence)
    result.scatter_add_(1, labels[None].expand(len(values), -1), values * confidence[None])
    result /= sums.clamp_min(1e-15)[None]
    return (result[0] if single else result), sums > 0


def pose_errors(pose, gt):
    d = (pose[:3, 3] - gt[:3, 3]).norm()
    c = ((torch.trace(pose[:3, :3].T @ gt[:3, :3]) - 1) * .5).clamp(-1, 1)
    return float(d), float(torch.rad2deg(torch.acos(c)))
