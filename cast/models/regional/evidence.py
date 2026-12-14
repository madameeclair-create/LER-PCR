"""A: External-Region Witnessing (ERW). A coherent local clique cannot certify itself.

The original backbone/initial global attention is retained. This module controls
specific propagation stages, not all causal influence in the entire network.
"""
import torch
from .geometry import check_correspondences, voxel_groups


@torch.no_grad()
def external_region_evidence(ref, src, cfg, compatibility=None):
    """Return support, validity, diagnostics for correspondences.

    A supplied compatibility matrix is used unchanged (CAST's coarse kernel uses
    squared distances). Otherwise a metric-distance kernel is computed in chunks.
    Unknown external evidence is NOT a dynamic label.
    """
    check_correspondences(src, ref)
    n = len(ref)
    if compatibility is not None:
        if compatibility.shape != (n, n) or not torch.isfinite(compatibility).all():
            raise ValueError('compatibility must be finite (N,N)')
    gr, nr = voxel_groups(ref, cfg.region_size)
    gs, ns = voxel_groups(src, cfg.region_size)
    if not n:
        return ref.new_empty(0), torch.empty(0, dtype=torch.bool, device=ref.device), {
            'external_mass': ref.new_empty(0), 'ref_groups': gr, 'src_groups': gs}
    inv_r, inv_s = nr[gr].reciprocal(), ns[gs].reciprocal()
    scores, masses = [], []
    for start in range(0, n, cfg.chunk_size):
        stop = min(n, start + cfg.chunk_size)
        dr, ds = torch.cdist(ref[start:stop], ref), torch.cdist(src[start:stop], src)
        c = ((1 - ((dr - ds) / cfg.compatibility_sigma).square()).clamp(0, 1)
             if compatibility is None else compatibility[start:stop].clamp(0, 1))
        if cfg.evidence in {'external', 'breadth'}:
            eligible = (dr > cfg.exclusion_radius) & (ds > cfg.exclusion_radius)
            eligible &= (gr[start:stop, None] != gr[None]) & (gs[start:stop, None] != gs[None])
        else:
            eligible = torch.ones_like(c, dtype=torch.bool)
        if cfg.evidence == 'breadth':
            c = (c >= cfg.witness_threshold).to(c.dtype)
        mask = eligible.to(c.dtype)
        mr, ms = mask @ inv_r, mask @ inv_s
        scores.append(.5 * (((c * mask) @ inv_r) / mr.clamp_min(1e-12) +
                            ((c * mask) @ inv_s) / ms.clamp_min(1e-12)))
        masses.append(torch.minimum(mr, ms))
    support, mass = torch.cat(scores), torch.cat(masses)
    return support, mass >= cfg.min_external_mass, {
        'external_mass': mass, 'ref_groups': gr, 'src_groups': gs}


def evidence_gate(support, valid, cfg):
    gate = cfg.gate_floor + (1 - cfg.gate_floor) * support.clamp(0, 1).pow(cfg.gate_power)
    return torch.where(valid, gate, torch.ones_like(gate))


@torch.no_grad()
def key_log_prior(ref, src, support, valid, cfg):
    """Additive log prior, not multiplication of possibly negative attention logits.

    Corrects cell multiplicity. Arbitrary feature logits can still concentrate
    attention; this is not a universal hard attention-mass cap.
    """
    gr, nr = voxel_groups(ref, cfg.region_size)
    gs, ns = voxel_groups(src, cfg.region_size)
    mass = torch.minimum(nr[gr].reciprocal(), ns[gs].reciprocal())
    prior = mass * evidence_gate(support, valid, cfg)
    return (prior / prior.mean().clamp_min(1e-12)).clamp_min(1e-12).log()


@torch.no_grad()
def diversify_seeds(scores, points, count, cell_size):
    """Round-robin across cells; score order within each cell. Experimental policy."""
    count = min(int(count), scores.numel())
    if count <= 0:
        return torch.empty(0, dtype=torch.long, device=points.device)
    groups, _ = voxel_groups(points, cell_size)
    groups_cpu = groups.cpu().tolist()
    order = torch.argsort(scores.reshape(-1), descending=True, stable=True).cpu().tolist()
    queues = {}
    for idx in order:
        queues.setdefault(groups_cpu[idx], []).append(idx)
    selected, level = [], 0
    while len(selected) < count:
        for values in queues.values():
            if level < len(values):
                selected.append(values[level])
                if len(selected) == count:
                    break
        level += 1
    return torch.tensor(selected, device=points.device, dtype=torch.long)
