"""B: Region-Capped Consensus (RCC), with finite-bank cell-deletion diagnostics.

All functions map original source -> reference. No ground truth is accepted.
The point control and regional estimator share one geometry-only proposal bank.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from .config import RegionalConfig
from .geometry import (apply_pose, weighted_kabsch, voxel_groups, bilateral_region_weights,
                       group_means, check_correspondences)


@dataclass
class RegistrationResult:
    pose: torch.Tensor
    valid: bool
    accepted: bool
    diagnostics: dict
    hypotheses: torch.Tensor


def residual_quality(src, ref, poses, radius):
    residual = (apply_pose(src, poses) - ref).norm(dim=-1)
    return (1 - (residual / radius).square()).clamp(0, 1)


@torch.no_grad()
def generate_hypotheses(src, ref, cfg, trace=None):
    """Confidence-independent proposals: global/local/anchor fits and mixed triples.

    A local NumPy RNG does not mutate the model's random state. Half the triples
    use uniform points and half use distinct source cells when available.
    """
    if len(src) < 3:
        return src.new_empty((0, 4, 4))
    ones = src.new_ones(len(src))
    wreg, gs, gr = bilateral_region_weights(src, ref, ones, cfg.region_size)
    candidates = []

    def add(x, y, weights, origin, indices):
        pose, valid = weighted_kabsch(x, y, weights)
        if trace is not None:
            ids = np.asarray(indices, dtype=np.int64)
            ids = ids[None] if ids.ndim == 1 else ids
            mask = valid.reshape(-1).cpu().numpy()
            for sample, ok in zip(ids, mask):
                trace.setdefault('proposal_samples', []).append(sample.tolist())
                trace.setdefault('proposal_valid', []).append(bool(ok))
                trace.setdefault('proposal_origin', []).append(origin)
        if pose.ndim == 2:
            if bool(valid):
                candidates.append(pose[None])
        elif valid.any():
            candidates.append(pose[valid])

    add(src, ref, ones, 'global_point', np.arange(len(src)))
    add(src, ref, wreg, 'global_region', np.arange(len(src)))
    rng = np.random.default_rng(cfg.random_seed)
    gs_cpu, gr_cpu = gs.cpu().numpy(), gr.cpu().numpy()
    for side, labels in zip(('src_cell', 'ref_cell'), (gs_cpu, gr_cpu)):
        groups = np.unique(labels)
        if len(groups) > cfg.local_hypotheses:
            groups = rng.choice(groups, cfg.local_hypotheses, replace=False)
        for group in groups:
            indices = np.flatnonzero(labels == group)
            if len(indices) >= 3:
                idx = torch.as_tensor(indices, device=src.device)
                add(src[idx], ref[idx], ones[idx], side, indices)
    for group in rng.permutation(np.unique(gs_cpu))[:cfg.local_hypotheses]:
        anchor = int(rng.choice(np.flatnonzero(gs_cpu == group)))
        dr, ds = (ref - ref[anchor]).norm(dim=-1), (src - src[anchor]).norm(dim=-1)
        compat = (1 - ((dr - ds) / cfg.compatibility_sigma).square()).clamp(0, 1)
        add(src, ref, compat * wreg, 'anchor_'+str(anchor), np.arange(len(src)))
    groups = np.unique(gs_cpu)
    members = {int(g): np.flatnonzero(gs_cpu == g) for g in groups}
    samples = []
    for i in range(cfg.hypotheses):
        if i % 2 and len(groups) >= 3:
            sample = [int(rng.choice(members[int(g)])) for g in rng.choice(groups, 3, replace=False)]
        else:
            sample = rng.choice(len(src), 3, replace=False).tolist()
        samples.append(sample)
    if samples:
        ids = torch.as_tensor(samples, device=src.device, dtype=torch.long)
        add(src[ids], ref[ids], src.new_ones(ids.shape), 'mixed_triples', samples)
    return torch.cat(candidates) if candidates else src.new_empty((0, 4, 4))


def _axis_rotation(axis, angle, device, dtype):
    r = torch.eye(3, device=device, dtype=dtype)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r[i, i] = r[j, j] = math.cos(angle)
    r[i, j], r[j, i] = -math.sin(angle), math.sin(angle)
    return r


@torch.no_grad()
def local_audit_probes(pose, src, cfg):
    """12 finite local perturbations; not a search/certificate over all of SE(3)."""
    center = apply_pose(src, pose).mean(0)
    probes = []
    for axis in range(3):
        for sign in (-1, 1):
            delta = torch.eye(4, device=pose.device, dtype=pose.dtype)
            delta[axis, 3] = sign * max(2 * cfg.inlier_radius, 2 * cfg.equivalent_translation)
            probes.append(delta @ pose)
            r = _axis_rotation(axis, sign * math.radians(max(5., 2 * cfg.equivalent_rotation_deg)),
                               pose.device, pose.dtype)
            delta = torch.eye(4, device=pose.device, dtype=pose.dtype)
            delta[:3, :3], delta[:3, 3] = r, center - r @ center
            probes.append(delta @ pose)
    return torch.stack(probes)


@torch.no_grad()
def deletion_lower_bound(best_groups, competitor_groups, budget):
    """Exact minimum score gap after <=budget cell removals, on a fixed bank.

    Keep original denominator G. Removed cells do not reweight remaining cells.
    This is not a guarantee for arbitrary replaced points or untested poses.
    """
    delta = best_groups[None] - competitor_groups
    if not delta.shape[-1]:
        return delta.new_zeros(len(delta))
    k = min(budget, delta.shape[-1])
    removable = delta.clamp_min(0).topk(k, dim=-1).values.sum(-1) if k else delta.new_zeros(len(delta))
    return (delta.sum(-1) - removable) / delta.shape[-1]


class RegionalRegistration:
    def __init__(self, config=None):
        self.cfg = RegionalConfig(backend='region') if config is None else RegionalConfig.from_dict(config)
        self.trace_enabled = False
        self.trace = {}
        if self.cfg.backend == 'upstream':
            raise ValueError('RegionalRegistration requires backend=point or region; upstream uses the original CAST solver')

    def base_weights(self, src, ref, confidence):
        if self.cfg.backend == 'point':
            return confidence / confidence.sum().clamp_min(1e-15)
        return bilateral_region_weights(src, ref, confidence, self.cfg.region_size)[0]

    def score(self, src, ref, weights, poses):
        if not len(poses):
            return src.new_empty(0)
        return torch.cat([(residual_quality(src, ref, p, self.cfg.inlier_radius) * weights).sum(-1)
                          for p in poses.split(max(1, self.cfg.chunk_size // 4))])

    @torch.no_grad()
    def diagnose(self, src, ref, confidence, pose, bank):
        cfg = self.cfg
        if len(src) < 3 or int((confidence > 0).sum()) < 3:
            return {'valid': False, 'accepted': False, 'reason': 'insufficient correspondences'}
        gs, _ = voxel_groups(src, cfg.region_size)
        gr, _ = voxel_groups(ref, cfg.region_size)
        q = residual_quality(src, ref, pose, cfg.inlier_radius)
        sr, ar = group_means(q, confidence, gr)
        ss, ass = group_means(q, confidence, gs)
        sr, ss = sr[ar], ss[ass]
        region_score = .5 * float(sr.mean() + ss.mean())
        supported_r, supported_s = int((sr > .25).sum()), int((ss > .25).sum())
        _, identifiable = weighted_kabsch(src, ref, confidence * (q > 0))
        competitors = torch.cat((bank, local_audit_probes(pose, src, cfg)))
        cosine = ((torch.einsum('ij,hij->h', pose[:3, :3], competitors[:, :3, :3]) - 1) * .5).clamp(-1, 1)
        different = ((torch.rad2deg(torch.acos(cosine)) > cfg.equivalent_rotation_deg) |
                     ((competitors[:, :3, 3] - pose[:3, 3]).norm(dim=-1) > cfg.equivalent_translation))
        competitors = competitors[different]
        lower, gaps = [], []
        for poses in competitors.split(max(1, cfg.chunk_size // 4)):
            cq = residual_quality(src, ref, poses, cfg.inlier_radius)
            cr, _ = group_means(cq, confidence, gr)
            cs, _ = group_means(cq, confidence, gs)
            cr, cs = cr[:, ar], cs[:, ass]
            lower.append(.5 * deletion_lower_bound(sr, cr, cfg.deletion_budget) +
                         .5 * deletion_lower_bound(ss, cs, cfg.deletion_budget))
            gaps.append(region_score - .5 * (cr.mean(-1) + cs.mean(-1)))
        margin = float(torch.cat(lower).min()) if lower else None
        gap = float(torch.cat(gaps).min()) if gaps else None
        valid = bool(identifiable) and region_score > 0
        enough = min(supported_r, supported_s) >= cfg.min_supported_regions and region_score >= cfg.min_support
        stable = enough and margin is not None and margin > cfg.stability_margin
        return {'valid': valid, 'accepted': valid and (stable if cfg.stable_acceptance else True),
                'region_score': region_score, 'supported_ref_regions': supported_r,
                'supported_src_regions': supported_s, 'ref_regions': len(sr), 'src_regions': len(ss),
                'finite_pool_score_gap': gap, 'deletion_margin': margin,
                'finite_pool_stable': bool(stable), 'tested_competitors': len(competitors),
                'deletion_budget_per_side': cfg.deletion_budget,
                'certificate_scope': 'fixed evidence; finite hypothesis bank plus 12 local probes; cell deletions only',
                'warning': 'not a calibrated probability or a global correctness certificate'}

    @torch.no_grad()
    def solve(self, src, ref, confidence=None, initial_pose=None, hypothesis_bank=None):
        confidence = src.new_ones(len(src)) if confidence is None else confidence.reshape(-1).to(src)
        check_correspondences(src, ref, confidence)
        cfg = self.cfg
        identity = torch.eye(4, device=src.device, dtype=src.dtype)
        empty = src.new_empty((0, 4, 4))
        if len(src) < 3 or int((confidence > 0).sum()) < 3:
            return RegistrationResult(identity, False, False, {'valid': False, 'accepted': False,
                                      'reason': 'fewer than three positive-weight pairs'}, empty)
        self.trace = {}
        bank = generate_hypotheses(src, ref, cfg, self.trace if self.trace_enabled else None) if hypothesis_bank is None else hypothesis_bank.to(src).clone()
        if bank.ndim != 3 or bank.shape[1:] != (4, 4) or not torch.isfinite(bank).all():
            raise ValueError('Invalid hypothesis bank')
        if initial_pose is not None:
            if initial_pose.shape != (4, 4) or not torch.isfinite(initial_pose).all():
                raise ValueError('initial_pose must be a finite 4x4 rigid transform')
            bank = torch.cat((bank, initial_pose.to(src)[None]))
        if len(bank):
            rotation = bank[:, :3, :3]
            identity3 = torch.eye(3, device=src.device, dtype=src.dtype).expand(len(bank), -1, -1)
            bottom = src.new_tensor([0., 0., 0., 1.]).expand(len(bank), -1)
            if not (torch.allclose(rotation.transpose(-1, -2) @ rotation, identity3, atol=1e-4, rtol=1e-4)
                    and bool((torch.linalg.det(rotation) > .999).all())
                    and torch.allclose(bank[:, 3], bottom, atol=1e-5, rtol=1e-5)):
                raise ValueError('Hypotheses must be proper SE(3) transforms, not affine/reflection matrices')
        if not len(bank):
            return RegistrationResult(identity, False, False, {'valid': False, 'accepted': False,
                                      'reason': 'all hypotheses geometrically degenerate'}, bank)
        weights = self.base_weights(src, ref, confidence)
        scores = self.score(src, ref, weights, bank)
        if self.trace_enabled:
            self.trace.update({'hypothesis_bank_initial': bank.detach().clone(),
                               'initial_scores': scores.detach().clone(), 'coarse_base_weights': weights.detach().clone()})
        proposal_count = len(bank)
        refined = []
        refinement_trace = []
        for index in scores.topk(min(cfg.refine_top, len(scores))).indices:
            current = bank[index]
            current_score = self.score(src, ref, weights, current[None])[0]
            for iteration in range(cfg.refine_iterations):
                q = residual_quality(src, ref, current, cfg.inlier_radius)
                candidate, valid = weighted_kabsch(src, ref, weights * q)
                if not bool(valid):
                    break
                candidate_score = self.score(src, ref, weights, candidate[None])[0]
                if self.trace_enabled:
                    refinement_trace.append((int(index), iteration, candidate.detach().clone(),
                                             float(current_score), float(candidate_score), bool(candidate_score + 1e-8 >= current_score)))
                if candidate_score + 1e-8 < current_score:
                    break
                current, current_score = candidate, candidate_score
            refined.append(current)
        if refined:
            bank = torch.cat((bank, torch.stack(refined)))
            scores = self.score(src, ref, weights, bank)
        best = bank[scores.argmax()]
        if self.trace_enabled:
            self.trace.update({'hypothesis_bank_final': bank.detach().clone(), 'final_scores': scores.detach().clone(),
                               'selected_index': int(scores.argmax()), 'coarse_refinement_trace': refinement_trace})
        diag = self.diagnose(src, ref, confidence, best, bank)
        diag.update({'backend': cfg.backend, 'hypothesis_count': len(bank),
                     'proposal_count_before_refinement': proposal_count, 'objective_score': float(scores.max())})
        return RegistrationResult(best, diag['valid'], diag['accepted'], diag, bank)

    @torch.no_grad()
    def refine(self, aligned_src, ref, confidence, audit_src, audit_ref,
               audit_confidence, coarse_pose, hypothesis_bank):
        """IRLS on frozen fine pairs, guarded by FIXED pre-fine coarse evidence.

        aligned_src is already transformed by coarse_pose. Return absolute pose.
        No residual-dependent cell renormalization or label-based acceptance.
        """
        cfg = self.cfg
        weights = self.base_weights(aligned_src, ref, confidence.reshape(-1).clamp_min(0))
        audit_weights = self.base_weights(audit_src, audit_ref, audit_confidence)
        best = coarse_pose
        before = float(self.score(audit_src, audit_ref, audit_weights, best[None])[0])
        score = before
        increment = torch.eye(4, device=ref.device, dtype=ref.dtype)
        steps = 0
        fine_trace = []
        if self.trace_enabled:
            self.trace.update({'fine_aligned_src': aligned_src.detach().clone(), 'fine_ref': ref.detach().clone(),
                               'fine_confidence': confidence.detach().clone()})
        for iteration in range(cfg.refine_iterations):
            q = residual_quality(aligned_src, ref, increment, cfg.inlier_radius)
            inc, valid = weighted_kabsch(aligned_src, ref, weights * q)
            if not bool(valid):
                break
            candidate = inc @ coarse_pose
            s = float(self.score(audit_src, audit_ref, audit_weights, candidate[None])[0])
            if self.trace_enabled:
                fine_trace.append((iteration, best.detach().clone(), candidate.detach().clone(), score, s,
                                   bool(s + 1e-7 >= score), bool(cfg.guard_fine_refinement)))
            if cfg.guard_fine_refinement and s + 1e-7 < score:
                break
            best, score, increment = candidate, s, inc
            steps += 1
        diag = self.diagnose(audit_src, audit_ref, audit_confidence, best, hypothesis_bank)
        if self.trace_enabled:
            self.trace['fine_refinement_trace'] = fine_trace
        diag.update({'fine_accepted_steps': steps, 'fine_audit_before': before, 'fine_audit_after': score,
                     'fine_guard_enabled': cfg.guard_fine_refinement})
        return best, diag
