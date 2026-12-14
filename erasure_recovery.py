"""Recover alternatives by re-encoding scans with spatially localized erasures."""

import numpy as np
from scipy.spatial import cKDTree
from pose_support import distinct, mass, pose_distance, surplus
from geometry_verification import GeometryWitness


def erase_regions(points, count=6, fraction=0.18, *, center_fraction=0.9):
    """Cover the cloud with fixed-size neighbourhood erasures selected without labels."""
    center = points.mean(axis=0)
    x = points - center
    # Find centres inside the scene, rather than selecting the farthest outliers.
    radius = np.linalg.norm(x, axis=1)
    core = np.flatnonzero(radius <= np.quantile(radius, center_fraction))
    if len(core) < count:
        return []
    selected = [core[np.argmin(radius[core])]]
    separation = np.linalg.norm(points - points[selected[0]], axis=1)
    for _ in range(count - 1):
        index = core[np.argmax(separation[core])]
        selected.append(index)
        separation = np.minimum(
            separation, np.linalg.norm(points - points[index], axis=1)
        )
    tree = cKDTree(points)
    _, erased = tree.query(points[selected], k=max(1, int(len(points) * fraction)))
    masks = []
    for indices in erased:
        mask = np.ones(len(points), dtype=bool)
        mask[indices] = False
        masks.append(mask)
    return masks


def recover(
    reference,
    source,
    baseline,
    predict,
    *,
    max_native_support=None,
    make_erasures=erase_regions,
):
    if baseline is None:
        return []
    witness = GeometryWitness(source, reference)
    base = witness.regional_support(witness.observations(baseline))
    if max_native_support is not None and mass(base) > max_native_support:
        return []
    candidates = []
    for i, keep in enumerate(make_erasures(source)):
        pose = predict(reference, source[keep], i)
        if pose is not None:
            candidates.append((i, pose))
    rows = []
    for i, pose in candidates:
        if not distinct(pose, baseline):
            continue
        support = witness.regional_support(witness.observations(pose))
        margin, witnesses = surplus(support, base)
        agreement = sum(not distinct(other, pose) for _, other in candidates)
        rotation, translation = pose_distance(pose, baseline)
        rows.append(
            dict(
                pose=pose.tolist(),
                erasure=i,
                agreement=agreement,
                margin=margin,
                rotation_change_deg=float(rotation),
                translation_change_m=float(translation),
                witnesses=witnesses,
                full_margin=mass(support) - mass(base),
                heldout_support=mass(support),
                heldout_baseline=mass(base),
            )
        )
    return rows


TRANSLATION_MARGIN = 0.01
MAX_NATIVE_SUPPORT = 0.18


def translation_candidate(options):
    """Return the strongest repeatable, translation-dominated challenger."""
    eligible = [
        p
        for p in options
        if p["agreement"] >= 2
        and p["witnesses"] >= 2
        and p["heldout_baseline"] <= MAX_NATIVE_SUPPORT
        and p["rotation_change_deg"] <= 15.0
        and p["translation_change_m"] >= 0.2
    ]
    return max(eligible, key=lambda p: p["margin"], default=None)


def choose_translation_recovery(baseline, options):
    candidate = translation_candidate(options)
    if candidate is not None and candidate["margin"] > TRANSLATION_MARGIN:
        return np.asarray(candidate["pose"]), candidate
    return baseline, None
