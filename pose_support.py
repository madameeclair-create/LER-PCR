"""Pose agreement and bilateral gain on the complete clouds."""

import numpy as np


def pose_distance(a, b):
    cosine = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return np.degrees(np.arccos(np.clip(cosine, -1, 1))), np.linalg.norm(
        a[:3, 3] - b[:3, 3]
    )


def distinct(a, b):
    angle, translation = pose_distance(a, b)
    return angle >= 5 or translation >= 0.2


def mass(support):
    return float(np.mean([side.mean() for side in support]))


def surplus(challenger, baseline):
    delta = [x - y for x, y in zip(challenger, baseline)]
    # Remove the single most favorable cell on each side at a fixed denominator.
    margin = np.mean([d.mean() - max(0, d.max()) / len(d) for d in delta])
    wins = min(int((d > 0.025).sum()) for d in delta)
    return float(margin), wins
