"""Evaluate pose support from input geometry, independent of feature matches."""

import numpy as np
from scipy.spatial import cKDTree


def regions(points, size):
    keys, inverse = np.unique(np.floor(points / size), axis=0, return_inverse=True)
    centers = np.array([points[inverse == i].mean(axis=0) for i in range(len(keys))])
    return inverse, centers


def voxel_centroids(points, size):
    _, groups, counts = np.unique(
        np.floor(points / size), axis=0, return_inverse=True, return_counts=True
    )
    return np.column_stack(
        [np.bincount(groups, weights=axis) / counts for axis in points.T]
    )


class GeometryWitness:
    """Bilateral region-balanced occupancy evidence."""

    def __init__(self, source, reference, *, voxel=0.12, radius=0.12, region_size=0.6):
        self.source = voxel_centroids(source, voxel)
        self.reference = voxel_centroids(reference, voxel)
        self.source_tree = cKDTree(self.source)
        self.reference_tree = cKDTree(self.reference)
        self.groups = [
            regions(points, region_size)[0] for points in (self.source, self.reference)
        ]
        self.counts = [np.bincount(groups) for groups in self.groups]
        self.radius = radius

    def observations(self, pose):
        rotation, translation = pose[:3, :3], pose[:3, 3]
        source_dist, ref_index = self.reference_tree.query(
            self.source @ rotation.T + translation, distance_upper_bound=self.radius
        )
        ref_dist, source_index = self.source_tree.query(
            (self.reference - translation) @ rotation, distance_upper_bound=self.radius
        )
        return source_dist, ref_dist, ref_index, source_index

    def regional_support(self, observations):
        votes = []
        for d, groups, count in zip(observations[:2], self.groups, self.counts):
            quality = np.maximum(1 - d / self.radius, 0)
            votes.append(np.bincount(groups, weights=quality) / count)
        return votes
