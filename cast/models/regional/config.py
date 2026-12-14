"""Serializable experimental settings. No additional checkpoint parameters."""
from dataclasses import dataclass, asdict, fields


@dataclass(frozen=True)
class RegionalConfig:
    evidence: str = 'off'  # off, region, external, breadth
    region_size: float = 0.6
    exclusion_radius: float = 0.9
    compatibility_sigma: float = 0.1
    min_external_mass: float = 2.0
    gate_floor: float = 0.05
    gate_power: float = 2.0
    coarse_blend: float = 1.0
    message_prior: bool = False
    diverse_seeds: bool = False
    graph_gate: bool = True
    witness_threshold: float = 0.5
    chunk_size: int = 256
    backend: str = 'upstream'  # upstream, point, region
    inlier_radius: float = 0.1
    hypotheses: int = 128
    local_hypotheses: int = 24
    refine_top: int = 4
    refine_iterations: int = 3
    random_seed: int = 11
    deletion_budget: int = 1  # cells, independently in each cloud
    stable_acceptance: bool = False
    min_support: float = 0.15
    min_supported_regions: int = 3
    stability_margin: float = 0.005
    equivalent_rotation_deg: float = 2.0
    equivalent_translation: float = 0.1
    guard_fine_refinement: bool = True

    def __post_init__(self):
        if self.evidence not in {'off', 'region', 'external', 'breadth'}:
            raise ValueError('Unknown evidence mode: ' + self.evidence)
        if self.backend not in {'upstream', 'point', 'region'}:
            raise ValueError('Unknown backend: ' + self.backend)
        for name in ('region_size', 'compatibility_sigma', 'inlier_radius',
                     'equivalent_translation', 'equivalent_rotation_deg', 'gate_power'):
            if getattr(self, name) <= 0:
                raise ValueError(name + ' must be positive')
        if min(self.exclusion_radius, self.min_external_mass) < 0:
            raise ValueError('Exclusion radius and mass must be nonnegative')
        if not (0 <= self.gate_floor <= 1 and 0 <= self.coarse_blend <= 1):
            raise ValueError('gate_floor and coarse_blend must be in [0,1]')
        if not 0 <= self.witness_threshold <= 1 or not 0 <= self.min_support <= 1:
            raise ValueError('Invalid support threshold')
        if self.chunk_size < 1 or self.min_supported_regions < 1:
            raise ValueError('chunk_size and min_supported_regions must be positive')
        if min(self.hypotheses, self.local_hypotheses, self.refine_top,
               self.refine_iterations, self.deletion_budget) < 0:
            raise ValueError('Counts cannot be negative')

    @classmethod
    def from_dict(cls, value=None):
        if isinstance(value, cls):
            return value
        value = dict(value or {})
        unknown = set(value) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError('Unknown regional options: ' + ', '.join(sorted(unknown)))
        return cls(**value)

    def to_dict(self):
        return asdict(self)
