"""Parameter-free experimental regional evidence. PyTorch + NumPy only."""
from .config import RegionalConfig
from .evidence import external_region_evidence, evidence_gate
from .solver import RegionalRegistration
__all__ = ['RegionalConfig', 'external_region_evidence', 'evidence_gate', 'RegionalRegistration']
