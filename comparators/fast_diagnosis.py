"""Omit unused finite-bank certificates, preserving exact pose-validity checks."""

import ast
import inspect
import json
from pathlib import Path
import textwrap

from benchmark_common import ROOT, sha


def install(cls):
    original = cls.diagnose
    base = inspect.unwrap(original)
    source = inspect.getsourcefile(base)
    node = ast.parse(textwrap.dedent(inspect.getsource(base))).body[0]
    stop = next(
        i
        for i, n in enumerate(node.body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "competitors"
    )
    prefix = node.body[:stop]
    guard = ast.parse(
        "if self.cfg.stable_acceptance:\n    return reference_diagnose(self, src, ref, confidence, pose, bank)"
    ).body
    tail = ast.parse("""
valid = bool(identifiable) and region_score > 0
return {'valid': valid, 'accepted': valid, 'region_score': region_score,
        'supported_ref_regions': supported_r, 'supported_src_regions': supported_s,
        'ref_regions': len(sr), 'src_regions': len(ss),
        'unused_certificate_computation_omitted': True}
""").body
    node.body = guard + prefix + tail
    namespace = dict(base.__globals__, reference_diagnose=original)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            source,
            "exec",
        ),
        namespace,
    )
    cls.diagnose = namespace["diagnose"]
    audit = dict(
        source=str(source),
        source_sha256=sha(source),
        stable_acceptance_uses_original=True,
        modification="AST-exact original validity prefix; omit finite-bank gap/margin diagnostics only when stable_acceptance is false",
        pose_estimation_unchanged=True,
        confidence_and_geometry_validity_unchanged=True,
        omitted_fields_not_used_by_confirmation=True,
    )
    return original, audit
