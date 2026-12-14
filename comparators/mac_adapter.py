"""Mechanical extraction of the official basic Python MAC demonstration.

The full C++ implementation is a separate pending comparison. This adapter
does not use the demo's ground-truth-dependent refinement acceptance rule.
"""

import ast
import contextlib
import io

import igraph
import numpy as np
import torch
import time

from benchmark_common import ROOT, read, sha


def make_solver(accelerated=False):
    repo = read(ROOT / "snapshot_inventory.json")["MAC"]
    file = __import__("pathlib").Path(repo["path"]) / "Python_implement/example.py"
    source = file.read_text()
    tree = ast.parse(source)
    names = {"integrate_trans", "transform", "rigid_transform_3d", "post_refinement"}
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = dict(np=np, torch=torch, time=time, igraph=igraph)
    exec(
        compile(ast.Module(body=helpers, type_ignores=[]), str(file), "exec"), namespace
    )
    test = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "test"
    )
    start = next(
        i
        for i, node in enumerate(test.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "src_dist"
    )
    stop = next(
        i
        for i, node in enumerate(test.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "(re, te)"
    )
    body = test.body[start:stop]
    patches = []

    class DemoFixes(ast.NodeTransformer):
        def visit_Expr(self, node):
            if ast.unparse(node.value) == "filtered_clique_ind.remove(-1)":
                patches.append(
                    "Discard sentinel -1 only if present; keep deterministic clique order"
                )
                return ast.parse(
                    "filtered_clique_ind = sorted(i for i in filtered_clique_ind if i >= 0)"
                ).body[0]
            return self.generic_visit(node)

        def visit_If(self, node):
            if ast.unparse(node.test) == "len(group) == 1":
                patches.append("Do not skip a valid sole clique-size group")
                return None
            return self.generic_visit(node)

        def visit_For(self, node):
            is_group = (
                ast.unparse(node.target) == "i"
                and ast.unparse(node.iter) == "range(len(group))"
            )
            node = self.generic_visit(node)
            if is_group:
                patches.append(
                    "Skip empty clique-size groups instead of indexing an empty list"
                )
                node.body = ast.parse("if not group[i]:\n    continue").body + node.body
            return node

    body = [DemoFixes().visit(node) for node in body]
    if accelerated:
        from mac_exact_helper import select_cliques

        namespace["exact_clique_selection"] = select_cliques
        start_weights = next(
            i
            for i, n in enumerate(body)
            if isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == "clique_weight"
        )
        end_weights = next(
            i
            for i, n in enumerate(body)
            if isinstance(n, ast.Assign)
            and ast.unparse(n.targets[0]) == "filtered_clique_ind"
            and i > start_weights
        )
        # The sentinel-removal assignment follows the original set conversion.
        assert ast.unparse(body[end_weights + 1]).startswith(
            "filtered_clique_ind = sorted"
        )
        body = (
            body[:start_weights]
            + ast.parse(
                "filtered_clique_ind, max_size = exact_clique_selection(macs, SCG)"
            ).body
            + body[end_weights + 2 :]
        )
    text = "\n".join(ast.unparse(node) for node in body)
    assert "GTmat" not in text and "transformation_error" not in text
    code = compile(
        ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
        str(file),
        "exec",
    )
    audit = dict(
        source=repo,
        source_sha256=sha(file),
        label="MAC official basic Python integration, not full Linux C++",
        mechanical_demo_repairs=patches,
        ground_truth_read_by_solver=False,
        refinement="Always official post_refinement, 20 iterations; no GT-conditioned acceptance",
        FCG_sigma=0.1,
        FCG_threshold=0.99,
        clique_min=3,
        score="MAE",
        exact_native_loop_acceleration=accelerated,
    )
    (ROOT / "mac_adapter_audit.json").write_text(
        __import__("json").dumps(audit, indent=2)
    )

    def solve(corr):
        src = torch.from_numpy(corr[:, 3:].copy())
        tgt = torch.from_numpy(corr[:, :3].copy())
        values = dict(
            namespace,
            src_pts=src,
            tgt_pts=tgt,
            corr_data=np.concatenate([corr[:, 3:], corr[:, :3]], axis=1),
            t1=time.perf_counter(),
        )
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            exec(code, values)
            if not values["filtered_clique_ind"] or float(values["max_score"]) <= 0:
                return None, dict(
                    cliques=len(values["macs"]),
                    selected=len(values["filtered_clique_ind"]),
                )
            coarse = values["final_trans"]
            refined = namespace["post_refinement"](
                coarse[None], src[None], tgt[None], 20
            )[0]
        digest = (
            __import__("hashlib")
            .sha256(np.asarray(values["filtered_clique_ind"], dtype=np.int64).tobytes())
            .hexdigest()
        )
        return refined.numpy(), dict(
            cliques=len(values["macs"]),
            selected=len(values["filtered_clique_ind"]),
            selected_clique_ids_sha256=digest,
        )

    return solve
