"""Build and audit an explicitly GT-free derivative of official indoor MAC.

Only the outer orchestration is extracted. Graph construction, clique selection,
SVD scoring and post-refinement remain the official C++ implementations.
"""

import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build/mac_linux_adapter"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def masked(code):
    pattern = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m.group()), code)


def block_end(code, start):
    clean = masked(code)
    assert clean[start] == "{"
    depth = 1
    for index in range(start + 1, len(clean)):
        depth += (clean[index] == "{") - (clean[index] == "}")
        if depth == 0:
            return index + 1
    raise ValueError("Unbalanced C++ block")


def remove_if(code, condition, expected, keep_else=False):
    count = 0
    while True:
        match = re.search(r"\bif\s*\(\s*" + condition + r"\s*\)", masked(code))
        if match is None:
            break
        opening = masked(code).index("{", match.end())
        end = block_end(code, opening)
        replacement = ""
        if keep_else:
            otherwise = re.match(r"\s*else\s*{", masked(code)[end:])
            assert otherwise
            other_open = end + otherwise.end() - 1
            other_end = block_end(code, other_open)
            replacement = code[other_open:other_end]
            end = other_end
        code = code[: match.start()] + replacement + code[end:]
        count += 1
    assert count == expected, (condition, count, expected)
    return code


def generate(source):
    text = (source / "registration.cpp").read_text()
    helpers = text[: text.index("void calculate_gt_overlap(")]
    # Correct the byte count, not the clique-selection algorithm.
    old = "memset(vis, 0, igraph_vector_int_list_size(cliques));"
    assert helpers.count(old) == 1
    helpers = helpers.replace(
        old, "memset(vis, 0, sizeof(*vis) * igraph_vector_int_list_size(cliques));"
    )
    start = text.index(
        "\tstart = std::chrono::system_clock::now();\n\tEigen::MatrixXf Graph = Graph_construction(correspondence, resolution, sc2, name, descriptor, inlier_thresh);"
    )
    end = text.index("\t\tEigen::MatrixXd tmp_best;", start)
    original = text[start:end]
    core = remove_if(original, "GT_cmp_mode", 2, keep_else=True)
    core = remove_if(core, r"true_corre\[j\]", 1)
    core = remove_if(core, "!no_logs", 1)
    lines = core.splitlines(keepends=True)
    removed = []
    for line in lines:
        if any(
            token in line
            for token in ['cout << " inliers: "', "RE = RE_thresh;", "TE = TE_thresh;"]
        ):
            removed.append(line)
    assert len(removed) == 5
    core = "".join(line for line in lines if line not in removed)
    code = (
        helpers
        + """
bool mac_indoor_core(vector<Corre_3DMatch>& correspondence, Eigen::Matrix4d& pose) {
    const bool sc2 = true, Corr_select = false, kitti = false;
    bool instance_equal = true;
    const double max_corr_weight = 0;
    const int max_est_num = INT_MAX;
    const string name = "3dmatch", descriptor = "predator", metric = "MAE";
    const float resolution = 0, raw_des_resolution = 0;
    const double inlier_thresh = 0.1;
    const int total_num = correspondence.size();
    double total_estimate = 0, success_num = 0;
    vector<double> time_consumption;
    std::chrono::time_point<std::chrono::system_clock> start, end;
    std::chrono::duration<double> elapsed_time, total_time{};
"""
        + core
        + """
    // The upstream winner is undefined if no positive-scoring hypothesis exists.
    // Fail explicitly instead of exporting uninitialized memory or a fake pose.
    if (!(best_score > 0)) { delete[] N_C; return false; }
    post_refinement(correspondence, src_corr_pts, des_corr_pts,
                    best_est, best_score, inlier_thresh, 20, "MAE");
    pose = best_est;
    delete[] N_C;
    return true;
}
"""
    )
    clean = re.sub(r"^\s*#include[^\n]*", "", masked(code), flags=re.MULTILINE)
    forbidden = [
        "GTmat",
        "GT_cmp_mode",
        "true_corre",
        "evaluation_est",
        "calculate_gt_overlap",
        "RMSE_compute",
        "Corres_Viewer_Score",
        "visualization",
        "fopen",
        "ifstream",
    ]
    assert not any(re.search(r"\b" + word + r"\b", clean) for word in forbidden), [
        word for word in forbidden if re.search(r"\b" + word + r"\b", clean)
    ]
    (BUILD / "mac_core.inc").write_text(code)
    (BUILD / "orchestration_extraction.diff").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                core.splitlines(True),
                fromfile="official_orchestration",
                tofile="GT_free_orchestration",
            )
        )
    )
    return dict(
        forbidden_tokens_absent=forbidden,
        source_core_sha256=digest(BUILD / "mac_core.inc"),
        extraction_start_line=text[:start].count("\n") + 1,
        extraction_end_line=text[:end].count("\n"),
        explicit_changes=[
            "Remove GT hypothesis branches, retain their original score-only else blocks",
            "Remove label counting/logging and RE/TE initialization",
            "No GT acceptance or GT-conditioned rollback; retain official residual-only post_refinement",
            "Fix int-counter memset byte count in extracted clique helper",
            "No-positive-score and SE3 failure status; never fabricate a pose",
        ],
        parameters=dict(
            indoor_profile="published learned-correspondence predator branch, not Predator features",
            inlier_thresh_m=0.1,
            graph_score_floor=0.999,
            sc2=True,
            metric="MAE",
            min_clique_size=3,
            max_clique_size=0,
            max_est_num="INT_MAX",
            graph_reduction="upstream cluster_threshold > 3 and N > 50",
            post_refinement_iterations=20,
            add_overlap=False,
            low_inlieratio=False,
            arbitrary_subsampling=False,
            time_cap=None,
            clique_cap=None,
            cpu_threads=2,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    snapshot = json.loads((ROOT / "snapshot_inventory.json").read_text())["MAC"]
    source = ROOT / Path(snapshot["path"]) / "Linux"
    hashes = {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    audit = generate(source)
    prefix = ROOT / "native_deps/mac_linux"
    lib = prefix / "usr/lib/x86_64-linux-gnu"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(
        map(
            str,
            [prefix / "lib", lib, prefix / "lib/x86_64-linux-gnu", prefix / "usr/lib"],
        )
    )
    env.update(
        OMP_NUM_THREADS="2",
        OMP_THREAD_LIMIT="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    cmake = f'''cmake_minimum_required(VERSION 3.22)
project(MACLinuxAdapter LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 14)
find_package(PCL REQUIRED)
find_package(igraph 0.10.6 EXACT REQUIRED)
find_package(OpenMP REQUIRED)
include_directories(${{PCL_INCLUDE_DIRS}} "{source}" "{BUILD}")
link_directories(${{PCL_LIBRARY_DIRS}})
add_definitions(${{PCL_DEFINITIONS}})
add_executable(MAC_linux_adapter "{ROOT / "mac_linux_adapter.cpp"}"
 "{source / "PCR.cpp"}" "{source / "funcs.cpp"}" "{source / "desc_dec.cpp"}")
target_compile_options(MAC_linux_adapter PRIVATE -include boost/random.hpp -ffunction-sections -fdata-sections)
target_link_options(MAC_linux_adapter PRIVATE -Wl,--gc-sections -Wl,-Map={BUILD / "adapter.map"})
target_link_libraries(MAC_linux_adapter PRIVATE ${{PCL_LIBRARIES}} igraph::igraph OpenMP::OpenMP_CXX)
'''
    (BUILD / "CMakeLists.txt").write_text(cmake)
    executable = BUILD / "bin/MAC_linux_adapter"
    log = BUILD / ("build_" + str(time.time_ns()) + ".log")
    if not args.audit_only:
        with log.open("w") as output:
            for command in [
                [
                    "cmake",
                    "-S",
                    str(BUILD),
                    "-B",
                    str(BUILD / "bin"),
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_PREFIX_PATH=" + str(prefix) + ";" + str(prefix / "usr"),
                    "-DCMAKE_FIND_ROOT_PATH=" + str(prefix),
                    "-DCMAKE_LIBRARY_PATH=" + str(lib),
                    "-DCMAKE_INCLUDE_PATH=" + str(prefix / "usr/include"),
                    "-DVTK_DIR=" + str(lib / "cmake/vtk-9.1"),
                ],
                ["cmake", "--build", str(BUILD / "bin"), "-j", "2"],
            ]:
                print(json.dumps(command), flush=True)
                result = subprocess.run(
                    command, env=env, stdout=output, stderr=subprocess.STDOUT
                )
                if result.returncode:
                    raise RuntimeError("Build failed; retained log: " + str(log))
    symbols = subprocess.check_output(["nm", "-C", str(executable)], text=True)
    banned = [
        "evaluation_est(",
        "calculate_gt_overlap(",
        "RMSE_compute(",
        "registration(",
        "visualization(",
        "Corres_Viewer_Score(",
    ]
    assert not any(token in symbols for token in banned)
    for token in [
        "Graph_construction(",
        "find_largest_clique_of_node(",
        "evaluation_trans(",
        "post_refinement(",
    ]:
        assert token in symbols, token
    (BUILD / "linked_symbols.txt").write_text(symbols)
    ldd = subprocess.check_output(["ldd", str(executable)], env=env, text=True)
    assert "not found" not in ldd
    (BUILD / "ldd.txt").write_text(ldd)
    assert hashes == {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    audit.update(
        built=True,
        static_audit_passed=True,
        runtime_audit_passed=False,
        audit_kind="source extraction checks plus independent linked-symbol boundary inspection; no separate reviewer",
        upstream_source_unmodified=True,
        source_path=str(source),
        commit=snapshot["commit"],
        source_hashes=hashes,
        executable=str(executable),
        executable_sha256=digest(executable),
        driver_sha256=digest(ROOT / "mac_linux_adapter.cpp"),
        build_script_sha256=digest(__file__),
        linked_forbidden_symbols_absent=banned,
        LD_LIBRARY_PATH=env["LD_LIBRARY_PATH"],
        build_log=str(log),
        label="Full official Linux C++ MAC core, GT-free headless derivative; shared CAST correspondences",
    )
    (BUILD / "build_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
