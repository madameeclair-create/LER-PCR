import json
from pathlib import Path
import subprocess
import sys
import sysconfig

from benchmark_common import ROOT, read, sha


def main():
    repo = Path(read(ROOT / "snapshot_inventory.json")["TEASER"]["path"])
    target = ROOT / "deps" / ("teaser_status" + sysconfig.get_config_var("EXT_SUFFIX"))
    cmd = [
        "g++",
        "-O2",
        "-std=c++14",
        "-shared",
        "-fPIC",
        "-I" + str(ROOT / "deps/pybind11/include"),
        "-I" + sysconfig.get_paths()["include"],
        "-I" + str(ROOT / "native_deps/eigen/usr/include/eigen3"),
        "-I" + str(repo / "teaser/include"),
        str(ROOT / "teaser_status.cpp"),
        "-o",
        str(target),
    ]
    subprocess.run(cmd, check=True)
    sys.path[:0] = [
        str(ROOT / "deps"),
        str(ROOT / "build/teaser/python/teaserpp_python"),
    ]
    import _teaserpp
    import teaser_status

    assert teaser_status.valid(teaser_status.status_only_test_solution(True)) is True
    assert teaser_status.valid(teaser_status.status_only_test_solution(False)) is False
    result = dict(
        passed=True,
        binary_sha256=sha(target),
        source_sha256=sha(ROOT / "teaser_status.cpp"),
        semantics="Read original public C++ RegistrationSolution.valid; no solver changes",
        valid_and_invalid_binding_tests_passed=True,
    )
    (ROOT / "teaser_status_build_audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
