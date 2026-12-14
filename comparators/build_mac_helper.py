import json
import subprocess
import sys
import sysconfig

from benchmark_common import ROOT, sha


def main():
    target = (
        ROOT / "deps" / ("mac_exact_helper" + sysconfig.get_config_var("EXT_SUFFIX"))
    )
    command = [
        "g++",
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-I" + str(ROOT / "deps/pybind11/include"),
        "-I" + sysconfig.get_paths()["include"],
        str(ROOT / "mac_exact_helper.cpp"),
        "-o",
        str(target),
    ]
    subprocess.run(command, check=True)
    result = dict(
        extension=str(target),
        source_sha256=sha(ROOT / "mac_exact_helper.cpp"),
        binary_sha256=sha(target),
        semantics="Identical clique traversal and scalar double addition order; no fast-math, thresholds or pruning added",
    )
    (ROOT / "mac_helper_build.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
