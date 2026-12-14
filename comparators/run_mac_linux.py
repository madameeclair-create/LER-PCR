import os
import hashlib
import json
from pathlib import Path
from benchmark_common import ROOT

BUILD = ROOT / "build/mac_linux_adapter"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def adapter_env():
    audit = read(BUILD / "build_audit.json")
    assert audit["built"] and audit["static_audit_passed"]
    assert sha(audit["executable"]) == audit["executable_sha256"]
    assert sha(ROOT / "mac_linux_adapter.cpp") == audit["driver_sha256"]
    env = dict(os.environ)
    env.update(
        LD_LIBRARY_PATH=audit["LD_LIBRARY_PATH"],
        OMP_NUM_THREADS="2",
        OMP_THREAD_LIMIT="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        CUDA_VISIBLE_DEVICES="",
    )
    return (audit, env)


def check_pose(path):
    import numpy as np

    pose = np.loadtxt(path)
    assert pose.shape == (4, 4) and np.isfinite(pose).all()
    rotation = pose[:3, :3]
    assert np.linalg.norm(rotation.T @ rotation - np.eye(3)) < 0.0001
    assert abs(np.linalg.det(rotation) - 1) < 0.0001
    assert np.linalg.norm(pose[3] - [0, 0, 0, 1]) < 1e-08
    return pose
