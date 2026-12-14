import os
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(
    os.environ.get("CAST_BASELINE_RUNTIME", Path(__file__).resolve().parent)
).resolve()


def read(path):
    value = json.loads(Path(path).read_text())
    if Path(path).name == "snapshot_inventory.json":
        for row in value.values():
            if not Path(row["path"]).is_absolute():
                row["path"] = str(ROOT / row["path"])
    return value


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
