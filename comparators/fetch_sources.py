"""Fetch the exact external solver revisions used by the benchmark."""

import json
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parent
    for name, row in json.loads((root / "snapshot_inventory.json").read_text()).items():
        dest = root / row["path"]
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--no-checkout", row["url"], str(dest)], check=True
            )
            subprocess.run(
                ["git", "-C", str(dest), "checkout", "--detach", row["commit"]],
                check=True,
            )
        commit = subprocess.check_output(
            ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != row["commit"]:
            raise ValueError(f"{name} checkout differs from the pinned commit")
        print(name, commit)


if __name__ == "__main__":
    main()
