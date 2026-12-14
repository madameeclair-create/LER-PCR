"""Verify the source distribution or an optional model without deserializing it."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(path, digest):
    actual = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(chunk)
    if actual.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in entries or len(digest) != 64:
            raise ValueError(f"Malformed checksum for {name}")
        entries[name] = digest
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="*", help="Check one or more checkpoint paths")
    args = p.parse_args()
    try:
        if not args.files:
            entries = manifest(ROOT / "SHA256SUMS")
            for name, digest in entries.items():
                verify(ROOT / name, digest)
            print(f"Verified {len(entries)} source and benchmark files.")
        else:
            entries = manifest(ROOT / "config/checkpoints.sha256")
            for path in args.files:
                name = path.name
                if name == "cast-epoch-08-7500.pth.tar":
                    name = "cast_initial.pth.tar"
                if name not in entries:
                    raise ValueError(f"Unknown checkpoint name {name}")
                verify(path, entries[name])
                print(f"Verified {path.name}.")
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
