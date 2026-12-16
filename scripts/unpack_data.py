"""Restore the gzip-compressed data files and verify every data file against data/MANIFEST.sha256.

Usage:
    python -m scripts.unpack_data            # decompress missing files, then verify
    python -m scripts.unpack_data --force    # overwrite existing decompressed files
"""
import argparse
import gzip
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "MANIFEST.sha256"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite files that already exist")
    args = ap.parse_args()

    restored = 0
    for gz in sorted([*(ROOT / "data").rglob("*.gz"), *(ROOT / "experiments").rglob("*.gz")]):
        target = gz.with_suffix("")
        if target.exists() and not args.force:
            continue
        with gzip.open(gz, "rb") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        restored += 1
        print(f"restored {target.relative_to(ROOT).as_posix()}")

    bad = []
    entries = [line.split(maxsplit=1) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    for digest, rel in entries:
        path = ROOT / rel.strip()
        if not path.exists() or sha256(path) != digest:
            bad.append(rel.strip())
    print(f"{restored} file(s) restored; {len(entries) - len(bad)}/{len(entries)} file(s) match MANIFEST.sha256")
    if bad:
        print("missing or changed:\n  " + "\n  ".join(bad), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
