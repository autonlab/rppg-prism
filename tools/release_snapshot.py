"""Validate a committed PRISM tree and optionally export it without Git history.

The path and file checks prevent accidental additions. Review the contents
of allowed source files and documentation separately.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile, ZipInfo


ALLOWED = re.compile(
    r"""
    README\.md | Makefile | pyproject\.toml | \.gitignore | THIRD_PARTY_NOTICES\.md
    | AGENTS\.md | CITATION\.cff
    | docs/illustrations/setup\.svg
    | docs/(?:index\.html|paper\.bib|\.nojekyll)
    | LICENSE(?:\.txt|\.md)? | licenses/[\w-][\w.+-]*\.(?:txt|md)
    | \.github/workflows/[\w-]+\.ya?ml
    | config/[\w-]+\.ya?ml
    | docs/(?:[\w-]+/)*[\w-]+\.md
    | scripts/(?:PRISM|core)\.py
    | (?:prism|tests|tools)/(?:[\w-]+/)*[\w-]+\.py
    """,
    re.VERBOSE | re.ASCII,
)
SENSITIVE = re.compile(r"credential|secret|password|token|(?:api|private)[-_]?key", re.I)
MIB = 1024 * 1024

# Only the two institutional marks and the README animation may be binary.
ANIMATION = "docs/illustrations/protocol.gif"
BINARY_ASSETS = {
    ANIMATION: "5d044c33e716906454b83d6fb9ea40ae52374bd6d90dcc89fc2947765ae7efa3",
    "docs/brand/auton_logo.png": "9679533dcaf613fa7ad3d9e5bb033a82167f2d14e255f152ecea5f0e28299298",
    "docs/brand/cmu-wordmark-horizontal-r.png": "119123359f2bb243b9abea620d21ae47ca82e7ba3a0c49b5cdf72a0b58cb6537",
}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", "--no-replace-objects", *args])


def snapshot(ref: str) -> dict[str, tuple[int, bytes]]:
    """Read tracked files from a commit, independent of the worktree."""
    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip()
    tree = git("ls-tree", "--full-tree", "-rlz", commit.decode("ascii"))
    files = {}
    for record in tree.split(b"\0"):
        if not record:
            continue
        header, raw_name = record.split(b"\t", 1)
        mode, kind, oid, size = header.split()
        name = raw_name.decode("utf-8")
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError(f"Not a regular file: {name!r}")
        if name not in BINARY_ASSETS and (not ALLOWED.fullmatch(name) or SENSITIVE.search(name)):
            raise ValueError(f"Unexpected release path: {name!r}")
        limit = 2 * MIB if name == ANIMATION else MIB
        if int(size) > limit:
            raise ValueError(f"Release file exceeds {limit} bytes: {name!r}")
        data = git("cat-file", "blob", oid.decode("ascii"))
        if name in BINARY_ASSETS:
            if sha256(data).hexdigest() != BINARY_ASSETS[name]:
                raise ValueError(f"Unexpected binary asset: {name!r}")
            files[name] = int(mode, 8), data
            continue
        if re.search(rb"[\0-\x08\x0e-\x1f]", data) or data.startswith(
            b"version https://git-lfs.github.com/spec/"
        ):
            raise ValueError(f"Binary file or Git LFS pointer: {name!r}")
        if re.search(rb"^-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----", data, re.M):
            raise ValueError(f"Private key: {name!r}")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Expected UTF-8 text: {name!r}") from exc
        files[name] = int(mode, 8), data
    if not files:
        raise ValueError("Empty release tree")
    return files


def write_zip(path: Path, files: dict[str, tuple[int, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x") as archive:
        for name, (mode, data) in sorted(files.items()):
            # ZipInfo defaults to a fixed 1980 timestamp and no compression.
            entry = ZipInfo("prism/" + name)
            entry.create_system = 3
            entry.external_attr = mode << 16
            archive.writestr(entry, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD", help="Git commit to read (default: HEAD)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Only validate the commit")
    action.add_argument("--output", type=Path, help="New ZIP path (must not exist)")
    args = parser.parse_args()
    try:
        files = snapshot(args.ref)
        if args.output:
            write_zip(args.output, files)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"Validated {len(files)} files at {args.ref}")


if __name__ == "__main__":
    main()
