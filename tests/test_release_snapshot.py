"""Verify the contents and reproducibility of source archives."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "release_snapshot.py"


@pytest.fixture
def repo(monkeypatch):
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(key, raising=False)
    with TemporaryDirectory() as directory:
        subprocess.run(["git", "init", "-q", directory], check=True)
        yield Path(directory)


def commit(repo):
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
         "commit", "--no-gpg-sign", "-qm", "test"],
        cwd=repo, check=True,
    )


def run(repo, *args):
    return subprocess.run(
        [sys.executable, SCRIPT, *args], cwd=repo, capture_output=True, text=True
    )


def test_committed_files_only_and_repeatable(repo):
    readme = repo / "README.md"
    readme.write_bytes(b"committed")
    commit(repo)
    assert run(repo, "--check").returncode == 0
    assert run(repo, "--output", "first.zip").returncode == 0
    readme.write_bytes(b"staged")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    readme.write_bytes(b"local edit")
    (repo / "data.csv").write_bytes(b"untracked")
    assert run(repo, "--output", "second.zip").returncode == 0
    assert (repo / "first.zip").read_bytes() == (repo / "second.zip").read_bytes()
    with ZipFile(repo / "second.zip") as archive:
        assert archive.namelist() == ["prism/README.md"]
        assert archive.read("prism/README.md") == b"committed"


@pytest.mark.parametrize(("path", "data"), [
    ("data.csv", b"numbers"),
    ("docs/participant.csv", b"numbers"),
    ("docs/extra.html", b"unexpected"),
    ("docs/brand/auton_logo.png", b"unreviewed replacement"),
    ("docs/illustrations/protocol.gif", b"unreviewed replacement"),
    ("docs/brand/portrait.png", b"\x00binary"),
    ("config/credentials.yaml", b"name: value"),
    ("prism/model.py", b"\x00\x01"),
    ("README.md", b"version https://git-lfs.github.com/spec/v1\n"),
    ("tools/link.py", None),
])
def test_reject_unexpected_files(repo, path, data):
    target = repo / path
    target.parent.mkdir(exist_ok=True, parents=True)
    if data is None:
        target.symlink_to("../outside")
    else:
        target.write_bytes(data)
    commit(repo)
    result = run(repo, "--check")
    assert result.returncode != 0 and path in result.stderr
    assert run(repo, "--output", "bad.zip").returncode != 0
    assert not (repo / "bad.zip").exists()
