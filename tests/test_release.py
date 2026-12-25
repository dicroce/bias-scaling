"""Local package and command safeguards. No held-out images are scored here."""
import subprocess
import sys

import pytest

import reproduce as release


def test_immutable_reference_files():
    record = release.integrity()
    assert len(record["checkpoints"]) == 13
    assert release.read(release.RESULTS / "results.json") == release.read(
        release.ROOT / "paper/evidence/validation/results.json")
    assert record == release.read(release.ROOT / "paper/evidence/validation/locked.json")


def test_data_guard(tmp_path):
    archive = tmp_path / "example"
    with pytest.raises(ValueError, match="absent"):
        release.dataset(archive, "", False)
    archive.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="Wrong archive"):
        release.dataset(archive, "", True)
    assert archive.read_bytes() == b"not an archive"


def test_detect_corruption_and_refuse_overwrite(tmp_path, monkeypatch):
    path = tmp_path / "record.json"
    release.write(path, {"a": 1})
    manifest = tmp_path / "SHA256SUMS"
    manifest.write_text(release.sha(path)+"  record.json\n")
    with pytest.raises(FileExistsError):
        release.write(path, {"a": 2})
    assert release.read(path) == {"a": 1}
    monkeypatch.setattr(release, "ROOT", tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="File changed"):
        release.integrity()


def test_compare_all_nested_values():
    release.compare({"test": [1.0]}, {"test": [1.0+1e-12]})
    with pytest.raises(ValueError, match="test"):
        release.compare({"test": [0.99]}, {"test": [1.0]})
    with pytest.raises(ValueError):
        release.compare({"test": [0]}, {"test": [1]})


def test_verify_in_another_directory(tmp_path):
    completed = subprocess.run([sys.executable, str(release.ROOT / "reproduce.py"), "--verify"],
                               cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "Both panels match" in completed.stdout
    assert not list(tmp_path.iterdir())


def test_no_accidental_scoring():
    for flags in [[], ["--train", "--verify"], ["--download", "--verify"]]:
        completed = subprocess.run([sys.executable, str(release.ROOT / "reproduce.py"), *flags],
                                   capture_output=True)
        assert completed.returncode == 2
