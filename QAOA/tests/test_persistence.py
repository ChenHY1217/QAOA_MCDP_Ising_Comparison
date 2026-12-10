"""File-write regression tests; these never execute a quantum circuit."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment_utils


def test_temporary_replace_lock_preserves_old_file_until_success(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    path.write_text('{"status": "submitted"}', encoding="utf-8")
    replace = experiment_utils.os.replace
    attempts, delays = [], []

    def briefly_locked(source, destination):
        attempts.append((source, destination))
        if len(attempts) < 3:
            assert json.loads(path.read_text())["status"] == "submitted"
            raise PermissionError("mock Windows sharing lock")
        replace(source, destination)

    monkeypatch.setattr(experiment_utils.os, "replace", briefly_locked)
    monkeypatch.setattr(experiment_utils.time, "sleep", delays.append)
    experiment_utils.write_json(path, {"status": "complete", "counts": {"00": 1024}})
    assert len(attempts) == 3
    assert delays == [0.05, 0.1]
    assert json.loads(path.read_text())["counts"] == {"00": 1024}
    assert not path.with_suffix(".json.tmp").exists()


def test_temporary_open_lock_is_also_retried(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    write_text = Path.write_text
    attempts = []

    def briefly_locked(self, *args, **kwargs):
        attempts.append(self)
        if len(attempts) == 1:
            raise PermissionError("mock temporary-file open lock")
        return write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", briefly_locked)
    monkeypatch.setattr(experiment_utils.time, "sleep", lambda _: None)
    experiment_utils.write_json(path, {"status": "complete"})
    assert len(attempts) == 2
    assert json.loads(path.read_text())["status"] == "complete"


def test_permanent_lock_stops_and_preserves_both_versions(tmp_path, monkeypatch):
    path = tmp_path / "job.json"
    path.write_text('{"status": "submitted"}', encoding="utf-8")
    attempts = []

    def always_locked(source, destination):
        attempts.append(source)
        raise PermissionError("mock permanent lock")

    monkeypatch.setattr(experiment_utils.os, "replace", always_locked)
    monkeypatch.setattr(experiment_utils.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError, match="after 10 attempts"):
        experiment_utils.write_json(path, {"status": "complete"})
    assert len(attempts) == 10
    assert json.loads(path.read_text())["status"] == "submitted"
    assert json.loads(path.with_suffix(".json.tmp").read_text())["status"] == "complete"


def test_other_io_errors_are_not_retried(tmp_path, monkeypatch):
    def disk_full(source, destination):
        raise OSError("mock disk full")

    def no_retry(_):
        pytest.fail("A non-permission error was retried")

    monkeypatch.setattr(experiment_utils.os, "replace", disk_full)
    monkeypatch.setattr(experiment_utils.time, "sleep", no_retry)
    with pytest.raises(OSError, match="disk full"):
        experiment_utils.write_json(tmp_path / "job.json", {"status": "complete"})
