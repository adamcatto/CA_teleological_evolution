"""python -m pytest tests -q      (needs requirements-viewer.txt and pytest)"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("fastapi")

import viewer_server  # noqa: E402


def test_runs_in_outs_are_found_newest_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIEWER_ROOTS", raising=False)
    assert viewer_server.discover_sessions() == []
    for age, run in enumerate(["myrun", "outs/run_0002", "outs/run_0001"]):
        stream = tmp_path / run / "viewer" / "stream.json"
        stream.parent.mkdir(parents=True)
        stream.write_text("{}")
        os.utime(stream, (1000 - age, 1000 - age))
    (tmp_path / "outs" / "run_0003").mkdir()        # started, nothing to show yet
    assert [s["session"] for s in viewer_server.discover_sessions()] == ["myrun", "outs/run_0002", "outs/run_0001"]
