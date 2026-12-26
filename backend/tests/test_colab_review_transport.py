"""Offline exercise of the dedicated GPU test harness. No CLI or media leaves this test."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from collections import Counter

import pytest

pytest.importorskip("audit_validation")
from audit_validation import detached_review as transport, review
from audit_validation.verified_review import LABEL


def test_launcher_survives_exit_and_repeated_launch(tmp_path):
    (tmp_path / "review_job.py").write_text(
        'from pathlib import Path\nimport time\n'
        'with Path("starts").open("a") as f: f.write("x")\n'
        'time.sleep(.2)\nPath("finished").touch()\n')
    bootstrap = tmp_path / "boot.py"
    bootstrap.write_text(Path(transport.__file__).read_text() + "\nlaunch(" + repr(str(tmp_path)) + ")")
    subprocess.run([sys.executable, str(bootstrap)], check=True)
    subprocess.run([sys.executable, str(bootstrap)], check=True)
    for _ in range(100):
        if (tmp_path / "finished").exists():
            break
        time.sleep(.02)
    assert (tmp_path / "finished").is_file()
    assert (tmp_path / "starts").read_text() == "x"


@pytest.mark.parametrize("partial", [False, True])
def test_same_vm_after_lost_ack_and_atomic_results(tmp_path, monkeypatch, partial):
    orig = review.BASE
    monkeypatch.setattr(review, "BASE", tmp_path)
    for n in ("review_remote.py", "detached_review.py"):
        shutil.copyfile(orig / n, tmp_path / n)
    folder = tmp_path / review.SESSION
    (folder / "crops").mkdir(parents=True)
    events = [dict(id=f"e{i}", apex_crop=f"p{i}.jpg", peak_z_score=i) for i in range(8)]
    for e in events:
        (folder / "crops" / e["apex_crop"]).write_bytes(b"synthetic")
    (folder / "analysis.json").write_text(json.dumps({"micro_expressions":events}))
    monkeypatch.setattr(review.cli, "_PENDING_DIR", tmp_path / "pending")
    monkeypatch.setattr(review.cli, "_ACTIVE_COLAB_SESSIONS", set())
    monkeypatch.setattr(review, "poll", lambda f, notify: transport.poll(f, interval=0, notify=notify))
    monkeypatch.setattr(review.time, "sleep", lambda *_: None)
    operations = Counter()
    instances = set()

    def fake_cli(args, **kwargs):
        verb = args[0]
        instances.add(args[2])
        operations[verb] += 1
        if verb == "exec":
            return 1, "", "connection was lost"
        if verb == "download":
            out = Path(args[-1])
            if args[-2].endswith("review_state.json"):
                if operations["download"] == 1:
                    return 1, "", "not yet available"
                data = {"state":"done", "stage":"notes ready", "gpu":"T4"}
            else:
                data = {e["id"]:LABEL + "synthetic" for e in events}
                if partial:
                    data[events[0]["id"]] = LABEL
            out.write_text(json.dumps(data))
        return 0, "", ""

    monkeypatch.setattr(review.cli, "_run_colab", fake_cli)
    if partial:
        with pytest.raises(ValueError, match="missing"):
            review.main(True)
    else:
        review.main(True)
    assert len(instances) == 1
    assert operations["new"] == operations["stop"] == 1 and operations["exec"] == 2
    assert not list((tmp_path / "pending").iterdir())
    assert (tmp_path / "notes.json").exists() != partial
    assert (tmp_path / "8张切片复核.html").exists() != partial
