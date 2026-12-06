"""CPU 데모의 동결 스냅샷·체크포인트 연결을 실제 CLI 흐름으로 검증."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from sr_pipeline.demo import app
from sr_pipeline.models.espcn import ESPCN

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_demo", REPO / "scripts" / "run_demo.py"
)
assert SPEC and SPEC.loader
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


def test_auto_uses_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert app.resolve_device("auto") == torch.device("cpu")
    with pytest.raises(ValueError, match="CUDA"):
        app.resolve_device("cuda")


def test_cpu_demo_requires_frozen_run_pair(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(cli, "REPO_ROOT", repo)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    shutil.copytree(REPO / "configs", repo / "configs")
    git = [
        "git",
        "-C",
        str(repo),
        "-c",
        "user.name=Demo Test",
        "-c",
        "user.email=demo@example.test",
    ]

    def run_git(*args):
        subprocess.run([*git, *args], check=True, capture_output=True)

    run_git("init", "-b", "main")
    aggregated = repo / "results" / "aggregated"
    aggregated.mkdir(parents=True)
    (aggregated / "manifest.json").write_text(
        json.dumps({"run_ids": ["synthetic-baseline", "synthetic-B"]}), encoding="utf-8"
    )
    weights = []
    for config in ("baseline", "B"):
        run_id = f"synthetic-{config}"
        run = repo / "results" / "runs" / run_id
        run.mkdir(parents=True)
        (run / "summary.csv").write_text(
            f"run_id,config_id,status,patch_pool_id,seed\n{run_id},{config},complete,pool,0\n",
            encoding="utf-8",
        )
        checkpoint = tmp_path / "weights" / run_id / "weights.pt"
        checkpoint.parent.mkdir(parents=True)
        torch.save(ESPCN(use_y_channel=config == "B").state_dict(), checkpoint)
        weights.append(checkpoint)

    run_git("add", ".")
    run_git("commit", "-m", "Synthetic snapshot")
    sample = tmp_path / "input.png"
    upload = tmp_path / "upload.jpg"
    Image.new("RGB", (12, 10), (160, 80, 40)).save(sample)
    Image.new("RGB", (10, 12), (40, 80, 160)).save(upload)
    output = tmp_path / "output"
    args = [
        "--baseline-ckpt",
        str(weights[0]),
        "--proposed-ckpt",
        str(weights[1]),
        "--proposed-config-id",
        "B",
        "--sample-dir",
        str(sample),
        "--upload",
        str(upload),
        "--output-dir",
        str(output),
    ]

    assert cli.main(args) == 1
    assert not output.exists()
    run_git("tag", "-a", cli.FREEZE_TAG, "-m", "Synthetic test tag")
    assert cli.main([*args, "--proposed-ckpt", str(weights[0])]) == 1
    assert not output.exists()

    backup_args = [*args, "--backup-video", "--ffmpeg"]
    assert cli.main([*backup_args, str(tmp_path / "missing-ffmpeg")]) == 1
    assert not output.exists()

    assert cli.main(args) == 0
    record = json.loads((output / "demo_record.json").read_text())
    assert record["device"] == "cpu"
    assert record["baseline_run_id"] == "synthetic-baseline"
    assert record["proposed_run_id"] == "synthetic-B"
    assert record["comparisons"] == [
        "01_input_comparison.png",
        "02_upload_comparison.png",
    ]
    for name in record["comparisons"]:
        with Image.open(output / name) as rendered:
            assert rendered.size == (1440, 900)
            assert rendered.getbbox()

    (output / "demo_backup.mp4").write_bytes(b"previous backup")
    previous = {path.name: path.read_bytes() for path in output.iterdir()}
    Image.new("RGB", (12, 10), (0, 0, 255)).save(sample)

    def fail_encoder(command, *, check):
        assert check
        Path(command[-1]).write_bytes(b"partial video")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(app, "subprocess", SimpleNamespace(run=fail_encoder))
    assert cli.main([*backup_args, shutil.which("git")]) == 1
    assert {path.name: path.read_bytes() for path in output.iterdir()} == previous
    assert not list(tmp_path.glob(".sr-demo-*"))
