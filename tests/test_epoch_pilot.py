"""에폭 파일럿 역산(T4.1, SPEC.md US17) 바깥 동작 테스트.

합성 학습 기록만 쓴다. 여기 쓰인 시간·설정 값은 테스트용 합성 값이며 공정 비교 조건이 아니다.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from experiment_helpers import args_for

from sr_pipeline.engine.epoch_pilot import estimate_epochs, load_train_logs

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMING = {"patch_size_hr": 96, "patches_per_epoch": 1000, "batch_size": 16}


def _log(config_id: str, train_minutes: float, epochs_done: int = 10, **overrides) -> dict:
    log = {
        "run_id": f"c0-{config_id}-s0",
        "commit": "c0",
        "config_id": config_id,
        "seed": 0,
        "patch_pool_id": "pool_x",
        "params": 100,
        "status": "complete",
        "epochs_done": epochs_done,
        "epochs_total": epochs_done,
        "train_minutes": train_minutes,
        "epoch_losses": [0.1] * epochs_done,
    }
    log.update(overrides)
    return log


def test_heaviest_config_sets_epochs_within_target():
    # baseline 6초/에폭, AC 12초/에폭 → 30분 = 1800초 / 12 = 150 에폭
    result = estimate_epochs([_log("baseline", 1.0), _log("AC", 2.0)], TIMING, target_minutes=30)
    assert result["heaviest_config_id"] == "AC"
    assert result["recommended_epochs"] == 150
    assert result["configs"]["AC"]["expected_train_minutes"] == pytest.approx(30.0)
    assert result["configs"]["baseline"]["expected_train_minutes"] == pytest.approx(15.0)
    assert result["timing_settings"] == TIMING


def test_epochs_round_down_so_heaviest_does_not_exceed_target():
    # 7초/에폭 → 1800/7 = 257.1 → 257 (258이면 30분 초과)
    result = estimate_epochs([_log("A", 7 * 10 / 60)], TIMING, target_minutes=30)
    assert result["recommended_epochs"] == 257
    assert result["configs"]["A"]["expected_train_minutes"] <= 30.0


@pytest.mark.parametrize(
    "logs, message",
    [
        ([_log("A", 1.0, status="incomplete")], "끝까지 학습하지 않은"),
        ([_log("A", 1.0), _log("A", 2.0, run_id="c0-A-s1")], "둘 이상"),
        ([_log("A", 1.0), _log("AB", 1.0, patch_pool_id="pool_y")], "patch_pool_id"),
        ([_log("A", 1.0), _log("AB", 1.0, commit="c1")], "commit"),
        ([_log("A", 0.0)], "train_minutes"),
        ([_log("A", 1.0, epochs_done=0)], "epochs_done"),
        ([_log("A", 60.0, epochs_done=1)], "목표 시간"),
    ],
)
def test_rejects_logs_that_cannot_support_estimate(logs, message):
    with pytest.raises(ValueError, match=message):
        estimate_epochs(logs, TIMING, target_minutes=30)


def test_rejects_missing_timing_settings():
    with pytest.raises(ValueError, match="batch_size"):
        estimate_epochs([_log("A", 1.0)], {**TIMING, "batch_size": None})


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("estimate_epochs_cli", REPO_ROOT / "scripts" / "estimate_epochs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_reads_run_dirs_and_writes_estimate(tmp_path):
    runs_dir = tmp_path / "runs"
    for log in (_log("baseline", 1.0), _log("ABC", 3.0)):
        (runs_dir / log["run_id"]).mkdir(parents=True)
        (runs_dir / log["run_id"] / "train_log.json").write_text(json.dumps(log), encoding="utf-8")
    fair_path = tmp_path / "fair.yaml"
    fair_path.write_text(yaml.safe_dump({"pilot_determined": {**TIMING, "epochs": 10}}), encoding="utf-8")
    out = tmp_path / "estimate.json"

    _load_cli().main(["--runs-dir", str(runs_dir), "--fair-config", str(fair_path), "--out", str(out)])

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["heaviest_config_id"] == "ABC"
    assert written["recommended_epochs"] == 100  # 18초/에폭 → 1800/18
    assert sorted(written["configs"]) == ["ABC", "baseline"]
    assert len(load_train_logs(runs_dir)) == 2


def test_load_train_logs_requires_records(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_train_logs(tmp_path)


@pytest.mark.usefixtures("restore_global_random_state")
def test_estimate_from_real_run_experiment_records(cli, prepared_data, fair_path, tmp_path):
    """노트북과 같은 흐름: run_experiment로 구성 둘을 실행한 기록에서 바로 역산한다(로컬 CPU, 합성 데이터)."""
    runs_dir = tmp_path / "runs"
    for config_id in ("baseline", "AC"):
        cli.main(args_for(tmp_path, fair_path, config=config_id, data_dir=prepared_data, output_dir=runs_dir))
    out = tmp_path / "estimate.json"

    result = _load_cli().main(["--runs-dir", str(runs_dir), "--fair-config", str(fair_path), "--out", str(out)])

    assert sorted(result["configs"]) == ["AC", "baseline"]
    assert result["heaviest_config_id"] in {"AC", "baseline"}
    assert result["recommended_epochs"] >= 1
    pilot = yaml.safe_load(fair_path.read_text(encoding="utf-8"))["pilot_determined"]
    assert result["timing_settings"] == {key: pilot[key] for key in ("patch_size_hr", "patches_per_epoch", "batch_size")}
