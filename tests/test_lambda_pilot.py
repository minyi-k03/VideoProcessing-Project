"""λ 파일럿 선택 규칙(T4.2, ADR-0004) 바깥 동작 테스트.

합성 요약 기록만 쓴다. 여기 쓰인 PSNR(Y)·에지 PSNR 값, λ 후보, 시드는 테스트용 합성 값이며 공정 비교 조건이 아니다.

규칙: 시드별로 (A − 같은 시드 베이스라인)의 PSNR(Y) 차이를 테스트셋 평균한 뒤 시드 평균(Δ)으로 후보를 비교한다.
Δ가 0보다 크고 최고 Δ와의 차이가 최고 후보의 시드 간 편차(최대−최소) 이내인 후보 중 가장 작은 λ를 고른다.
최고 Δ가 같은 후보가 여럿이면 시드 간 편차가 가장 작은 후보를 최고 후보로 본다.
모든 후보의 Δ가 0 이하면 고르지 않는다(사람에게 보고).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import torch
import yaml

from experiment_helpers import args_for
from sr_pipeline.engine.lambda_pilot import (
    bind_run_artifacts,
    check_run_settings,
    prepare_lambda_pilot_run,
    record_run_settings,
    select_lambda,
    settings_sha256,
    text_sha256,
    write_fair_copy,
)
from sr_pipeline.engine.trainer import STATE_FILENAME

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_PILOT = REPO_ROOT / "results" / "pilot" / "lambda_pilot"  # T4.2에서 커밋된 실제 λ 파일럿 기록(12회)
DATASETS = ["S", "T"]
SEEDS = [0, 1]


def _rows(psnr_y: dict[tuple[int, str], float], edge: float = 20.0) -> pd.DataFrame:
    """{(seed, dataset): psnr_y} → 요약 기록 표."""
    return pd.DataFrame(
        [{"seed": s, "dataset": d, "psnr_y": v, "edge_psnr": edge} for (s, d), v in psnr_y.items()]
    )


def _flat(value: float, seeds=SEEDS) -> dict[tuple[int, str], float]:
    return {(s, d): value for s in seeds for d in DATASETS}


def _select(baseline: pd.DataFrame, candidates: dict[float, pd.DataFrame]) -> dict:
    return select_lambda(baseline, candidates, datasets=DATASETS, seeds=SEEDS)


def test_picks_candidate_with_clearly_best_gain():
    baseline = _rows(_flat(30.0))
    result = _select(baseline, {0.01: _rows(_flat(30.1)), 0.1: _rows(_flat(30.5)), 1.0: _rows(_flat(30.2))})
    assert result["selected_lambda"] == 0.1
    assert result["candidates"]["0.1"]["delta_psnr_y"] == pytest.approx(0.5)


def test_delta_is_taken_against_the_baseline_of_the_same_seed():
    baseline = _rows({(0, "S"): 30.0, (0, "T"): 30.0, (1, "S"): 40.0, (1, "T"): 40.0})
    candidate = _rows({(0, "S"): 30.5, (0, "T"): 30.5, (1, "S"): 40.5, (1, "T"): 40.5})
    result = _select(baseline, {0.1: candidate})
    assert result["candidates"]["0.1"]["delta_psnr_y_by_seed"] == {"0": pytest.approx(0.5), "1": pytest.approx(0.5)}
    assert result["candidates"]["0.1"]["seed_spread"] == pytest.approx(0.0)


def test_datasets_are_averaged_with_equal_weight_before_seeds():
    baseline = _rows(_flat(30.0))
    candidate = _rows({(s, d): 30.0 + (1.0 if d == "S" else 0.0) for s in SEEDS for d in DATASETS})
    assert _select(baseline, {0.1: candidate})["candidates"]["0.1"]["delta_psnr_y"] == pytest.approx(0.5)


def test_within_seed_spread_the_smaller_lambda_wins():
    baseline = _rows(_flat(30.0))
    # λ=0.3: Δ 0.30(시드 0: 0.40, 시드 1: 0.20 → 편차 0.20). λ=0.1: Δ 0.15 → 최고와 0.15 차이 ≤ 0.20 → 더 작은 0.1 선택
    best = _rows({(0, "S"): 30.4, (0, "T"): 30.4, (1, "S"): 30.2, (1, "T"): 30.2})
    close = _rows(_flat(30.15))
    far = _rows(_flat(30.05))
    result = _select(baseline, {0.3: best, 0.1: close, 0.01: far})
    assert result["selected_lambda"] == 0.1
    assert result["candidates"]["0.01"]["eligible"] is False
    assert result["candidates"]["0.3"]["eligible"] is True


def test_candidate_without_gain_is_never_selected_even_when_seed_spread_is_large():
    baseline = _rows(_flat(30.0))
    # λ=0.3: 시드 0 Δ=+0.045, 시드 1 Δ=-0.005 → Δ=0.02, 시드 간 편차 0.05 → 단순 임계는 -0.03
    best = _rows({(0, "S"): 30.045, (0, "T"): 30.045, (1, "S"): 29.995, (1, "T"): 29.995})
    losing = _rows(_flat(29.98))  # λ=0.01: Δ=-0.02 (임계 안이지만 이득이 없다)
    result = _select(baseline, {0.3: best, 0.01: losing})
    assert result["selected_lambda"] == 0.3
    assert result["candidates"]["0.01"]["eligible"] is False


def test_equal_best_delta_prefers_smaller_lambda():
    baseline = _rows(_flat(30.0))
    result = _select(baseline, {1.0: _rows(_flat(30.3)), 0.1: _rows(_flat(30.3))})
    assert result["selected_lambda"] == 0.1


def test_no_gain_anywhere_selects_nothing():
    baseline = _rows(_flat(30.0))
    result = _select(baseline, {0.1: _rows(_flat(30.0)), 1.0: _rows(_flat(29.5))})
    assert result["selected_lambda"] is None
    assert "Δ" in result["reason"] or "이득" in result["reason"]


def test_result_records_rule_edge_gain_and_limitations():
    baseline = _rows(_flat(30.0), edge=20.0)
    result = _select(baseline, {0.1: _rows(_flat(30.2), edge=20.5)})
    assert result["candidates"]["0.1"]["delta_edge_psnr"] == pytest.approx(0.5)
    assert result["datasets"] == DATASETS and result["seeds"] == SEEDS
    assert result["rule"]
    assert any("테스트셋" in item for item in result["limitations"])


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b, c: (b.iloc[:-1], c), "누락"),
        (lambda b, c: (b, pd.concat([c, c.iloc[:1]], ignore_index=True)), "중복"),
        (lambda b, c: (b, c.assign(psnr_y=float("nan"))), "PSNR"),
    ],
)
def test_incomplete_or_invalid_records_are_rejected(mutate, message):
    baseline, candidate = mutate(_rows(_flat(30.0)), _rows(_flat(30.1)))
    with pytest.raises(ValueError, match=message):
        _select(baseline, {0.1: candidate})


def test_requires_at_least_one_candidate():
    with pytest.raises(ValueError, match="후보"):
        _select(_rows(_flat(30.0)), {})


def test_equal_best_delta_uses_the_candidate_with_smaller_seed_spread_as_best():
    baseline = _rows(_flat(30.0))
    # λ=0.1과 λ=0.3이 최고 Δ 0.375로 같다. 편차가 작은 0.3(편차 0)을 최고 후보로 보면 임계는 0.375 → λ=0.01(Δ 0.25)은 적격이 아니다.
    noisy = _rows({(0, "S"): 30.5, (0, "T"): 30.5, (1, "S"): 30.25, (1, "T"): 30.25})
    steady = _rows(_flat(30.375))
    result = _select(baseline, {0.01: _rows(_flat(30.25)), 0.1: noisy, 0.3: steady})
    assert result["candidates"]["0.01"]["eligible"] is False
    assert result["selected_lambda"] == 0.1
    assert "편차가 가장 작은" in result["rule"]


@pytest.mark.parametrize(
    "datasets, seeds, message",
    [(DATASETS, [0, 0, 1], "시드"), (DATASETS, [], "시드"), (["S", "S", "T"], SEEDS, "테스트셋"), ([], SEEDS, "테스트셋")],
)
def test_empty_or_duplicated_seeds_or_datasets_are_rejected(datasets, seeds, message):
    with pytest.raises(ValueError, match=message):
        select_lambda(_rows(_flat(30.0)), {0.1: _rows(_flat(30.3))}, datasets=datasets, seeds=seeds)


@pytest.mark.parametrize("edge_lambda", [0.0, -0.1, float("nan"), float("inf"), True])
def test_lambda_must_be_a_finite_positive_number(edge_lambda):
    with pytest.raises(ValueError, match="λ"):
        _select(_rows(_flat(30.0)), {edge_lambda: _rows(_flat(30.3))})


@pytest.mark.parametrize("bad_value", [True, "30.5"])
def test_non_numeric_metric_values_are_rejected(bad_value):
    candidate = _rows(_flat(30.3)).astype({"psnr_y": object})
    candidate.loc[0, "psnr_y"] = bad_value
    with pytest.raises(ValueError, match="PSNR"):
        _select(_rows(_flat(30.0)), {0.1: candidate})


def test_limitations_state_the_actual_number_of_seeds():
    seeds = [0, 1, 2]
    baseline = _rows(_flat(30.0, seeds))
    result = select_lambda(baseline, {0.1: _rows(_flat(30.3, seeds))}, datasets=DATASETS, seeds=seeds)
    assert any("3개" in item for item in result["limitations"])


# ---- CLI: 폴더 구조에서 읽기 ----


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("select_lambda_cli", REPO_ROOT / "scripts" / "select_lambda.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fair(edge_lambda: float, **overrides) -> dict:
    pilot = {"patch_pool_id": "pool_x", "epochs": 3, "batch_size": 4, "learning_rate": 0.001, "edge_loss_lambda": edge_lambda}
    pilot.update(overrides)
    return {"fixed_rules": {"datasets": DATASETS, "seeds": [0, 1, 2]}, "pilot_determined": pilot}


def _write_candidate(root: Path, name: str, edge_lambda: float, config_id: str, psnr: float, **fair_overrides) -> None:
    folder = root / name
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    fair = _fair(edge_lambda, **fair_overrides)
    (folder / "fair.yaml").write_text(yaml.safe_dump(fair), encoding="utf-8")
    for seed in SEEDS:
        record_run_settings(folder, fair, config_id, seed)  # 노트북 셀 4처럼 실행 직전에 설정 해시를 남긴다
        run = folder / "runs" / f"c0-{config_id}-s{seed}"
        run.mkdir()
        meta = {"run_id": run.name, "commit": "c0", "config_id": config_id, "patch_pool_id": "pool_x", "status": "complete"}
        _rows({(seed, d): psnr for d in DATASETS}).assign(**meta).to_csv(run / "summary.csv", index=False)
        log = {**meta, "seed": seed, "epochs_done": 3, "epochs_total": 3}
        (run / "train_log.json").write_text(json.dumps(log), encoding="utf-8")
        bind_run_artifacts(folder, fair, config_id, seed)  # 노트북 셀 4처럼 실행이 끝나면 산출물 해시를 묶는다


def _edit_summary(run: Path, **columns) -> None:
    summary = pd.read_csv(run / "summary.csv", dtype=str)
    for key, value in columns.items():
        summary[key] = value
    summary.to_csv(run / "summary.csv", index=False)


def _edit_log(run: Path, **fields) -> None:
    log = json.loads((run / "train_log.json").read_text(encoding="utf-8"))
    log.update(fields)
    (run / "train_log.json").write_text(json.dumps(log), encoding="utf-8")


def _main(root: Path, tmp_path: Path) -> dict:
    return _load_cli().main(["--root", str(root), "--seeds", "0", "1", "--out", str(tmp_path / "o.json")])


def _build_root(tmp_path: Path, **candidate_overrides) -> Path:
    root = tmp_path / "lambda_pilot"
    _write_candidate(root, "baseline", 0.0, "baseline", 30.0)
    _write_candidate(root, "lambda_0.1", 0.1, "A", 30.5, **candidate_overrides)
    _write_candidate(root, "lambda_1", 1.0, "A", 30.2)
    return root


def test_cli_selects_lambda_from_run_folders_and_is_reproducible(tmp_path: Path):
    root = _build_root(tmp_path)
    out = tmp_path / "lambda_pilot.json"
    args = ["--root", str(root), "--seeds", "0", "1", "--out", str(out)]
    first = _load_cli().main(args)
    text = out.read_text(encoding="utf-8")
    assert first["selected_lambda"] == 0.1
    _load_cli().main(args)
    assert out.read_text(encoding="utf-8") == text  # 같은 기록이면 바이트까지 같다


def test_cli_takes_lambda_from_fair_copy_not_from_folder_name(tmp_path: Path):
    root = tmp_path / "lambda_pilot"
    _write_candidate(root, "baseline", 0.0, "baseline", 30.0)
    _write_candidate(root, "lambda_0.1", 0.25, "A", 30.5)  # 폴더 이름과 다른 λ의 사본으로 실행한 기록
    _write_candidate(root, "lambda_1", 1.0, "A", 30.2)
    result = _load_cli().main(["--root", str(root), "--seeds", "0", "1", "--out", str(tmp_path / "o.json")])
    assert result["selected_lambda"] == 0.25


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda tmp: _build_root(tmp, epochs=99), "epochs"),  # λ 외 학습 조건이 다르면 비교가 공정하지 않다
        (lambda tmp: _unfinished_root(tmp), "complete"),
    ],
)
def test_cli_rejects_unfair_or_unfinished_pilot(tmp_path: Path, build, message):
    root = build(tmp_path)
    with pytest.raises(ValueError, match=message):
        _load_cli().main(["--root", str(root), "--seeds", "0", "1", "--out", str(tmp_path / "o.json")])


def _unfinished_root(tmp_path: Path) -> Path:
    root = _build_root(tmp_path)
    unfinished_folder = root / "lambda_1"
    for log in unfinished_folder.glob("runs/*/train_log.json"):
        data = json.loads(log.read_text(encoding="utf-8"))
        data["status"] = "incomplete"
        log.write_text(json.dumps(data), encoding="utf-8")
    return root


def _swap_summary_seeds(root: Path) -> None:
    runs = root / "lambda_0.1" / "runs"
    _edit_summary(runs / "c0-A-s0", seed="1")
    _edit_summary(runs / "c0-A-s1", seed="0")


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda root: _edit_summary(root / "lambda_0.1" / "runs" / "c0-A-s0", config_id="WRONG_CFG"), "config_id"),
        (lambda root: _edit_summary(root / "lambda_0.1" / "runs" / "c0-A-s0", status="incomplete"), "complete"),
        (_swap_summary_seeds, "seed"),
        (lambda root: _edit_summary(root / "lambda_0.1" / "runs" / "c0-A-s0", commit="c1"), "commit"),
        (lambda root: _edit_summary(root / "lambda_0.1" / "runs" / "c0-A-s0", patch_pool_id="pool_y"), "patch_pool_id"),
    ],
)
def test_cli_rejects_summary_that_disagrees_with_its_train_log(tmp_path: Path, corrupt, message):
    root = _build_root(tmp_path)
    corrupt(root)
    with pytest.raises(ValueError, match=message):
        _main(root, tmp_path)


@pytest.mark.parametrize("column", ["run_id", "commit", "config_id", "patch_pool_id", "status"])
def test_cli_rejects_summary_without_meta_column(tmp_path: Path, column):
    # 메타 열이 없으면 train_log.json과 대조할 수 없으므로 건너뛰지 않고 거부한다.
    root = _build_root(tmp_path)
    run = root / "lambda_0.1" / "runs" / "c0-A-s0"
    summary = pd.read_csv(run / "summary.csv", dtype=str)
    summary.drop(columns=[column]).to_csv(run / "summary.csv", index=False)
    with pytest.raises(ValueError, match=column):
        _main(root, tmp_path)


def test_cli_rejects_summary_with_only_metric_columns(tmp_path: Path):
    # 교차 검증 재현: 지표 4열만 남긴 summary.csv가 대조 없이 통과했다.
    root = _build_root(tmp_path)
    run = root / "lambda_0.1" / "runs" / "c0-A-s0"
    summary = pd.read_csv(run / "summary.csv", dtype=str)
    summary[["seed", "dataset", "psnr_y", "edge_psnr"]].to_csv(run / "summary.csv", index=False)
    with pytest.raises(ValueError, match="summary.csv"):
        _main(root, tmp_path)


@pytest.mark.parametrize("key, value", [("commit", None), ("commit", ""), ("patch_pool_id", None), ("patch_pool_id", " ")])
def test_cli_rejects_runs_without_commit_or_patch_pool(tmp_path: Path, key, value):
    root = _build_root(tmp_path)
    for run in sorted((root).glob("*/runs/*")):
        _edit_log(run, **{key: value})
        _edit_summary(run, **{key: value})
    with pytest.raises(ValueError, match=key):
        _main(root, tmp_path)


def test_cli_rejects_runs_on_a_patch_pool_other_than_the_fair_copy(tmp_path: Path):
    root = _build_root(tmp_path)
    for folder in sorted(root.iterdir()):
        fair = yaml.safe_load((folder / "fair.yaml").read_text(encoding="utf-8"))
        fair["pilot_determined"]["patch_pool_id"] = "pool_other"
        (folder / "fair.yaml").write_text(yaml.safe_dump(fair), encoding="utf-8")
    with pytest.raises(ValueError, match="patch_pool_id"):
        _main(root, tmp_path)


def test_cli_fails_on_candidate_folder_without_fair_copy(tmp_path: Path):
    root = _build_root(tmp_path)
    (root / "lambda_0.1" / "fair.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="fair.yaml"):
        _main(root, tmp_path)


def test_cli_rejects_infinite_lambda_in_fair_copy(tmp_path: Path):
    root = _build_root(tmp_path)
    (root / "lambda_0.1" / "fair.yaml").write_text(yaml.safe_dump(_fair(float("inf"))), encoding="utf-8")
    with pytest.raises(ValueError, match="edge_loss_lambda"):
        _main(root, tmp_path)


def test_cli_rejects_records_whose_epochs_differ_from_the_fair_copy(tmp_path: Path):
    # 노트북이 모든 사본을 새 에폭으로 다시 써도, 기록(train_log.json)의 에폭과 다르면 거부한다.
    root = _build_root(tmp_path)
    for path in root.glob("*/fair.yaml"):
        fair = yaml.safe_load(path.read_text(encoding="utf-8"))
        fair["pilot_determined"]["epochs"] = 40
        path.write_text(yaml.safe_dump(fair), encoding="utf-8")
    with pytest.raises(ValueError, match="epochs"):
        _main(root, tmp_path)


def test_cli_requires_candidate_folders_to_match_the_requested_lambdas(tmp_path: Path):
    root = _build_root(tmp_path)  # 후보 폴더: λ 0.1, 1.0
    args = ["--root", str(root), "--seeds", "0", "1", "--out", str(tmp_path / "o.json")]
    assert _load_cli().main(args + ["--lambdas", "0.1", "1.0"])["selected_lambda"] == 0.1
    # 이번 후보 목록에 없는 이전 폴더(λ=1.0)가 남아 있으면 섞지 않고 멈춘다.
    with pytest.raises(ValueError, match="λ"):
        _load_cli().main(args + ["--lambdas", "0.1"])
    with pytest.raises(ValueError, match="λ"):
        _load_cli().main(args + ["--lambdas", "0.1", "1.0", "3.0"])


# ---- 점검용 사본 쓰기: 완료 기록이 있으면 덮어쓰지 않는다 ----


def test_write_fair_copy_writes_when_absent_and_overwrites_while_no_records(tmp_path: Path):
    folder = tmp_path / "lambda_0.1"
    assert write_fair_copy(folder, _fair(0.1)) == "written"
    assert yaml.safe_load((folder / "fair.yaml").read_text(encoding="utf-8")) == _fair(0.1)
    assert write_fair_copy(folder, _fair(0.1, epochs=5)) == "written"  # 아직 실행 기록이 없으면 바꿔도 된다
    assert yaml.safe_load((folder / "fair.yaml").read_text(encoding="utf-8"))["pilot_determined"]["epochs"] == 5


def test_write_fair_copy_keeps_the_copy_used_by_existing_records(tmp_path: Path):
    root = _build_root(tmp_path)
    folder = root / "lambda_0.1"
    before = (folder / "fair.yaml").read_bytes()
    assert write_fair_copy(folder, _fair(0.1)) == "reused"
    assert (folder / "fair.yaml").read_bytes() == before


@pytest.mark.parametrize("changed, key", [(_fair(0.02), "edge_loss_lambda"), (_fair(0.1, epochs=40), "epochs")])
def test_write_fair_copy_refuses_to_change_the_copy_behind_existing_records(tmp_path: Path, changed, key):
    root = _build_root(tmp_path)
    folder = root / "lambda_0.1"
    before = (folder / "fair.yaml").read_bytes()
    with pytest.raises(ValueError, match=key):
        write_fair_copy(folder, changed)
    assert (folder / "fair.yaml").read_bytes() == before


def test_integer_and_float_lambda_are_different_settings(tmp_path: Path):
    # `==`는 1과 1.0을 같게 보지만 settings_sha256은 다르게 본다. 사본 대조도 해시 기준이어야
    # 재사용("reused")과 해시 대조가 서로 다른 판정을 내리지 않고, 오류가 바뀐 키를 가리킨다.
    root = _build_root(tmp_path)  # lambda_1의 사본과 기록은 λ=1.0(float)
    folder = root / "lambda_1"
    before = (folder / "fair.yaml").read_bytes()
    with pytest.raises(ValueError, match="edge_loss_lambda"):
        write_fair_copy(folder, _fair(1))
    assert (folder / "fair.yaml").read_bytes() == before
    with pytest.raises(ValueError, match="edge_loss_lambda"):
        check_run_settings(folder, _fair(1), "A", 0)
    assert write_fair_copy(folder, _fair(1.0)) == "reused"


# ---- 실행별 설정 해시: 기록을 만든 설정과 지금 설정이 같을 때만 재사용·선택한다 ----

_PLANNED = {"baseline": ("baseline", 0.0), "lambda_0.1": ("A", 0.1), "lambda_1": ("A", 1.0)}


def _settings_file(folder: Path, config_id: str, seed: int) -> Path:
    return folder / "run_settings" / f"{config_id}-s{seed}.json"


def _rewrite_all_fair_copies(root: Path, **pilot) -> None:
    for path in root.glob("*/fair.yaml"):
        fair = yaml.safe_load(path.read_text(encoding="utf-8"))
        fair["pilot_determined"].update(pilot)
        path.write_text(yaml.safe_dump(fair), encoding="utf-8")


def test_swapped_fair_copies_are_rejected_even_when_the_candidate_list_matches(tmp_path: Path):
    # 리뷰 재현 1: 두 후보의 fair.yaml만 맞바꾸면 λ가 서로 바뀐 채 후보 목록 검사를 통과했다.
    root = _build_root(tmp_path)
    first, second = root / "lambda_0.1" / "fair.yaml", root / "lambda_1" / "fair.yaml"
    first_bytes, second_bytes = first.read_bytes(), second.read_bytes()
    first.write_bytes(second_bytes)
    second.write_bytes(first_bytes)
    args = ["--root", str(root), "--seeds", "0", "1", "--lambdas", "0.1", "1.0", "--out", str(tmp_path / "o.json")]
    with pytest.raises(ValueError, match="settings_sha256"):
        _load_cli().main(args)


def test_changed_epochs_stop_reuse_and_selection_even_when_cell_3_is_skipped(tmp_path: Path):
    # 리뷰 재현 2: 에폭을 바꿔 셀 3이 멈춘 뒤 셀 4·5만 실행하면 이전 에폭 기록을 그대로 받아들였다.
    root = _build_root(tmp_path)  # 기록은 3에폭
    for name, (config_id, edge_lambda) in _PLANNED.items():
        for seed in SEEDS:
            check_run_settings(root / name, _fair(edge_lambda), config_id, seed)  # 같은 설정이면 재사용 가능
    with pytest.raises(ValueError, match="epochs"):
        write_fair_copy(root / "baseline", _fair(0.0, epochs=4))  # 셀 3은 멈춘다
    for name, (config_id, edge_lambda) in _PLANNED.items():
        for seed in SEEDS:  # 셀 4의 재사용 직전과 셀 5의 선택 직전 검사
            with pytest.raises(ValueError, match="epochs"):
                check_run_settings(root / name, _fair(edge_lambda, epochs=4), config_id, seed)


def test_copy_rewritten_to_the_new_settings_after_the_run_is_rejected(tmp_path: Path):
    # 기록에 남지 않는 학습 조건(학습률)을 모든 사본에서 똑같이 바꾸면 사본끼리·기록과의 대조는 통과한다. 해시만 잡는다.
    root = _build_root(tmp_path)
    _rewrite_all_fair_copies(root, learning_rate=0.002)
    with pytest.raises(ValueError, match="settings_sha256"):
        _main(root, tmp_path)
    with pytest.raises(ValueError, match="settings_sha256"):
        check_run_settings(root / "lambda_0.1", _fair(0.1, learning_rate=0.002), "A", 0)


def test_run_without_settings_hash_is_rejected(tmp_path: Path):
    root = _build_root(tmp_path)
    _settings_file(root / "lambda_0.1", "A", 1).unlink()
    with pytest.raises(FileNotFoundError, match="A-s1"):
        _main(root, tmp_path)
    with pytest.raises(FileNotFoundError, match="A-s1"):
        check_run_settings(root / "lambda_0.1", _fair(0.1), "A", 1)


def test_settings_hash_without_run_record_is_rejected(tmp_path: Path):
    root = _build_root(tmp_path)
    record_run_settings(root / "lambda_0.1", _fair(0.1), "A", 2)  # 시작했지만 기록이 없는 시도
    with pytest.raises(ValueError, match="A-s2"):
        _main(root, tmp_path)


@pytest.mark.parametrize("field, value", [("source", "manual"), ("seed", 1), ("config_id", "AB"), ("settings_sha256", "abc")])
def test_malformed_settings_hash_file_is_rejected(tmp_path: Path, field, value):
    root = _build_root(tmp_path)
    path = _settings_file(root / "lambda_0.1", "A", 0)
    data = json.loads(path.read_text(encoding="utf-8"))
    data[field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        _main(root, tmp_path)


def test_backfilled_settings_hash_is_accepted(tmp_path: Path):
    root = _build_root(tmp_path)
    for path in root.glob("*/run_settings/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**data, "source": "backfill"}), encoding="utf-8")
    assert _main(root, tmp_path)["selected_lambda"] == 0.1


def test_record_run_settings_writes_the_hash_of_the_copy_before_the_run(tmp_path: Path):
    folder = tmp_path / "lambda_0.1"
    write_fair_copy(folder, _fair(0.1))
    path = record_run_settings(folder, _fair(0.1), "A", 0)
    assert path == _settings_file(folder, "A", 0)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "config_id": "A", "seed": 0, "settings_sha256": settings_sha256(_fair(0.1)), "source": "run_start",
    }
    assert settings_sha256(_fair(0.1)) != settings_sha256(_fair(0.03))


def test_record_run_settings_refuses_a_copy_other_than_the_planned_settings(tmp_path: Path):
    folder = tmp_path / "lambda_0.1"
    write_fair_copy(folder, _fair(0.1))
    with pytest.raises(ValueError, match="epochs"):
        record_run_settings(folder, _fair(0.1, epochs=4), "A", 0)
    assert not (folder / "run_settings").exists()


def test_record_run_settings_refuses_to_rebind_an_existing_record(tmp_path: Path):
    root = _build_root(tmp_path)
    path = _settings_file(root / "lambda_0.1", "A", 0)
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="A-s0"):
        record_run_settings(root / "lambda_0.1", _fair(0.1), "A", 0)
    assert path.read_bytes() == before


# ---- 실행 산출물 해시: 설정 해시 파일이 그 설정으로 만든 summary.csv·train_log.json까지 묶는다 ----


def test_bind_run_artifacts_records_the_run_and_its_output_hashes(tmp_path: Path):
    root = _build_root(tmp_path)
    folder, run = root / "lambda_0.1", root / "lambda_0.1" / "runs" / "c0-A-s0"
    recorded = json.loads(_settings_file(folder, "A", 0).read_text(encoding="utf-8"))
    assert recorded["run_id"] == run.name
    assert recorded["summary_sha256"] == text_sha256(run / "summary.csv")
    assert recorded["train_log_sha256"] == text_sha256(run / "train_log.json")
    assert recorded["settings_sha256"] == settings_sha256(_fair(0.1)) and recorded["source"] == "run_start"


def test_text_sha256_ignores_crlf_line_endings(tmp_path: Path):
    # Windows 작업 트리(core.autocrlf)·Colab·git 저장본이 같은 해시를 내야 한다.
    (tmp_path / "lf.csv").write_bytes("a,b\n1,λ\n".encode("utf-8"))
    (tmp_path / "crlf.csv").write_bytes("a,b\r\n1,λ\r\n".encode("utf-8"))
    assert text_sha256(tmp_path / "lf.csv") == text_sha256(tmp_path / "crlf.csv")


def test_bind_run_artifacts_is_idempotent_and_refuses_to_rebind_other_outputs(tmp_path: Path):
    root = _build_root(tmp_path)
    folder = root / "lambda_0.1"
    path = _settings_file(folder, "A", 0)
    before = path.read_bytes()
    bind_run_artifacts(folder, _fair(0.1), "A", 0)  # 같은 산출물이면 그대로
    assert path.read_bytes() == before
    _edit_summary(folder / "runs" / "c0-A-s0", psnr_y="31.0")
    with pytest.raises(ValueError, match="summary_sha256"):
        bind_run_artifacts(folder, _fair(0.1), "A", 0)
    assert path.read_bytes() == before


def test_bind_run_artifacts_requires_one_completed_run_made_with_the_planned_settings(tmp_path: Path):
    folder = tmp_path / "lambda_0.1"
    write_fair_copy(folder, _fair(0.1))
    record_run_settings(folder, _fair(0.1), "A", 0)
    with pytest.raises(ValueError, match="A-s0"):
        bind_run_artifacts(folder, _fair(0.1), "A", 0)  # 실행 폴더가 없다
    with pytest.raises(ValueError, match="epochs"):
        bind_run_artifacts(folder, _fair(0.1, epochs=4), "A", 0)  # 사본과 다른 설정


def _copy_committed_pilot(tmp_path: Path) -> Path:
    root = tmp_path / "lambda_pilot"
    shutil.copytree(COMMITTED_PILOT, root, ignore=shutil.ignore_patterns("lambda_pilot.json"))
    return root


def _select_committed(root: Path, tmp_path: Path) -> dict:
    args = ["--root", str(root), "--seeds", "0", "1", "--lambdas", "0.01", "0.03", "0.1", "0.3", "1.0"]
    return _load_cli().main(args + ["--out", str(tmp_path / "o.json")])


def _committed_run(folder: Path, config_id: str, seed: int) -> Path:
    (run,) = (folder / "runs").glob(f"*-{config_id}-s{seed}")
    return run


def _fair_of(folder: Path) -> dict:
    return yaml.safe_load((folder / "fair.yaml").read_text(encoding="utf-8"))


def test_committed_pilot_records_are_bound_and_still_select_0_03(tmp_path: Path):
    root = _copy_committed_pilot(tmp_path)
    assert _select_committed(root, tmp_path)["selected_lambda"] == 0.03
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        config_id = "baseline" if folder.name == "baseline" else "A"
        for seed in SEEDS:
            check_run_settings(folder, _fair_of(folder), config_id, seed)


def test_summaries_swapped_between_lambda_folders_are_rejected(tmp_path: Path):
    # 리뷰 P1 재현: 구성 A의 run_id는 λ와 무관해서 두 후보의 시드 0 summary.csv만 맞바꾸면
    # 메타 열 대조와 설정 해시 대조를 모두 통과하고 선택이 0.03에서 0.01로 바뀌었다.
    root = _copy_committed_pilot(tmp_path)
    first = _committed_run(root / "lambda_0.01", "A", 0) / "summary.csv"
    second = _committed_run(root / "lambda_0.03", "A", 0) / "summary.csv"
    first_bytes, second_bytes = first.read_bytes(), second.read_bytes()
    first.write_bytes(second_bytes)
    second.write_bytes(first_bytes)
    with pytest.raises(ValueError, match="summary_sha256"):
        _select_committed(root, tmp_path)
    for name in ("lambda_0.01", "lambda_0.03"):
        with pytest.raises(ValueError, match="summary_sha256"):
            check_run_settings(root / name, _fair_of(root / name), "A", 0)


def test_changed_train_log_is_rejected(tmp_path: Path):
    root = _copy_committed_pilot(tmp_path)
    path = _committed_run(root / "lambda_0.03", "A", 1) / "train_log.json"
    log = json.loads(path.read_text(encoding="utf-8"))
    log["train_minutes"] += 1.0
    path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="train_log_sha256"):
        _select_committed(root, tmp_path)
    with pytest.raises(ValueError, match="train_log_sha256"):
        check_run_settings(root / "lambda_0.03", _fair_of(root / "lambda_0.03"), "A", 1)


def test_settings_hash_without_output_hashes_is_rejected(tmp_path: Path):
    # 실행 직전 기록(run_start)만 있고 산출물을 묶지 않은 기록은 받아들이지 않는다.
    root = _copy_committed_pilot(tmp_path)
    path = _settings_file(root / "lambda_0.03", "A", 0)
    data = json.loads(path.read_text(encoding="utf-8"))
    kept = {key: data[key] for key in ("config_id", "seed", "settings_sha256")}
    path.write_text(json.dumps({**kept, "source": "run_start"}), encoding="utf-8")
    with pytest.raises(ValueError, match="산출물 해시"):
        _select_committed(root, tmp_path)
    with pytest.raises(ValueError, match="산출물 해시"):
        check_run_settings(root / "lambda_0.03", _fair_of(root / "lambda_0.03"), "A", 0)


# ---- 셀 4의 준비·정리: 끝나지 않은 실행을 지우기 전에 설정부터 대조한다 ----


def _interrupted_run(tmp_path: Path) -> tuple[Path, Path, Path]:
    """30에폭 설정으로 학습은 끝났지만 평가 전에 끊긴 실행(summary.csv 없음)과 그 체크포인트."""
    folder = tmp_path / "lambda_pilot" / "lambda_0.1"
    fair = _fair(0.1, epochs=30)
    write_fair_copy(folder, fair)
    record_run_settings(folder, fair, "A", 0)
    run = folder / "runs" / "c0-A-s0"
    run.mkdir(parents=True)
    log = {"run_id": run.name, "config_id": "A", "seed": 0, "status": "complete", "epochs_done": 30, "epochs_total": 30}
    (run / "train_log.json").write_text(json.dumps(log), encoding="utf-8")
    checkpoint = tmp_path / "ckpt" / "lambda_0.1" / "c0-A-s0"
    checkpoint.mkdir(parents=True)
    (checkpoint / STATE_FILENAME).write_bytes(b"state")
    return folder, run, checkpoint


def test_prepare_refuses_changed_settings_before_deleting_an_interrupted_run(tmp_path: Path):
    # 리뷰 P2 재현: 셀 3을 건너뛰고 31에폭으로 셀 4를 실행하면 기록·체크포인트를 먼저 지운 뒤에야 멈췄다.
    folder, run, checkpoint = _interrupted_run(tmp_path)
    with pytest.raises(ValueError, match="epochs"):
        prepare_lambda_pilot_run(folder, _fair(0.1, epochs=31), "A", 0, checkpoint.parent)
    assert (run / "train_log.json").is_file()
    assert (checkpoint / STATE_FILENAME).is_file()


def test_prepare_refuses_an_interrupted_run_started_with_other_settings(tmp_path: Path):
    folder, run, checkpoint = _interrupted_run(tmp_path)
    path = _settings_file(folder, "A", 0)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "settings_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="settings_sha256"):
        prepare_lambda_pilot_run(folder, _fair(0.1, epochs=30), "A", 0, checkpoint.parent)
    assert (run / "train_log.json").is_file()
    assert (checkpoint / STATE_FILENAME).is_file()


def test_prepare_cleans_an_interrupted_run_with_the_same_settings(tmp_path: Path):
    folder, run, checkpoint = _interrupted_run(tmp_path)
    assert prepare_lambda_pilot_run(folder, _fair(0.1, epochs=30), "A", 0, checkpoint.parent) == "run"
    assert not run.exists() and not checkpoint.exists()
    recorded = json.loads(_settings_file(folder, "A", 0).read_text(encoding="utf-8"))
    assert recorded == {"config_id": "A", "seed": 0, "settings_sha256": settings_sha256(_fair(0.1, epochs=30)), "source": "run_start"}


def test_prepare_reuses_only_finished_runs_bound_to_their_outputs(tmp_path: Path):
    root = _build_root(tmp_path)
    folder = root / "lambda_0.1"
    assert prepare_lambda_pilot_run(folder, _fair(0.1), "A", 0, tmp_path / "ckpt") == "reuse"
    # 산출물을 묶기 전에 끊긴 완료 기록은 재사용하지도, 지우지도 않는다.
    path = _settings_file(folder, "A", 1)
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({k: data[k] for k in ("config_id", "seed", "settings_sha256", "source")}), encoding="utf-8")
    with pytest.raises(ValueError, match="산출물 해시"):
        prepare_lambda_pilot_run(folder, _fair(0.1), "A", 1, tmp_path / "ckpt")
    assert (folder / "runs" / "c0-A-s1" / "summary.csv").is_file()
    # 평가까지 끝났지만 complete가 아닌 실행(3시간 상한)은 사람이 판단하도록 지우지 않고 멈춘다.
    _edit_log(folder / "runs" / "c0-A-s0", status="incomplete")
    with pytest.raises(RuntimeError, match="incomplete"):
        prepare_lambda_pilot_run(folder, _fair(0.1), "A", 0, tmp_path / "ckpt")
    assert (folder / "runs" / "c0-A-s0" / "summary.csv").is_file()


# ---- 종단 간: run_experiment.py가 만든 실제 기록을 select_lambda.py로 읽는다 (로컬 CPU, 합성 데이터) ----


@pytest.mark.usefixtures("restore_global_random_state")
def test_select_lambda_reads_records_written_by_run_experiment(cli, prepared_data, fair_path, tmp_path):
    """노트북 셀 3~5와 같은 흐름: 폴더마다 점검용 사본을 두고, 셀 4처럼 준비 → run_experiment → 산출물 해시 묶기를 한 뒤 고른다."""
    base_fair = yaml.safe_load(fair_path.read_text(encoding="utf-8"))
    root = tmp_path / "lambda_pilot"
    for name, config_id, edge_lambda in (("baseline", "baseline", 0.0), ("lambda_0.1", "A", 0.1)):
        folder = root / name
        folder.mkdir(parents=True)
        fair = copy.deepcopy(base_fair)
        fair["pilot_determined"]["edge_loss_lambda"] = edge_lambda
        (folder / "fair.yaml").write_text(yaml.safe_dump(fair, allow_unicode=True), encoding="utf-8")
        checkpoint_dir = tmp_path / "ckpt" / name  # 구성 A의 run_id는 λ와 무관하므로 폴더마다 나눈다(노트북과 같다)
        for seed in SEEDS:
            # 노트북 셀 4: 준비(설정 대조·실행 직전 해시) → 실행 → 산출물 해시 묶기
            assert prepare_lambda_pilot_run(folder, fair, config_id, seed, checkpoint_dir) == "run"
            argv = args_for(tmp_path, folder / "fair.yaml", config=config_id, seed=seed, data_dir=prepared_data,
                            output_dir=folder / "runs", checkpoint_dir=checkpoint_dir)
            cli.main(argv)
            bind_run_artifacts(folder, fair, config_id, seed)
        runs = sorted((folder / "runs").iterdir())
        assert len(runs) == len(SEEDS)
        for run, seed in zip(runs, SEEDS):
            # 남긴 해시는 트레이너가 실행 시작 시 체크포인트에 저장한 학습 설정 해시와 같다.
            state = torch.load(checkpoint_dir / run.name / STATE_FILENAME, map_location="cpu", weights_only=True)
            recorded = json.loads(_settings_file(folder, config_id, seed).read_text(encoding="utf-8"))
            assert recorded["settings_sha256"] == state["settings_sha256"]
            # 묶인 산출물은 실제 실행이 쓴 파일이다.
            assert recorded["run_id"] == run.name
            assert recorded["summary_sha256"] == text_sha256(run / "summary.csv")
            assert recorded["train_log_sha256"] == text_sha256(run / "train_log.json")
            check_run_settings(folder, fair, config_id, seed)
            assert prepare_lambda_pilot_run(folder, fair, config_id, seed, checkpoint_dir) == "reuse"

    result = _main(root, tmp_path)

    assert list(result["candidates"]) == ["0.1"]
    assert result["datasets"] == list(base_fair["fixed_rules"]["datasets"])
    assert result["seeds"] == SEEDS
    assert set(result["candidates"]["0.1"]["delta_psnr_y_by_seed"]) == {"0", "1"}
