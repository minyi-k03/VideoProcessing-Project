"""λ 파일럿 선택 규칙(T4.2, ADR-0004) 바깥 동작 테스트.

합성 요약 기록만 쓴다. 여기 쓰인 PSNR 값·λ 후보·시드는 테스트용 합성 값이며 공정 비교 조건이 아니다.

규칙: 시드별로 (A − 같은 시드 베이스라인)의 PSNR(Y) 차이를 테스트셋 평균한 뒤 시드 평균(Δ)으로 후보를 비교한다.
최고 Δ와의 차이가 최고 후보의 시드 간 편차(최대−최소) 이내인 후보 중 가장 작은 λ를 고른다.
모든 후보의 Δ가 0 이하면 고르지 않는다(사람에게 보고).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
import yaml

from sr_pipeline.engine.lambda_pilot import select_lambda

REPO_ROOT = Path(__file__).resolve().parents[1]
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


# ---- CLI: 폴더 구조에서 읽기 ----


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("select_lambda_cli", REPO_ROOT / "scripts" / "select_lambda.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fair(edge_lambda: float, **overrides) -> dict:
    pilot = {"epochs": 3, "batch_size": 4, "learning_rate": 0.001, "edge_loss_lambda": edge_lambda}
    pilot.update(overrides)
    return {"fixed_rules": {"datasets": DATASETS, "seeds": [0, 1, 2]}, "pilot_determined": pilot}


def _write_candidate(
    root: Path, name: str, edge_lambda: float, config_id: str, psnr: float, *, status: str = "complete", **fair_overrides
) -> None:
    folder = root / name
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "fair.yaml").write_text(yaml.safe_dump(_fair(edge_lambda, **fair_overrides)), encoding="utf-8")
    for seed in SEEDS:
        run = folder / "runs" / f"c0-{config_id}-s{seed}"
        run.mkdir()
        _rows({(seed, d): psnr for d in DATASETS}).assign(config_id=config_id).to_csv(run / "summary.csv", index=False)
        log = {"run_id": run.name, "commit": "c0", "config_id": config_id, "seed": seed, "patch_pool_id": "pool_x",
               "status": status, "epochs_done": 3, "epochs_total": 3}
        (run / "train_log.json").write_text(json.dumps(log), encoding="utf-8")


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
    root = _build_root(tmp_path)
    (root / "lambda_0.1" / "fair.yaml").write_text(yaml.safe_dump(_fair(0.25)), encoding="utf-8")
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
