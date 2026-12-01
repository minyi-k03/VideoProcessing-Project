"""에지 손실 λ 파일럿 선택 (ADR-0004, Task T4.2).

구성 A(에지 손실)의 λ 후보를 같은 학습 조건에서 짧게 돌려 `fair_comparison.yaml`의 `edge_loss_lambda`를 정하는 근거를 만든다.
파일럿 결과는 `results/pilot/`에 두고 결과 표에 넣지 않는다.

선택 규칙(결과를 보기 전에 고정):
1. 시드별로 (A − 같은 시드의 베이스라인) PSNR(Y) 차이를 테스트셋 평균(테스트셋마다 같은 비중)한 뒤, 시드 평균을 Δ로 한다.
2. Δ가 가장 큰 후보를 찾는다. 모든 후보의 Δ가 0 이하면 고르지 않는다(사람이 ADR-0004의 후속 검토를 한다).
   최고 Δ가 같은 후보가 여럿이면 시드 간 편차가 가장 작은 후보(그래도 같으면 작은 λ)를 최고 후보로 본다(구간을 보수적으로 좁게).
3. Δ가 0보다 크고 최고 Δ와의 차이가 최고 후보의 시드 간 편차(시드별 Δ의 최대−최소) 이내인 후보를 "적격 후보"(최고와 구별되지 않는 후보)로 보고, 그중 가장 작은 λ를 고른다.
   (에지 손실이 강하면 에지가 과장되어 PSNR(Y)이 떨어질 수 있다는 ADR-0004의 지침: λ는 작게.)

`summary.csv`의 메타 열(run_id·commit·config_id·seed·patch_pool_id·status)은 같은 폴더 `train_log.json`과 일치해야 하고,
실행의 patch_pool_id는 그 폴더 `fair.yaml`의 값과 같아야 한다. 다른 실행의 기록이 섞이면 Δ가 틀리기 때문이다.

폴더 구조 (`load_lambda_pilot`): `<root>/baseline/`과 후보마다 하나의 `<root>/<이름>/`이 있고,
각각 `fair.yaml`(그 실행에 쓴 점검용 공정 비교 조건 사본), `runs/<run_id>/{summary.csv,train_log.json}`,
`run_settings/<config_id>-s<seed>.json`(실행별 설정 해시)을 가진다.
λ는 폴더 이름이 아니라 `fair.yaml`의 `pilot_determined.edge_loss_lambda`에서 읽는다.

실행별 설정 해시: `train_log.json`에는 λ가 남지 않아(스키마는 본 실행과 같게 둔다) 사본만으로는 사본이 바뀌거나
맞바뀌었는지 알 수 없다. 그래서 실행 직전에 그 사본의 해시(`settings_sha256`, 트레이너가 체크포인트에 저장하는
학습 설정 해시와 같은 계산)를 실행별로 남기고(`record_run_settings`), 실행이 끝나면 같은 파일에 그 실행의
`run_id`와 산출물 해시(`summary_sha256`, `train_log_sha256`)를 묶는다(`bind_run_artifacts`). 구성 A의 run_id는 λ와
무관하므로, 산출물 해시가 없으면 다른 후보 폴더의 `summary.csv`와 맞바꿔도 드러나지 않는다. 기록을 재사용하거나
(`check_run_settings`) λ를 고를 때(`load_lambda_pilot`) 설정 해시와 산출물 해시를 모두 대조한다. 산출물 해시는
줄바꿈을 LF로 맞춘 UTF-8 바이트로 계산한다(`text_sha256`, Windows 작업 트리·Colab·git 저장본이 같은 값).
해시 파일은 실행 기록 폴더·체크포인트 폴더 밖에 두어 트레이너·평가기의 "이미 있으면 거부" 검사와 겹치지 않는다.
`source`는 `run_start`(실행 직전 기록) 또는 `backfill`(해시 도입 전 기록을 커밋된 사본·기록으로 사후 보완)이다.

노트북 셀 4는 실행마다 `prepare_lambda_pilot_run`을 부른다. 설정이 사본·실행 직전 해시와 다르면 아무것도 지우지 않고
멈추고, 산출물까지 맞는 완료 기록은 재사용하며, 끝나지 않은 실행만 지운 뒤 실행 직전 해시를 남긴다.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sr_pipeline.engine.trainer import COMPLETE, TRAIN_LOG_FILENAME, _settings_fingerprint

BASELINE_DIR = "baseline"
BASELINE_CONFIG_ID = "baseline"
CANDIDATE_CONFIG_ID = "A"
FAIR_COPY_FILENAME = "fair.yaml"
FAIR_COPY_HEADER = "# T4.2 λ 파일럿 점검용 사본. 공정 비교 조건이 아니다(확정은 T4.2, configs/fair_comparison.yaml).\n"
SUMMARY_FILENAME = "summary.csv"
RUN_SETTINGS_DIRNAME = "run_settings"
SETTINGS_SOURCE_RUN_START = "run_start"
SETTINGS_SOURCE_BACKFILL = "backfill"
_SETTINGS_SOURCES = (SETTINGS_SOURCE_RUN_START, SETTINGS_SOURCE_BACKFILL)
_ARTIFACT_FIELDS = ("run_id", "summary_sha256", "train_log_sha256")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
REUSE = "reuse"
RUN = "run"
RULE = (
    "시드별 (A − 같은 시드 베이스라인) PSNR(Y) 차이를 테스트셋 평균한 뒤 시드 평균(Δ)으로 비교한다. "
    "Δ가 0보다 크고 최고 Δ와의 차이가 최고 후보의 시드 간 편차(최대−최소) 이내인 후보(적격 후보) 중 가장 작은 λ를 고른다. "
    "최고 Δ가 같은 후보가 여럿이면 시드 간 편차가 가장 작은 후보(그래도 같으면 작은 λ)를 최고 후보로 본다. "
    "모든 후보의 Δ가 0 이하면 고르지 않는다."
)
_FIXED_LIMITATIONS = (
    "평가가 테스트셋(Set5·Set14·BSD100·Urban100)의 PSNR(Y)이다. 학습 중 DIV2K 검증셋 평가 경로가 저장소에 없어 검증셋으로 고르지 못했다.",
    "λ는 구성 A(RGB 손실)에서 정했고 AB(정규화 Y 손실)에도 같은 값을 쓴다. Y 맥락에서 최적인지는 확인하지 않았다.",
    "짧은 파일럿 에폭에서 고른 값이라 본 실행 에폭에서 최적이라는 보장은 없다.",
)
_COLUMNS = ("seed", "dataset", "psnr_y", "edge_psnr")
_METRIC_COLUMNS = {"psnr_y": "PSNR(Y)", "edge_psnr": "에지 PSNR"}
# summary.csv에 있어야 하고 train_log.json과 같아야 하는 메타 열(SPEC "실행 기록 형식"의 식별자)
_SUMMARY_META = ("run_id", "commit", "config_id", "seed", "patch_pool_id")
_SUMMARY_STRINGS = {key: str for key in ("run_id", "commit", "config_id", "patch_pool_id", "status", "dataset")}
_EPS = 1e-12


def limitations(n_seeds: int) -> list[str]:
    """결과 JSON에 남길 한계. 시드 간 편차 항목은 실제 시드 수로 쓴다."""
    return [
        *_FIXED_LIMITATIONS,
        f"시드가 {n_seeds}개뿐이라 시드 간 편차(최대−최소)가 불안정하다. "
        "편차가 우연히 작으면 가장 작은 λ를 고르는 구간이 좁아지고, 크면 넓어진다.",
    ]


def _is_real_number(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.integer, np.floating))


def _check_lambda(value: Any, where: str) -> float:
    if not _is_real_number(value) or not math.isfinite(value) or not value > 0:
        raise ValueError(f"{where}({value!r})가 0보다 큰 유한한 수가 아닙니다.")
    return float(value)


def _check_unique_nonempty(values: list[Any], name: str) -> None:
    if not values:
        raise ValueError(f"{name} 목록이 비어 있습니다.")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} 목록에 중복이 있습니다: {list(values)}")


def _check_frame(frame: pd.DataFrame, label: str, datasets: list[str], seeds: list[int]) -> pd.DataFrame:
    missing_columns = [column for column in _COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"{label}에 필요한 열이 없습니다: {', '.join(missing_columns)}")
    frame = frame[list(_COLUMNS)]
    for column, metric in _METRIC_COLUMNS.items():
        for value in frame[column]:
            if not _is_real_number(value):
                raise ValueError(f"{label}의 {column}({metric})에 수가 아닌 값({value!r})이 있습니다.")
            if not math.isfinite(value):
                raise ValueError(f"{label}의 {column}({metric})에 유한하지 않은 값이 있습니다.")
    if frame.duplicated(["seed", "dataset"]).any():
        raise ValueError(f"{label}에 같은 (seed, dataset) 기록이 중복입니다.")
    expected = set(itertools.product(seeds, datasets))
    found = set(zip(frame["seed"].astype(int), frame["dataset"]))
    if expected - found:
        raise ValueError(f"{label}에 기록이 누락됐습니다(seed, dataset): {sorted(expected - found)}")
    if found - expected:
        raise ValueError(f"{label}에 예상하지 않은 기록이 있습니다(seed, dataset): {sorted(found - expected)}")
    return frame


def _per_seed_means(baseline: pd.DataFrame, candidate: pd.DataFrame, column: str, seeds: list[int]) -> dict[int, float]:
    merged = candidate.merge(baseline, on=["seed", "dataset"], suffixes=("_candidate", "_baseline"), validate="one_to_one")
    merged["delta"] = merged[f"{column}_candidate"] - merged[f"{column}_baseline"]
    means = merged.groupby("seed")["delta"].mean()  # 테스트셋마다 같은 비중
    return {seed: float(means[seed]) for seed in seeds}


def select_lambda(
    baseline: pd.DataFrame,
    candidates: dict[float, pd.DataFrame],
    *,
    datasets: list[str],
    seeds: list[int],
) -> dict[str, Any]:
    """규칙(`RULE`)대로 λ 후보를 비교해 선택 결과와 후보별 표를 돌려준다. 고를 수 없으면 `selected_lambda`가 `None`이다."""
    if not candidates:
        raise ValueError("λ 후보가 없습니다.")
    _check_unique_nonempty(list(seeds), "시드")
    _check_unique_nonempty(list(datasets), "테스트셋")
    for edge_lambda in candidates:
        _check_lambda(edge_lambda, "λ 후보")
    base = _check_frame(baseline, "베이스라인 기록", datasets, seeds)

    table: dict[float, dict[str, Any]] = {}
    for edge_lambda in sorted(candidates):
        frame = _check_frame(candidates[edge_lambda], f"λ={edge_lambda} 기록", datasets, seeds)
        by_seed = _per_seed_means(base, frame, "psnr_y", seeds)
        edge_by_seed = _per_seed_means(base, frame, "edge_psnr", seeds)
        table[edge_lambda] = {
            "delta_psnr_y": sum(by_seed.values()) / len(seeds),
            "delta_psnr_y_by_seed": {str(seed): by_seed[seed] for seed in seeds},
            "seed_spread": max(by_seed.values()) - min(by_seed.values()),
            "delta_edge_psnr": sum(edge_by_seed.values()) / len(seeds),
            "eligible": False,
        }

    # 최고 Δ가 같으면 시드 간 편차가 작은 후보, 그래도 같으면 작은 λ를 최고 후보로 본다(RULE).
    best_lambda = max(
        sorted(table), key=lambda value: (table[value]["delta_psnr_y"], -table[value]["seed_spread"], -value)
    )
    best = table[best_lambda]
    selected: float | None
    if best["delta_psnr_y"] <= 0:
        selected = None
        reason = "모든 λ 후보에서 베이스라인 대비 PSNR(Y) 이득 Δ가 0 이하라 고르지 않았다. ADR-0004의 후속 검토(원인 분석, FFT 손실 교체)가 필요하다."
    else:
        threshold = best["delta_psnr_y"] - best["seed_spread"] - _EPS
        for value, row in table.items():
            # 이득이 없는 후보(Δ ≤ 0)는 시드 간 편차가 커도 적격이 아니다.
            row["eligible"] = row["delta_psnr_y"] > 0 and row["delta_psnr_y"] >= threshold
        selected = min(value for value, row in table.items() if row["eligible"])
        reason = (
            f"최고 Δ는 λ={best_lambda}(Δ={best['delta_psnr_y']:.4f}, 시드 간 편차 {best['seed_spread']:.4f})이고, "
            f"그 편차 이내인 후보 중 가장 작은 λ={selected}를 골랐다."
        )

    return {
        "rule": RULE,
        "limitations": limitations(len(seeds)),
        "datasets": list(datasets),
        "seeds": list(seeds),
        "selected_lambda": selected,
        "reason": reason,
        "candidates": {str(value): row for value, row in table.items()},
    }


def _canonical(value: Any) -> str:
    """`settings_sha256`(트레이너의 학습 설정 해시)과 같은 직렬화. `==`와 달리 1과 1.0을 구별한다."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _differing_keys(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    keys = []
    for section in sorted(old.keys() | new.keys()):
        old_value, new_value = old.get(section), new.get(section)
        if isinstance(old_value, dict) and isinstance(new_value, dict):
            keys += [
                f"{section}.{k}"
                for k in sorted(old_value.keys() | new_value.keys())
                if _canonical(old_value.get(k)) != _canonical(new_value.get(k))
            ]
        elif _canonical(old_value) != _canonical(new_value):
            keys.append(section)
    return keys


def _same_settings(old: dict[str, Any], new: dict[str, Any]) -> bool:
    """사본 대조는 실행별 설정 해시와 같은 기준으로 한다(재사용과 해시 대조가 서로 다른 판정을 내리지 않게)."""
    return settings_sha256(old) == settings_sha256(new)


def write_fair_copy(folder: Path, fair: dict[str, Any]) -> str:
    """`<folder>/fair.yaml`(그 폴더 실행에 쓸 점검용 사본)을 쓴다. 실행 기록이 생긴 뒤에는 바꾸지 않는다.

    실행 기록(`train_log.json`)에는 λ가 남지 않아, 기록이 어떤 λ로 만들어졌는지는 이 사본으로만 알 수 있다.
    그래서 `<folder>/runs/` 아래에 기록(끝나지 않은 시도 포함)이 있으면 덮어쓰지 않는다.
    - 사본이 없거나 아직 기록이 없으면 쓰고 `"written"`
    - 기록이 있고 새 사본이 기존과 같으면 그대로 두고 `"reused"`(기록 재사용 가능)
    - 기록이 있는데 새 사본이 다르면 `ValueError`(바뀐 키 표시). 다시 실행하려면 그 폴더를 지우거나 설정을 되돌린다.
    """
    folder = Path(folder)
    path = folder / FAIR_COPY_FILENAME
    runs = folder / "runs"
    has_records = runs.is_dir() and any(runs.iterdir())
    if has_records and path.is_file():
        existing = yaml.safe_load(path.read_text(encoding="utf-8"))
        if _same_settings(existing, fair):
            return "reused"
        raise ValueError(
            f"{folder.name}에는 기존 사본으로 만든 실행 기록이 있어 사본을 바꿀 수 없습니다(바뀐 키: {', '.join(_differing_keys(existing, fair))}). "
            f"그 설정으로 다시 실행하려면 {folder.name} 폴더(기록)와 그 체크포인트를 지우고, 아니면 설정을 되돌리세요."
        )
    if has_records:
        raise FileNotFoundError(f"{folder.name}에 실행 기록이 있는데 {FAIR_COPY_FILENAME}이 없어 기록을 만든 설정을 알 수 없습니다.")
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(FAIR_COPY_HEADER + yaml.safe_dump(fair, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return "written"


def _read_fair_copy(folder: Path) -> dict[str, Any]:
    path = folder / FAIR_COPY_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"{path}가 없습니다(그 실행에 쓴 점검용 공정 비교 조건 사본).")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "pilot_determined" not in data or "fixed_rules" not in data:
        raise ValueError(f"{path}의 구조가 공정 비교 조건 사본이 아닙니다.")
    return data


def settings_sha256(fair: dict[str, Any]) -> str:
    """공정 비교 조건(사본) 전체의 SHA-256. 트레이너가 체크포인트에 저장하는 학습 설정 해시와 같은 계산이다."""
    return _settings_fingerprint(fair)


def _run_settings_name(config_id: str, seed: int) -> str:
    return f"{config_id}-s{int(seed)}.json"


def _check_copy_is_planned(folder: Path, fair: dict[str, Any]) -> None:
    """폴더의 사본이 이번에 실행하려는 설정과 같은지 확인한다(셀 3이 멈춘 뒤 셀 4·5만 실행하는 경우를 막는다)."""
    existing = _read_fair_copy(folder)
    if not _same_settings(existing, fair):
        raise ValueError(
            f"{folder.name}/{FAIR_COPY_FILENAME}이 이번 설정과 다릅니다(바뀐 키: {', '.join(_differing_keys(existing, fair))}). "
            "설정을 바꿨다면 그 폴더(기록·설정 해시)와 체크포인트를 지우고 셀 3부터 다시 실행하세요."
        )


def record_run_settings(folder: Path, fair: dict[str, Any], config_id: str, seed: int) -> Path:
    """실행 직전에 그 실행에 쓸 사본의 해시를 `<folder>/run_settings/<config_id>-s<seed>.json`에 남긴다.

    - 폴더의 사본이 `fair`(이번 설정)와 다르면 `ValueError`
    - 같은 (구성, 시드)의 실행 기록 폴더가 이미 있으면 `FileExistsError`(기존 기록에 해시를 새로 붙이지 않는다)
    끝나지 않은 이전 시도의 해시 파일은 덮어쓴다(그 시도의 기록은 호출 전에 지워져 있어야 한다).
    """
    folder = Path(folder)
    _check_copy_is_planned(folder, fair)
    existing_runs = sorted(p.name for p in (folder / "runs").glob(f"*-{config_id}-s{int(seed)}"))
    if existing_runs:
        raise FileExistsError(
            f"{folder.name}에 {config_id}-s{int(seed)}의 실행 기록({', '.join(existing_runs)})이 있어 설정 해시를 새로 남길 수 없습니다."
        )
    path = folder / RUN_SETTINGS_DIRNAME / _run_settings_name(config_id, seed)
    record = {"config_id": config_id, "seed": int(seed), "settings_sha256": settings_sha256(fair), "source": SETTINGS_SOURCE_RUN_START}
    _write_run_settings(path, record)
    return path


def _write_run_settings(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


def text_sha256(path: Path) -> str:
    """텍스트 산출물의 SHA-256. 줄바꿈을 LF로 맞춘 UTF-8 바이트로 계산해 Windows 작업 트리(CRLF)·Colab·git 저장본이 같은 값을 낸다."""
    text = Path(path).read_bytes().decode("utf-8")
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def _read_run_settings(folder: Path, config_id: str, seed: int) -> dict[str, Any]:
    """실행별 설정 해시 파일을 읽고 형식을 확인해 돌려준다. 산출물 필드는 있으면 형식만 확인한다(없는지는 대조할 때 본다)."""
    name = _run_settings_name(config_id, seed)
    path = folder / RUN_SETTINGS_DIRNAME / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{folder.name}/{RUN_SETTINGS_DIRNAME}/{name}가 없어 {config_id}-s{int(seed)} 기록을 만든 설정을 확인할 수 없습니다."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    where = f"{folder.name}/{RUN_SETTINGS_DIRNAME}/{name}"
    if not isinstance(data, dict):
        raise ValueError(f"{where}의 구조가 설정 해시 파일이 아닙니다.")
    if data.get("config_id") != config_id:
        raise ValueError(f"{where}의 config_id({data.get('config_id')!r})가 {config_id!r}가 아닙니다.")
    if isinstance(data.get("seed"), bool) or data.get("seed") != int(seed):
        raise ValueError(f"{where}의 seed({data.get('seed')!r})가 {int(seed)}가 아닙니다.")
    if data.get("source") not in _SETTINGS_SOURCES:
        raise ValueError(f"{where}의 source({data.get('source')!r})가 {', '.join(_SETTINGS_SOURCES)} 중 하나가 아닙니다.")
    for key in ("settings_sha256", "summary_sha256", "train_log_sha256"):
        value = data.get(key)
        if (key == "settings_sha256" or key in data) and (not isinstance(value, str) or not _SHA256_HEX.fullmatch(value)):
            raise ValueError(f"{where}의 {key}({value!r})가 SHA-256 16진 문자열이 아닙니다.")
    if "run_id" in data and (not isinstance(data["run_id"], str) or not data["run_id"].strip()):
        raise ValueError(f"{where}의 run_id({data['run_id']!r})가 비어 있지 않은 문자열이 아닙니다.")
    return data


def _check_settings_hash(folder: Path, record: dict[str, Any], expected: str, config_id: str, seed: int) -> None:
    if record["settings_sha256"] != expected:
        raise ValueError(
            f"{folder.name}의 {config_id}-s{int(seed)} 기록을 만든 설정의 settings_sha256이 이번 설정과 다릅니다"
            "(실행 뒤에 사본이 바뀌었습니다). 그 폴더(기록·설정 해시)와 체크포인트를 지우고 다시 실행하세요."
        )


def _run_dirs(folder: Path, config_id: str, seed: int) -> list[Path]:
    return sorted(p for p in (folder / "runs").glob(f"*-{config_id}-s{int(seed)}") if p.is_dir())


def _single_run_dir(folder: Path, config_id: str, seed: int) -> Path:
    found = _run_dirs(folder, config_id, seed)
    if len(found) != 1:
        raise ValueError(
            f"{folder.name}에 {config_id}-s{int(seed)}의 실행 기록 폴더가 정확히 1개여야 합니다(찾은 것: {[p.name for p in found]})."
        )
    return found[0]


def _artifact_hashes(run_dir: Path) -> dict[str, str]:
    """실행 폴더의 run_id와 산출물(summary.csv, train_log.json) 해시."""
    for name in (SUMMARY_FILENAME, TRAIN_LOG_FILENAME):
        if not (run_dir / name).is_file():
            raise FileNotFoundError(f"실행 {run_dir.name}에 {name}가 없습니다.")
    return {
        "run_id": run_dir.name,
        "summary_sha256": text_sha256(run_dir / SUMMARY_FILENAME),
        "train_log_sha256": text_sha256(run_dir / TRAIN_LOG_FILENAME),
    }


def _check_run_artifacts(folder: Path, record: dict[str, Any], config_id: str, seed: int, run_dir: Path) -> None:
    """설정 해시 파일에 묶인 run_id·산출물 해시가 실행 폴더의 실제 산출물과 같은지 확인한다."""
    where = f"{folder.name}/{RUN_SETTINGS_DIRNAME}/{_run_settings_name(config_id, seed)}"
    missing = [key for key in _ARTIFACT_FIELDS if key not in record]
    if missing:
        raise ValueError(
            f"{where}에 실행 산출물 해시({', '.join(missing)})가 없어 {run_dir.name}의 기록이 그 설정으로 만든 산출물인지 "
            "확인할 수 없습니다. 실행 뒤 bind_run_artifacts가 호출되지 않았다면 그 실행의 기록·체크포인트를 지우고 다시 실행하세요."
        )
    actual = _artifact_hashes(run_dir)
    differing = [key for key in _ARTIFACT_FIELDS if record[key] != actual[key]]
    if differing:
        raise ValueError(
            f"실행 {run_dir.name}의 산출물이 {where}에 묶인 값과 다릅니다({', '.join(differing)}). "
            "실행 뒤에 기록이 바뀌었거나 다른 폴더의 기록과 바뀌었습니다."
        )


def bind_run_artifacts(folder: Path, fair: dict[str, Any], config_id: str, seed: int) -> Path:
    """실행이 끝난 직후, 실행 직전에 남긴 설정 해시 파일에 그 실행의 run_id와 산출물 해시를 묶는다.

    사본과 실행 직전 해시가 `fair`(이번 설정)와 같고, (구성, 시드)의 실행 폴더가 정확히 1개이며, 그 `train_log.json`이
    complete이고 run_id가 폴더 이름과 같아야 한다. 이미 같은 산출물로 묶여 있으면 그대로 두고, 다른 산출물로 묶여
    있으면 `ValueError`(한 번 묶은 산출물은 바꾸지 않는다).
    """
    folder = Path(folder)
    _check_copy_is_planned(folder, fair)
    record = _read_run_settings(folder, config_id, seed)
    _check_settings_hash(folder, record, settings_sha256(fair), config_id, seed)
    run_dir = _single_run_dir(folder, config_id, seed)
    actual = _artifact_hashes(run_dir)
    log = json.loads((run_dir / TRAIN_LOG_FILENAME).read_text(encoding="utf-8"))
    if log.get("status") != COMPLETE:
        raise ValueError(f"실행 {run_dir.name}이(가) complete가 아니라 산출물을 묶지 않습니다(status={log.get('status')!r}).")
    if log.get("run_id") != run_dir.name:
        raise ValueError(f"실행 폴더 {run_dir.name}의 {TRAIN_LOG_FILENAME} run_id({log.get('run_id')!r})가 폴더 이름과 다릅니다.")
    path = folder / RUN_SETTINGS_DIRNAME / _run_settings_name(config_id, seed)
    bound = {key: record[key] for key in _ARTIFACT_FIELDS if key in record}
    if bound:
        differing = [key for key in _ARTIFACT_FIELDS if bound.get(key) != actual[key]]
        if differing:
            raise ValueError(f"{folder.name}/{RUN_SETTINGS_DIRNAME}/{path.name}은 이미 다른 산출물에 묶여 있습니다({', '.join(differing)}).")
        return path
    _write_run_settings(path, {**record, **actual})
    return path


def check_run_settings(folder: Path, fair: dict[str, Any], config_id: str, seed: int) -> None:
    """기록을 재사용하거나 λ를 고르기 전에, 그 기록이 `fair`(이번 설정)로 만든 바로 그 산출물인지 확인한다.

    폴더의 사본이 `fair`와 같고, 실행 직전에 남긴 해시가 `settings_sha256(fair)`와 같고, (구성, 시드)의 실행 폴더가
    정확히 1개이며 그 run_id·`summary.csv`·`train_log.json` 해시가 묶인 값과 같아야 한다. 다르거나 산출물 해시가
    없으면 `ValueError`, 해시 파일이 없으면 `FileNotFoundError`.
    """
    folder = Path(folder)
    _check_copy_is_planned(folder, fair)
    record = _read_run_settings(folder, config_id, seed)
    _check_settings_hash(folder, record, settings_sha256(fair), config_id, seed)
    _check_run_artifacts(folder, record, config_id, seed, _single_run_dir(folder, config_id, seed))


def _is_evaluated(run_dir: Path) -> bool:
    """평가까지 끝났는지: summary.csv와 train_log.json이 있다. complete가 아니면(3시간 상한) 사람이 판단하도록 멈춘다."""
    log_path = run_dir / TRAIN_LOG_FILENAME
    if not (run_dir / SUMMARY_FILENAME).is_file() or not log_path.is_file():
        return False
    status = json.loads(log_path.read_text(encoding="utf-8")).get("status")
    if status != COMPLETE:
        raise RuntimeError(f"{run_dir.name}: 평가까지 끝났지만 status={status!r}입니다(3시간 상한). 지우지 않고 멈춥니다. 사람이 판단하세요.")
    return True


def prepare_lambda_pilot_run(folder: Path, fair: dict[str, Any], config_id: str, seed: int, checkpoint_dir: Path) -> str:
    """노트북 셀 4가 실행마다 부르는 준비. 재사용할 기록이 있으면 `"reuse"`, 실행해야 하면 `"run"`을 돌려준다.

    지우기 전에 먼저 대조한다: 사본이 `fair`와 다르거나, 이 (구성, 시드)의 실행 직전 해시가 이미 있는데 이번 설정과
    다르면 아무것도 지우지 않고 `ValueError`. 평가까지 끝난 기록은 `check_run_settings`(산출물 해시 포함)를 통과할
    때만 재사용한다. 끝나지 않은 이전 시도만 기록·체크포인트(`<checkpoint_dir>/<run_id>`)를 지우고 처음부터 다시 하며,
    그 직전에 이번 실행의 설정 해시를 남긴다(trainer는 이전 파일이 있으면 덮어쓰지 않고 멈춘다).
    """
    folder, checkpoint_dir = Path(folder), Path(checkpoint_dir)
    _check_copy_is_planned(folder, fair)
    if (folder / RUN_SETTINGS_DIRNAME / _run_settings_name(config_id, seed)).is_file():
        record = _read_run_settings(folder, config_id, seed)
        _check_settings_hash(folder, record, settings_sha256(fair), config_id, seed)
    previous = _run_dirs(folder, config_id, seed)
    if any([_is_evaluated(run_dir) for run_dir in previous]):
        check_run_settings(folder, fair, config_id, seed)
        return REUSE
    stale_checkpoints = sorted(p for p in checkpoint_dir.glob(f"*-{config_id}-s{int(seed)}") if p.is_dir())
    for stale in previous + stale_checkpoints:
        shutil.rmtree(stale)
    record_run_settings(folder, fair, config_id, seed)
    return RUN


def _check_summary_matches_log(frame: pd.DataFrame, log: dict[str, Any], run_dir: Path) -> None:
    """summary.csv의 메타 열은 같은 폴더 train_log.json과 같아야 한다(다른 실행 기록이 섞이지 않게).

    메타 열이나 status 열이 없으면 대조할 수 없으므로 건너뛰지 않고 거부한다.
    """
    missing = [key for key in (*_SUMMARY_META, "status") if key not in frame.columns]
    if missing:
        raise ValueError(
            f"실행 {run_dir.name}의 {SUMMARY_FILENAME}에 {', '.join(missing)} 열이 없어 {TRAIN_LOG_FILENAME}과 대조할 수 없습니다."
        )
    for key in _SUMMARY_META:
        found = sorted({str(value) for value in frame[key]})
        if found != [str(log.get(key))]:
            raise ValueError(
                f"실행 {run_dir.name}의 {SUMMARY_FILENAME} {key}({found})가 {TRAIN_LOG_FILENAME}({log.get(key)!r})와 다릅니다."
            )
    found = sorted({str(value) for value in frame["status"]})
    if found != [COMPLETE]:
        raise ValueError(f"실행 {run_dir.name}의 {SUMMARY_FILENAME} status({found})가 complete가 아닙니다.")


def _read_runs(
    folder: Path, config_id: str, seeds: list[int], patch_pool_id: Any, epochs: Any, copy_sha256: str
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    frames, logs = [], []
    for run_dir in sorted((folder / "runs").glob("*/")):
        log_path = run_dir / TRAIN_LOG_FILENAME
        summary_path = run_dir / SUMMARY_FILENAME
        if not log_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f"{run_dir}에 {TRAIN_LOG_FILENAME}과 {SUMMARY_FILENAME}가 모두 있어야 합니다.")
        log = json.loads(log_path.read_text(encoding="utf-8"))
        if log.get("status") != COMPLETE:
            raise ValueError(f"실행 {run_dir.name}이(가) complete가 아닙니다(status={log.get('status')!r}).")
        if log.get("config_id") != config_id:
            raise ValueError(f"{folder.name}에는 구성 {config_id} 실행만 있어야 합니다: {run_dir.name}의 구성은 {log.get('config_id')!r}")
        for key in ("commit", "patch_pool_id"):
            value = log.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"실행 {run_dir.name}의 {TRAIN_LOG_FILENAME}에 {key}가 없습니다({value!r}).")
        if log["patch_pool_id"] != patch_pool_id:
            raise ValueError(
                f"실행 {run_dir.name}의 patch_pool_id({log['patch_pool_id']!r})가 "
                f"{folder.name}/{FAIR_COPY_FILENAME}의 patch_pool_id({patch_pool_id!r})와 다릅니다."
            )
        # 기록에 남는 학습 조건은 사본과 대조한다(λ는 기록에 남지 않아 write_fair_copy가 사본을 지킨다).
        for key in ("epochs_total", "epochs_done"):
            if log.get(key) != epochs:
                raise ValueError(
                    f"실행 {run_dir.name}의 {key}({log.get(key)!r})가 {folder.name}/{FAIR_COPY_FILENAME}의 epochs({epochs!r})와 다릅니다."
                )
        frame = pd.read_csv(summary_path, dtype=_SUMMARY_STRINGS)
        _check_summary_matches_log(frame, log, run_dir)
        # 기록에 남지 않는 조건(λ 등)은 실행 직전에 남긴 사본 해시로 대조한다(사본 교체·맞바꿈을 잡는다).
        record = _read_run_settings(folder, config_id, log["seed"])
        if record["settings_sha256"] != copy_sha256:
            raise ValueError(
                f"실행 {run_dir.name}을 시작할 때의 settings_sha256이 지금 {folder.name}/{FAIR_COPY_FILENAME}의 해시와 다릅니다"
                "(실행 뒤에 사본이 바뀌었거나 다른 폴더의 사본과 바뀌었습니다)."
            )
        # 그 설정으로 만든 바로 그 산출물인지 대조한다(A의 run_id는 λ와 무관해 summary.csv 맞바꿈을 메타 열로는 못 잡는다).
        _check_run_artifacts(folder, record, config_id, log["seed"], run_dir)
        frames.append(frame)
        logs.append(log)
    if not frames:
        raise FileNotFoundError(f"{folder / 'runs'} 아래에 실행 기록이 없습니다.")
    found_seeds = sorted(int(log["seed"]) for log in logs)
    if found_seeds != sorted(seeds):
        raise ValueError(f"{folder.name}의 시드 {found_seeds}이(가) 요청한 시드 {sorted(seeds)}와 다릅니다.")
    expected_settings = {_run_settings_name(config_id, log["seed"]) for log in logs}
    orphans = sorted(p.name for p in (folder / RUN_SETTINGS_DIRNAME).glob("*.json") if p.name not in expected_settings)
    if orphans:
        raise ValueError(f"{folder.name}/{RUN_SETTINGS_DIRNAME}에 실행 기록이 없는 설정 해시가 있습니다: {', '.join(orphans)}")
    return pd.concat(frames, ignore_index=True), logs


def load_lambda_pilot(
    root: Path, seeds: list[int], lambdas: list[float] | None = None
) -> tuple[pd.DataFrame, dict[float, pd.DataFrame], list[str]]:
    """파일럿 폴더(`<root>/baseline`, `<root>/<후보>`)를 읽고 비교가 공정한지 확인해 `(베이스라인, {λ: 기록}, 테스트셋)`을 돌려준다.

    λ 외의 학습 조건(`pilot_determined`의 나머지, `fixed_rules`), 코드 커밋, 패치 풀이 폴더마다 다르거나,
    기록의 에폭(`epochs_total`·`epochs_done`)이 사본의 `epochs`와 다르거나, 실행 직전에 남긴 설정 해시가 지금 사본의
    해시와 다르면(사본 교체·맞바꿈) `ValueError`. 설정 해시 파일이 없으면 `FileNotFoundError`, 기록 없는 해시 파일은 `ValueError`.
    `baseline` 외의 하위 폴더는 모두 λ 후보로 보며, `fair.yaml`이 없으면 건너뛰지 않고 `FileNotFoundError`.
    `lambdas`를 주면 후보 폴더의 λ 목록이 정확히 같아야 한다(이번 후보 목록에 없는 이전 폴더가 섞이지 않게).
    """
    root = Path(root)
    _check_unique_nonempty(list(seeds), "시드")
    expected_lambdas: set[float] | None = None
    if lambdas is not None:
        _check_unique_nonempty(list(lambdas), "λ 후보")
        expected_lambdas = {_check_lambda(value, "λ 후보") for value in lambdas}
    baseline_dir = root / BASELINE_DIR
    candidate_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name != BASELINE_DIR)
    if not baseline_dir.is_dir():
        raise FileNotFoundError(f"{baseline_dir}가 없습니다.")
    if not candidate_dirs:
        raise ValueError(f"{root} 아래에 λ 후보 폴더가 없습니다.")

    base_fair = _read_fair_copy(baseline_dir)
    pool_id = base_fair["pilot_determined"].get("patch_pool_id")
    epochs = base_fair["pilot_determined"].get("epochs")
    baseline, base_logs = _read_runs(baseline_dir, BASELINE_CONFIG_ID, seeds, pool_id, epochs, settings_sha256(base_fair))
    all_logs = list(base_logs)

    def conditions_except_lambda(fair: dict[str, Any]) -> dict[str, Any]:
        pilot = {k: v for k, v in fair["pilot_determined"].items() if k != "edge_loss_lambda"}
        return {"fixed_rules": fair["fixed_rules"], "pilot_determined": pilot}

    candidates: dict[float, pd.DataFrame] = {}
    for folder in candidate_dirs:
        fair = _read_fair_copy(folder)
        differing = _differing_keys(conditions_except_lambda(base_fair), conditions_except_lambda(fair))
        if differing:
            raise ValueError(f"{folder.name}의 학습 조건이 베이스라인과 λ 외에도 다릅니다: {', '.join(differing)}")
        edge_lambda = _check_lambda(fair["pilot_determined"].get("edge_loss_lambda"), f"{folder.name}의 edge_loss_lambda")
        if edge_lambda in candidates:
            raise ValueError(f"λ={edge_lambda} 후보 폴더가 둘 이상입니다.")
        frame, logs = _read_runs(folder, CANDIDATE_CONFIG_ID, seeds, pool_id, epochs, settings_sha256(fair))
        candidates[edge_lambda] = frame
        all_logs += logs

    if expected_lambdas is not None and set(candidates) != expected_lambdas:
        raise ValueError(
            f"{root}의 λ 후보 폴더 {sorted(candidates)}가 요청한 λ 후보 {sorted(expected_lambdas)}와 다릅니다 "
            f"(없는 후보: {sorted(expected_lambdas - set(candidates))}, 목록 밖 폴더: {sorted(set(candidates) - expected_lambdas)})."
        )

    for key in ("commit", "patch_pool_id"):
        values = sorted({str(log.get(key)) for log in all_logs})
        if len(values) != 1:
            raise ValueError(f"실행들의 {key}가 서로 다릅니다: {values}")
    return baseline, candidates, list(base_fair["fixed_rules"]["datasets"])
