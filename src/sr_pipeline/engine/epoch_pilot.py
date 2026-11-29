"""에폭 파일럿 역산 (SPEC.md US17, Task T4.1).

구성별 에폭 파일럿 실행의 학습 기록(`train_log.json`)에서 에폭당 학습 시간을 구하고,
가장 무거운 구성이 목표 시간(기본 30분) 안에 끝나는 에폭 수를 역산한다.

에폭당 시간은 `patches_per_epoch`·`batch_size`·`patch_size_hr`에 따라 달라진다. 그래서 결과에
측정에 쓴 이 세 값을 함께 남긴다. T4.2에서 세 값 중 하나라도 바꾸면 이 측정은 그대로 쓸 수 없다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sr_pipeline.engine.trainer import COMPLETE, TRAIN_LOG_FILENAME

DEFAULT_TARGET_MINUTES = 30.0
# 에폭당 시간에 영향을 주는 학습 설정. 측정 결과는 이 값들에서만 유효하다.
TIMING_SETTINGS = ("patch_size_hr", "patches_per_epoch", "batch_size")


def load_train_logs(runs_dir: Path) -> list[dict[str, Any]]:
    """`<runs_dir>/<run_id>/train_log.json`을 모두 읽는다. 학습 기록이 하나도 없으면 `FileNotFoundError`."""
    paths = sorted(Path(runs_dir).glob(f"*/{TRAIN_LOG_FILENAME}"))
    if not paths:
        raise FileNotFoundError(f"{runs_dir} 아래에 {TRAIN_LOG_FILENAME}이 없습니다.")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _seconds_per_epoch(log: dict[str, Any]) -> float:
    run_id = log.get("run_id", "?")
    if log.get("status") != COMPLETE:
        raise ValueError(f"끝까지 학습하지 않은 실행({run_id}, status={log.get('status')!r})은 역산에 쓸 수 없습니다.")
    epochs_done = log.get("epochs_done")
    if not isinstance(epochs_done, int) or epochs_done <= 0:
        raise ValueError(f"실행 {run_id}의 epochs_done({epochs_done!r})이 양의 정수가 아닙니다.")
    train_minutes = log.get("train_minutes")
    if not isinstance(train_minutes, (int, float)) or not math.isfinite(train_minutes) or train_minutes <= 0:
        raise ValueError(f"실행 {run_id}의 train_minutes({train_minutes!r})가 양의 유한한 수가 아닙니다.")
    return float(train_minutes) * 60.0 / epochs_done


def estimate_epochs(
    train_logs: list[dict[str, Any]],
    timing_settings: dict[str, Any],
    target_minutes: float = DEFAULT_TARGET_MINUTES,
) -> dict[str, Any]:
    """가장 무거운 구성의 학습 시간이 `target_minutes`를 넘지 않는 가장 큰 에폭 수를 돌려준다.

    - 구성마다 실행 기록은 하나여야 한다(같은 구성이 둘이면 어느 값을 쓸지 정할 수 없다).
    - 모든 실행은 같은 패치 풀·같은 코드 커밋이어야 한다.
    - `timing_settings`는 측정에 쓴 `TIMING_SETTINGS` 값이다. 결과에 그대로 남긴다.
    """
    if not train_logs:
        raise ValueError("학습 기록이 없습니다.")
    if not (isinstance(target_minutes, (int, float)) and math.isfinite(target_minutes) and target_minutes > 0):
        raise ValueError(f"target_minutes({target_minutes!r})는 양의 유한한 수여야 합니다.")
    missing = [key for key in TIMING_SETTINGS if timing_settings.get(key) is None]
    if missing:
        raise ValueError(f"측정에 쓴 학습 설정이 비어 있습니다: {', '.join(missing)}")

    for key in ("patch_pool_id", "commit"):
        values = sorted({str(log.get(key)) for log in train_logs})
        if len(values) != 1:
            raise ValueError(f"실행들의 {key}가 서로 다릅니다: {values}")

    per_config: dict[str, dict[str, Any]] = {}
    for log in train_logs:
        config_id = log.get("config_id")
        if config_id in per_config:
            raise ValueError(f"구성 {config_id}의 실행 기록이 둘 이상입니다.")
        per_config[config_id] = {
            "run_id": log.get("run_id"),
            "epochs_measured": log["epochs_done"] if isinstance(log.get("epochs_done"), int) else None,
            "seconds_per_epoch": _seconds_per_epoch(log),
            "params": log.get("params"),
        }

    heaviest = max(per_config, key=lambda config_id: (per_config[config_id]["seconds_per_epoch"], config_id))
    heaviest_seconds = per_config[heaviest]["seconds_per_epoch"]
    epochs = math.floor(target_minutes * 60.0 / heaviest_seconds)
    if epochs < 1:
        raise ValueError(
            f"가장 무거운 구성 {heaviest}의 에폭당 시간({heaviest_seconds:.1f}초)이 목표 시간({target_minutes}분)보다 깁니다."
        )
    for row in per_config.values():
        row["expected_train_minutes"] = epochs * row["seconds_per_epoch"] / 60.0

    return {
        "target_minutes": float(target_minutes),
        "rule": "floor(target_minutes * 60 / 가장 무거운 구성의 에폭당 학습 초)",
        "heaviest_config_id": heaviest,
        "recommended_epochs": epochs,
        "patch_pool_id": train_logs[0]["patch_pool_id"],
        "commit": train_logs[0]["commit"],
        "timing_settings": {key: timing_settings[key] for key in TIMING_SETTINGS},
        "configs": dict(sorted(per_config.items())),
    }
