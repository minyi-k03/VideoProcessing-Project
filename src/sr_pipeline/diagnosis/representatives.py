"""대표 영상 선택 규칙 (SPEC.md US50, ADR-0003, Task T4.2).

대표 영상은 본 실행 전에 규칙으로 고정해, 시각 분석에 쓸 영상을 골라 썼다는 의심을 받지 않게 한다.
규칙: 테스트셋별로 파일럿 베이스라인 PSNR(Y)의 최하위 영상과 중앙값 영상.
- PSNR(Y) 오름차순으로 세운다. 동률은 `image_id` 순이다.
- 최하위는 맨 앞, 중앙값은 인덱스 (N-1)//2다(영상 수가 짝수면 아래쪽 중앙). 위·아래 중앙 중 어느 쪽이 낫다는 근거는 없어서, 결과를 보고 고를 수 없게 한쪽으로 고정했다.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

RULE = (
    "테스트셋별로 파일럿 베이스라인 PSNR(Y) 오름차순(동률은 image_id 순)에서 "
    "worst = 첫 번째, median = 인덱스 (N-1)//2"
)
REQUIRED_COLUMNS = ("dataset", "image_id", "psnr_y")


def load_per_image_psnr(path: Path) -> pd.DataFrame:
    """영상별 진단 CSV에서 `dataset`·`image_id`·`psnr_y`를 읽는다. `image_id`는 항상 문자열이다.

    BSD100의 id(예: 241048)는 숫자처럼 보여도 테스트셋 파일 이름과 문자열로 비교해야 하므로 숫자로 읽지 않는다.
    """
    frame = pd.read_csv(path, dtype={"dataset": str, "image_id": str}, keep_default_na=False, na_values=[""])
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path}에 필요한 열이 없습니다: {', '.join(missing)}")
    return frame[list(REQUIRED_COLUMNS)]


def _is_valid_psnr_y(value: object) -> bool:
    """수이고 NaN·-inf가 아니어야 한다. +inf는 SR 영상이 HR 영상과 같을 때 평가가 기록하는 값이라 허용한다."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    return not math.isnan(value) and value != -math.inf


def select_representative_images(per_image: pd.DataFrame, datasets: list[str]) -> dict[str, dict[str, str]]:
    """`datasets` 각각의 대표 영상 `{median, worst}` image_id를 규칙(`RULE`)대로 돌려준다."""
    if not datasets:
        raise ValueError("테스트셋 목록이 비어 있습니다.")
    if len(set(datasets)) != len(datasets):
        raise ValueError(f"테스트셋 목록에 중복이 있습니다: {list(datasets)}")
    bad_ids = [value for value in per_image["image_id"] if pd.isna(value) or not str(value).strip()]
    if bad_ids:
        raise ValueError(f"image_id가 비었거나 결측인 영상이 있습니다: {bad_ids}")
    # 정수로 들어와도 문자열로 바꾼 뒤 중복 확인·동률 정렬을 한다(규칙의 "image_id 순"은 문자열 순이다).
    per_image = per_image.assign(image_id=per_image["image_id"].astype(str))
    duplicated = per_image.duplicated(["dataset", "image_id"], keep=False)
    if duplicated.any():
        ids = sorted({f"{row.dataset}/{row.image_id}" for row in per_image[duplicated].itertuples()})
        raise ValueError(f"(dataset, image_id)가 중복입니다: {ids}")

    selected: dict[str, dict[str, str]] = {}
    for dataset in datasets:
        rows = per_image[per_image["dataset"] == dataset]
        if rows.empty:
            raise ValueError(f"테스트셋 {dataset}의 영상이 없습니다.")
        if not all(_is_valid_psnr_y(value) for value in rows["psnr_y"]):
            raise ValueError(f"테스트셋 {dataset}에 PSNR(Y)가 수가 아니거나 NaN·-inf인 영상이 있습니다.")
        ordered = rows.sort_values(["psnr_y", "image_id"], kind="stable")["image_id"].tolist()
        selected[dataset] = {"median": ordered[(len(ordered) - 1) // 2], "worst": ordered[0]}
    return selected
