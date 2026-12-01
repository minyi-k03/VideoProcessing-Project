"""대표 영상 선택 규칙(T4.2, SPEC.md US50, ADR-0003) 바깥 동작 테스트.

규칙: 테스트셋별로 파일럿 베이스라인 PSNR(Y)의 최하위 영상과 중앙값 영상. 영상 수가 짝수면 PSNR(Y) 오름차순의
아래쪽 중앙(인덱스 (N-1)//2)이고, 동률은 image_id(문자열) 순이다. 여기 쓰인 PSNR(Y) 값과 영상 id는 테스트용 합성 값이다.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from sr_pipeline.diagnosis.representatives import load_per_image_psnr, select_representative_images

REPO_ROOT = Path(__file__).resolve().parents[1]


def _frame(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["dataset", "image_id", "psnr_y"])


def test_odd_count_picks_middle_and_lowest():
    frame = _frame([("S", "c", 30.0), ("S", "a", 10.0), ("S", "e", 50.0), ("S", "b", 20.0), ("S", "d", 40.0)])
    assert select_representative_images(frame, ["S"]) == {"S": {"median": "c", "worst": "a"}}


def test_even_count_picks_lower_middle():
    # 오름차순 b(10) d(20) a(30) c(40): 짝수 4장 → 인덱스 (4-1)//2 = 1 → d
    frame = _frame([("S", "a", 30.0), ("S", "b", 10.0), ("S", "c", 40.0), ("S", "d", 20.0)])
    assert select_representative_images(frame, ["S"])["S"] == {"median": "d", "worst": "b"}


def test_ties_are_broken_by_image_id():
    # 같은 PSNR(Y)이면 image_id 순: 최하위는 "a", 중앙(인덱스 1)은 "b"
    frame = _frame([("S", "c", 20.0), ("S", "b", 10.0), ("S", "a", 10.0)])
    assert select_representative_images(frame, ["S"])["S"] == {"median": "b", "worst": "a"}


def test_each_dataset_is_selected_independently_and_extra_datasets_are_ignored():
    frame = _frame([("S", "x", 5.0), ("T", "y", 6.0), ("T", "z", 7.0), ("OTHER", "q", 1.0)])
    assert select_representative_images(frame, ["S", "T"]) == {
        "S": {"median": "x", "worst": "x"},
        "T": {"median": "y", "worst": "y"},
    }


@pytest.mark.parametrize(
    "rows, datasets, message",
    [
        ([("S", "a", 1.0)], ["S", "MISSING"], "MISSING"),
        ([("S", "a", 1.0), ("S", "a", 2.0)], ["S"], "중복"),
        ([("S", "a", float("nan"))], ["S"], "PSNR"),
    ],
)
def test_invalid_input_is_rejected(rows, datasets, message):
    with pytest.raises(ValueError, match=message):
        select_representative_images(_frame(rows), datasets)


@pytest.mark.parametrize("bad_id", [None, float("nan"), "", "   "])
def test_missing_or_blank_image_id_is_rejected(bad_id):
    frame = pd.DataFrame({"dataset": ["S", "S"], "image_id": [bad_id, "b"], "psnr_y": [10.0, 20.0]})
    with pytest.raises(ValueError, match="image_id"):
        select_representative_images(frame, ["S"])


def test_empty_image_id_in_csv_is_rejected(tmp_path: Path):
    csv = tmp_path / "per_image_diagnosis.csv"
    csv.write_text("dataset,image_id,psnr_y\nS,,20.0\nS,b,30.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="image_id"):
        select_representative_images(load_per_image_psnr(csv), ["S"])


def test_integer_image_ids_are_tie_broken_as_strings():
    # 정수로 들어온 id도 문자열로 정렬한다: "10" < "2"
    frame = pd.DataFrame({"dataset": ["S", "S"], "image_id": [2, 10], "psnr_y": [10.0, 10.0]})
    assert select_representative_images(frame, ["S"])["S"] == {"median": "10", "worst": "10"}


@pytest.mark.parametrize("bad_psnr", [True, float("-inf")])
def test_non_numeric_or_minus_infinite_psnr_y_is_rejected(bad_psnr):
    frame = pd.DataFrame({"dataset": ["S", "S"], "image_id": ["a", "b"], "psnr_y": [bad_psnr, 20.0]})
    with pytest.raises(ValueError, match="PSNR"):
        select_representative_images(frame, ["S"])


def test_plus_infinite_psnr_y_is_allowed_as_identical_image():
    # 평가는 SR 영상이 HR 영상과 같으면 PSNR(Y)을 inf로 기록한다(evaluation/metrics.py). 가장 좋은 영상이라 맨 뒤로 간다.
    frame = _frame([("S", "a", float("inf")), ("S", "b", 10.0), ("S", "c", 20.0)])
    assert select_representative_images(frame, ["S"])["S"] == {"median": "c", "worst": "b"}


@pytest.mark.parametrize("datasets, message", [([], "비어"), (["S", "S"], "중복")])
def test_empty_or_duplicated_dataset_list_is_rejected(datasets, message):
    with pytest.raises(ValueError, match=message):
        select_representative_images(_frame([("S", "a", 1.0)]), datasets)


def test_numeric_looking_image_ids_stay_strings(tmp_path: Path):
    # BSD100의 id(예: 241048)는 숫자처럼 보여도 문자열이어야 한다(테스트셋 파일 이름과 비교하므로).
    csv = tmp_path / "per_image_diagnosis.csv"
    csv.write_text("dataset,image_id,psnr_y\nBSD,241048,20.0\nBSD,0101,30.0\n", encoding="utf-8")
    selected = select_representative_images(load_per_image_psnr(csv), ["BSD"])
    assert selected["BSD"] == {"median": "241048", "worst": "241048"}
    assert all(isinstance(value, str) for value in selected["BSD"].values())
    assert load_per_image_psnr(csv)["image_id"].tolist() == ["241048", "0101"]


def test_load_rejects_missing_columns(tmp_path: Path):
    csv = tmp_path / "bad.csv"
    csv.write_text("dataset,image_id\nS,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="psnr_y"):
        load_per_image_psnr(csv)


def _load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("select_representative_images_cli", REPO_ROOT / "scripts" / "select_representative_images.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_writes_reproducible_result(tmp_path: Path):
    csv = tmp_path / "per_image_diagnosis.csv"
    csv.write_text("dataset,image_id,psnr_y\nS,a,10.0\nS,b,20.0\nS,c,30.0\n", encoding="utf-8")
    out = tmp_path / "representative_images.json"
    first = _load_cli().main(["--per-image", str(csv), "--datasets", "S", "--out", str(out)])
    first_text = out.read_text(encoding="utf-8")
    second = _load_cli().main(["--per-image", str(csv), "--datasets", "S", "--out", str(out)])
    assert first == second
    assert out.read_text(encoding="utf-8") == first_text  # 같은 입력이면 바이트까지 같다
    assert first["representative_images"] == {"S": {"median": "b", "worst": "a"}}
    assert "(N-1)//2" in first["rule"]
